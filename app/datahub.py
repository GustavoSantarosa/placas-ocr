"""Consulta a placa no DataHub — SÓ para placas CONFIRMADAS.

IMPORTANTE (custo/cota): uma câmera lê muitas placas por minuto. Consultar toda
leitura estouraria o limite do proxy/DataHub. Por isso este cliente é chamado
APENAS no momento em que a votação CONFIRMA uma placa (poucas, alta confiança),
e cacheia por placa pra nunca consultar a mesma duas vezes na sessão.

Auth: header Authorization: Bearer fdx_... (chave de API criada no painel do DataHub,
em "Chaves de API"). Lida do ambiente DATAHUB_TOKEN — nunca hardcode a chave.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

# Endpoint real da API do DataHub (o host datahub.* é só o front e dá 404 na API).
BASE_URL = os.environ.get("DATAHUB_BASE_URL", "https://beta.falcon-server.com.br:8443/data-hub")
_PLATE = re.compile(r"[^A-Z0-9]")


@dataclass
class VehicleInfo:
    found: bool
    placa: str
    # ok=True: a consulta teve resposta DEFINITIVA (placa existe ou o DataHub
    # afirmou que não existe). ok=False: falha técnica (sem token, timeout, HTTP
    # de erro, corpo ilegível) — aí `found=False` NÃO quer dizer "não existe",
    # quer dizer "não deu para saber". O runner trata isso como None.
    ok: bool = True
    marca: str = ""
    modelo: str = ""
    ano: str = ""
    cor: str = ""
    municipio: str = ""
    uf: str = ""
    indicios_roubo: bool = False
    error: str = ""

    def resumo(self) -> str:
        if not self.found:
            return self.error or "não encontrada"
        p = f"{self.marca} {self.modelo}".strip()
        extra = " / ".join(x for x in [self.ano, self.cor, f"{self.municipio}-{self.uf}".strip("-")] if x)
        return f"{p} ({extra})" if extra else p


class DataHubClient:
    """Cliente mínimo e opcional. Se não houver token, fica desabilitado."""

    def __init__(self, token: str | None = None, base_url: str = BASE_URL, timeout: float = 8.0):
        self.token = token or os.environ.get("DATAHUB_TOKEN", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._cache: dict[str, VehicleInfo] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def lookup(self, placa: str) -> VehicleInfo:
        placa = _PLATE.sub("", placa.upper())
        if placa in self._cache:
            return self._cache[placa]

        if not self.enabled:
            # Erro técnico NÃO é cacheado: se o token chegar depois (painel), a
            # mesma placa precisa poder ser reconsultada.
            return VehicleInfo(found=False, ok=False, placa=placa, error="DataHub desabilitado (sem token)")

        url = f"{self.base_url}/private/v1/vehicles/{placa}/search"
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
            # Cloudflare (erro 1010) barra o User-Agent padrão do urllib como bot.
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) placas-ocr",
        })
        info = self._fetch(req, placa)
        # Só guarda resultado DEFINITIVO (existe ou não-existe confirmado). Erro
        # técnico (timeout, HTTP de erro) fica fora do cache para reconsultar.
        if info.ok:
            self._cache[placa] = info
        return info

    def _fetch(self, req, placa: str) -> VehicleInfo:
        """Lê SEMPRE o corpo, mesmo em erro HTTP: o DataHub às vezes devolve o
        payload de sucesso (success=true) com status 403 (política de cache/CDN).
        Decidimos por `success`/presença de dados, não pelo status HTTP."""
        body, status = None, None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                status = resp.status
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                body = exc.read().decode("utf-8")   # corpo do erro pode ser sucesso
            except Exception:  # noqa: BLE001
                body = None
        except Exception as exc:  # noqa: BLE001 — rede/timeout/etc.
            return VehicleInfo(found=False, ok=False, placa=placa, error=f"{type(exc).__name__}")

        if not body:
            return VehicleInfo(found=False, ok=False, placa=placa, error=f"HTTP {status}")
        try:
            payload = json.loads(body)
        except ValueError:
            return VehicleInfo(found=False, ok=False, placa=placa, error=f"HTTP {status} (corpo não-JSON)")

        d = payload.get("data") or {}
        success = payload.get("success", bool(d))
        if not success or not d:
            return VehicleInfo(found=False, placa=placa,
                               error=payload.get("message") or f"HTTP {status}")

        return VehicleInfo(
            found=True, placa=placa,
            marca=d.get("marca", ""), modelo=d.get("modelo", ""),
            ano=str(d.get("ano", "")), cor=d.get("cor", ""),
            municipio=d.get("municipio", ""), uf=d.get("uf", ""),
            indicios_roubo=bool(d.get("indicios_roubo", False)),
        )

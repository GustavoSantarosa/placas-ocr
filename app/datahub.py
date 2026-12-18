"""Consulta a placa no DataHub — SÓ para placas CONFIRMADAS.

Esta é uma camada fina sobre o SDK oficial **falcon-datahub-sdk**
(`pip install falcon-datahub-sdk`). O SDK cuida do HTTP, da autenticação, do
Cloudflare e dos erros tipados; aqui ficam só as regras desta PoC:

- `ok` separa "falha técnica" de "placa não existe" (o runner trata erro como
  None, para não poluir o histórico);
- cache por placa, para nunca consultar a mesma duas vezes na sessão;
- `resumo()` legível para a tela.

IMPORTANTE (custo/cota): uma câmera lê muitas placas por minuto. Consultar toda
leitura estouraria o limite do DataHub. Por isso só é chamado quando a votação
CONFIRMA uma placa (poucas, alta confiança).

Auth: chave de API `fdx_...` (painel do DataHub, "Chaves de API"), permissão
`data:read`. Lida do ambiente `DATAHUB_TOKEN` — nunca hardcode a chave.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from falcon_datahub import FalconDataHub
from falcon_datahub.exceptions import FalconError, NotFoundError

_PLATE = re.compile(r"[^A-Z0-9]")


@dataclass
class VehicleInfo:
    found: bool
    placa: str
    # ok=True: a consulta teve resposta DEFINITIVA (placa existe ou o DataHub
    # afirmou que não existe). ok=False: falha técnica (sem token, timeout, HTTP
    # de erro, cota, rate limit) — aí `found=False` NÃO quer dizer "não existe",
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

    def __init__(self, token: str | None = None, base_url: str | None = None, timeout: float = 15.0):
        import os

        self.token = token or os.environ.get("DATAHUB_TOKEN", "")
        self._base_url = base_url
        self._timeout = timeout
        self._cache: dict[str, VehicleInfo] = {}
        self._sdk: FalconDataHub | None = None
        self._sdk_token: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def _client(self) -> FalconDataHub:
        """Instancia (ou recria) o SDK quando o token muda — o token pode ser
        configurado pelo painel depois que a run começou."""
        if self._sdk is None or self._sdk_token != self.token:
            self._sdk = FalconDataHub(token=self.token, base_url=self._base_url, timeout=self._timeout)
            self._sdk_token = self.token
        return self._sdk

    def lookup(self, placa: str) -> VehicleInfo:
        placa = _PLATE.sub("", placa.upper())
        if placa in self._cache:
            return self._cache[placa]

        if not self.enabled:
            # Erro técnico NÃO é cacheado: se o token chegar depois (painel), a
            # mesma placa precisa poder ser reconsultada.
            return VehicleInfo(found=False, ok=False, placa=placa, error="DataHub desabilitado (sem token)")

        info = self._fetch(placa)
        # Só guarda resultado DEFINITIVO (existe ou não-existe confirmado). Erro
        # técnico (timeout, HTTP de erro, cota) fica fora do cache para reconsultar.
        if info.ok:
            self._cache[placa] = info
        return info

    def _fetch(self, placa: str) -> VehicleInfo:
        try:
            resp = self._client().vehicle.search(placa)
        except NotFoundError as exc:
            # Resposta DEFINITIVA: o DataHub afirmou que a placa não existe.
            return VehicleInfo(found=False, ok=True, placa=placa, error=exc.message or "não encontrada")
        except FalconError as exc:
            # Auth, cota, rate limit, 5xx, timeout: falha técnica, não "não existe".
            return VehicleInfo(found=False, ok=False, placa=placa, error=f"{type(exc).__name__}: {exc.message}")
        except Exception as exc:  # noqa: BLE001 — rede inesperada
            return VehicleInfo(found=False, ok=False, placa=placa, error=f"{type(exc).__name__}")

        d = resp.data if isinstance(resp.data, dict) else {}
        if not resp.success or not d:
            # Corpo OK mas sem veículo: o DataHub respondeu que não há.
            return VehicleInfo(found=False, ok=True, placa=placa, error=resp.message or "não encontrada")

        return VehicleInfo(
            found=True, placa=placa,
            marca=d.get("marca", ""), modelo=d.get("modelo", ""),
            ano=str(d.get("ano", "")), cor=d.get("cor", ""),
            municipio=d.get("municipio", ""), uf=d.get("uf", ""),
            indicios_roubo=bool(d.get("indicios_roubo", False)),
        )

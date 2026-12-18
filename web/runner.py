"""Runner do pipeline para o painel web.

Roda a captura/detecção/OCR/votação numa thread e mantém, protegido por lock:
  - o último frame anotado (JPEG) para o streaming MJPEG;
  - a lista de placas confirmadas;
  - estatísticas e estado (rodando/parado/erro).

Reaproveita os módulos da PoC (app/*). O modo 'demo' usa o DemoDetector (sem YOLO).
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2

from app.capture import frames
from app.config import Config
from app.draw import draw_detections
from app.tracking import Tracker
from app.validation import is_valid


@dataclass
class PlateHit:
    plate: str
    kind: str | None
    video_ts: float
    confidence: float
    track_id: int
    detected_at: str
    veiculo: str = ""          # resumo do DataHub (marca/modelo/ano/cor)
    existe: bool | None = None  # None=não consultado, True/False=resultado DataHub
    roubo: bool = False
    frame_url: str = ""        # caminho servido da imagem do veículo no momento


@dataclass
class RunnerState:
    running: bool = False
    mode: str = "demo"          # demo | full
    error: str | None = None
    frames_processed: int = 0
    source_uri: str = ""
    started_at: str | None = None
    plates: list = field(default_factory=list)


class PipelineRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._jpeg: bytes | None = None
        self._state = RunnerState()
        # evita emitir a mesma placa várias vezes na lista
        self._seen: set[str] = set()
        self._plates: deque = deque(maxlen=500)
        self._candidates: list = []   # leituras provisórias (track ativo)
        # histórico PERSISTENTE — acumula entre execuções e sobrevive a reinícios
        self._history: deque = deque(maxlen=5000)
        self._history_path = Path("output/historico.jsonl")
        self._load_history()

    def _load_history(self) -> None:
        if not self._history_path.exists():
            return
        try:
            for line in self._history_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self._history.append(json.loads(line))
        except Exception:  # noqa: BLE001 — histórico corrompido não derruba o painel
            pass

    # ---------------- estado / acesso thread-safe ----------------
    def snapshot(self) -> dict:
        with self._lock:
            s = self._state
            return {
                "running": s.running,
                "mode": s.mode,
                "error": s.error,
                "frames_processed": s.frames_processed,
                "source_uri": s.source_uri,
                "started_at": s.started_at,
                "plates": [p.__dict__ for p in self._plates],
                "candidates": self._candidates,
                "datahub_enabled": bool(os.environ.get("DATAHUB_TOKEN")),
                "history_total": len(self._history),
            }

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    # ---------------- controle ----------------
    def start(self, cfg: Config, mode: str) -> None:
        self.stop()  # garante um só rodando
        self._stop.clear()
        with self._lock:
            self._seen.clear()
            self._plates.clear()
            self._jpeg = None
            self._state = RunnerState(
                running=True, mode=mode, source_uri=cfg.source.uri,
                started_at=datetime.now(timezone.utc).isoformat(),
            )
        self._thread = threading.Thread(target=self._run, args=(cfg, mode), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=5)
        with self._lock:
            self._state.running = False

    # ---------------- loop de trabalho ----------------
    def _build_detector(self, cfg: Config, mode: str):
        if mode == "demo":
            from app.demo_detector import DemoDetector
            return DemoDetector(), None
        # modo full: YOLO + OCR (imports tardios)
        from app.detection import PlateDetector
        from app.ocr import PlateOcr
        return PlateDetector(cfg.detection), PlateOcr(cfg.ocr)

    def _run(self, cfg: Config, mode: str) -> None:
        try:
            detector, ocr = self._build_detector(cfg, mode)
            tracker = Tracker(cfg.tracking, cfg.voting)
            from collections import Counter
            global_votes: Counter = Counter()

            # DataHub: consultado SÓ na confirmação (ver app/datahub.py). Opcional.
            from app.datahub import DataHubClient
            self._datahub = DataHubClient()

            for frame in frames(cfg.source):
                if self._stop.is_set():
                    break

                dets = detector.detect(frame.image)
                labels = []  # texto p/ desenhar por detecção

                for det in dets:
                    reading = None
                    lbl = None
                    if ocr is not None:
                        result = ocr.read(det.crop)
                        if is_valid(result.text):
                            lbl = f"{result.text} {result.conf:.2f}"
                            if result.conf >= cfg.ocr.conf_threshold:
                                reading = result.text
                    else:
                        # modo demo: sem OCR, só exercita o tracking com uma leitura fixa
                        reading = "DEMO000"
                    labels.append(lbl)
                    tracker.update(det.bbox, reading)
                    # confirmação GLOBAL por placa: a mesma leitura válida em N frames
                    # (mesmo em tracks diferentes — o track quebra quando o carro anda).
                    if reading:
                        global_votes[reading] += 1
                        if (global_votes[reading] >= cfg.voting.min_votes
                                and reading not in self._seen):
                            self._record(reading, frame.timestamp, det.conf, -1,
                                         image=frame.image, bbox=det.bbox)

                tracker.age_out()

                # poda o contador global p/ não crescer sem limite em sessão longa:
                # placas já confirmadas ou com 1 voto só não precisam ficar guardadas.
                if len(global_votes) > 4000:
                    for k in [k for k, v in global_votes.items()
                              if v < cfg.voting.min_votes or k in self._seen]:
                        del global_votes[k]

                # candidatas provisórias (o que está sendo lido agora, antes de confirmar)
                from app.validation import plate_kind
                cands = [
                    {"plate": p, "kind": plate_kind(p), "votes": n, "track_id": tid}
                    for tid, p, n in sorted(tracker.candidates(), key=lambda x: -x[2])
                ]

                label = "placa (demo)" if mode == "demo" else None
                vis = draw_detections(frame.image, dets, labels=labels, label=label)
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._lock:
                        self._jpeg = buf.tobytes()
                        self._state.frames_processed += 1
                        self._candidates = cands

            with self._lock:
                self._state.running = False
        except Exception as exc:  # noqa: BLE001 — queremos mostrar o erro na UI
            with self._lock:
                self._state.running = False
                self._state.error = f"{type(exc).__name__}: {exc}"

    def _record(self, plate: str, video_ts: float, conf: float, track_id: int,
                image=None, bbox=None) -> None:
        from app.validation import plate_kind

        # dedup por placa (confirmação global) — reserva ANTES de consultar o DataHub
        with self._lock:
            if plate in self._seen:
                return
            self._seen.add(plate)

        # DataHub: consulta SÓ aqui (placa confirmada). Fora do lock (é HTTP).
        veiculo, existe, roubo = "", None, False
        dh = getattr(self, "_datahub", None)
        # O token pode ter sido configurado pelo painel DEPOIS que a run começou:
        # o client é criado uma vez no início do loop. Relê do ambiente a cada
        # confirmação (barato) para a run em curso passar a consultar.
        if dh is not None:
            dh.token = os.environ.get("DATAHUB_TOKEN", "")
        if dh is not None and dh.enabled:
            info = dh.lookup(plate)
            # ⚠️ Só confia no resultado quando a consulta foi DEFINITIVA (info.ok).
            # Falha técnica (timeout, HTTP de erro, token ruim) devolve found=False,
            # que NÃO é "não existe" — fica None (não consultado) e não polui o
            # histórico marcando como inexistente uma placa que existe.
            if info.ok:
                existe = info.found
                roubo = info.indicios_roubo
                veiculo = info.resumo()
            else:
                veiculo = info.resumo()  # mostra o erro na lista da sessão

        # Salva o frame do veículo SÓ quando o DataHub confirma que existe.
        frame_url = ""
        if existe is True and image is not None:
            frame_url = self._save_frame(plate, image, bbox)

        hit = PlateHit(
            plate=plate,
            kind=plate_kind(plate),
            video_ts=round(video_ts, 2),
            confidence=round(conf, 3),
            track_id=track_id,
            detected_at=datetime.now(timezone.utc).isoformat(),
            veiculo=veiculo,
            existe=existe,
            roubo=roubo,
            frame_url=frame_url,
        )
        with self._lock:
            self._plates.appendleft(hit)   # lista da sessão mostra toda confirmação

        # HISTÓRICO: só guarda placa que o DataHub CONFIRMOU existir (existe==True).
        # existe==False por timeout/rede NÃO entra (não é "não existe", é "não perguntei").
        if existe is True:
            rec = hit.__dict__.copy()
            with self._lock:
                self._history.appendleft(rec)
            self._persist_history(rec)

    def _save_frame(self, plate: str, image, bbox) -> str:
        """Salva o frame com a placa destacada em output/frames/. Retorna o
        caminho servido (/frames/<arquivo>). Falha silenciosa -> ''."""
        try:
            import cv2
            from datetime import datetime as _dt
            out_dir = Path("output/frames")
            out_dir.mkdir(parents=True, exist_ok=True)
            img = image.copy()
            if bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, plate, (x1, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            stamp = _dt.now().strftime("%Y%m%d_%H%M%S")
            fname = f"{plate}_{stamp}.jpg"
            cv2.imwrite(str(out_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return f"/frames/{fname}"
        except Exception:  # noqa: BLE001
            return ""

    def _persist_history(self, rec: dict) -> None:
        """Append no JSONL do histórico (sobrevive a reinícios). Falha silenciosa."""
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with self._history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def history(self, page: int = 1, per_page: int = 20, query: str = "") -> dict:
        """Histórico paginado, com busca por placa/veículo. Mais recentes primeiro."""
        q = (query or "").strip().upper()
        with self._lock:
            items = list(self._history)
        if q:
            items = [r for r in items
                     if q in r.get("plate", "").upper()
                     or q in (r.get("veiculo", "") or "").upper()]
        total = len(items)
        per_page = max(1, min(100, per_page))
        pages = max(1, (total + per_page - 1) // per_page)
        page = max(1, min(pages, page))
        start = (page - 1) * per_page
        return {
            "items": items[start:start + per_page],
            "page": page, "pages": pages, "total": total, "per_page": per_page,
        }

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
        try:
            self._history_path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass

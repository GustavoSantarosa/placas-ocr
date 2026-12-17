"""Runner do pipeline para o painel web.

Roda a captura/detecção/OCR/votação numa thread e mantém, protegido por lock:
  - o último frame anotado (JPEG) para o streaming MJPEG;
  - a lista de placas confirmadas;
  - estatísticas e estado (rodando/parado/erro).

Reaproveita os módulos da PoC (app/*). O modo 'demo' usa o DemoDetector (sem YOLO).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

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

            for frame in frames(cfg.source):
                if self._stop.is_set():
                    break

                dets = detector.detect(frame.image)

                for det in dets:
                    reading = None
                    if ocr is not None:
                        result = ocr.read(det.crop)
                        if result.conf >= cfg.ocr.conf_threshold and is_valid(result.text):
                            reading = result.text
                    else:
                        # modo demo: sem OCR, só exercita o tracking com uma leitura fixa
                        reading = "DEMO000"
                    confirmation = tracker.update(det.bbox, reading)
                    if confirmation is not None:
                        self._record(confirmation.plate, frame.timestamp,
                                     det.conf, confirmation.track_id)

                tracker.age_out()

                label = "placa (demo)" if mode == "demo" else None
                vis = draw_detections(frame.image, dets, label=label)
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._lock:
                        self._jpeg = buf.tobytes()
                        self._state.frames_processed += 1

            with self._lock:
                self._state.running = False
        except Exception as exc:  # noqa: BLE001 — queremos mostrar o erro na UI
            with self._lock:
                self._state.running = False
                self._state.error = f"{type(exc).__name__}: {exc}"

    def _record(self, plate: str, video_ts: float, conf: float, track_id: int) -> None:
        from app.validation import plate_kind
        key = f"{track_id}:{plate}"
        with self._lock:
            if key in self._seen:
                return
            self._seen.add(key)
            self._plates.appendleft(PlateHit(
                plate=plate,
                kind=plate_kind(plate),
                video_ts=round(video_ts, 2),
                confidence=round(conf, 3),
                track_id=track_id,
                detected_at=datetime.now(timezone.utc).isoformat(),
            ))

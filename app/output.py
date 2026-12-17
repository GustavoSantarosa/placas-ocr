"""SAÍDA: por padrão imprime e DESCARTA. Persistência é opt-in (atenção LGPD)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import OutputConfig
from .validation import plate_kind


class Sink:
    def __init__(self, cfg: OutputConfig):
        self.cfg = cfg
        self._fh = None
        if cfg.persist:
            # ------------------------------------------------------------------
            # ATENÇÃO LGPD: placa de veículo é dado pessoal (identifica o titular
            # via base de registro). Persistir cria um banco de rastreamento.
            # Só ligue 'persist' com base legal, retenção definida e acesso
            # controlado. Por padrão fica DESLIGADO.
            # ------------------------------------------------------------------
            path = Path(cfg.json_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("a", encoding="utf-8")

    def emit(self, plate: str, timestamp: float, confidence: float, track_id: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        kind = plate_kind(plate)
        print(f"[PLACA] {plate}  ({kind})  t={timestamp:.2f}s  conf={confidence:.2f}  track={track_id}")

        if self._fh is not None:
            rec = {
                "plate": plate,
                "kind": kind,
                "video_ts": round(timestamp, 2),
                "confidence": round(confidence, 3),
                "track_id": track_id,
                "detected_at": now,
            }
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

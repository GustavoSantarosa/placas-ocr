"""DETECÇÃO: localiza a placa no frame com Ultralytics YOLO e recorta a região."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DetectionConfig


@dataclass
class Detection:
    """Uma placa detectada num frame."""
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2
    conf: float
    crop: np.ndarray                  # recorte BGR da placa


class PlateDetector:
    def __init__(self, cfg: DetectionConfig):
        from pathlib import Path

        from ultralytics import YOLO  # import tardio: evita carregar torch à toa

        if not Path(cfg.model_path).exists():
            raise FileNotFoundError(
                f"Modelo YOLO não encontrado em '{cfg.model_path}'. "
                "Baixe/treine um modelo de placa (veja o README) ou use o modo Demo."
            )
        self.cfg = cfg
        self.model = YOLO(cfg.model_path)

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            image,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.iou_threshold,
            verbose=False,
        )
        out: list[Detection] = []
        h, w = image.shape[:2]

        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0]) if box.cls is not None else -1
                if self.cfg.plate_class_id >= 0 and cls_id != self.cfg.plate_class_id:
                    continue

                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = image[y1:y2, x1:x2].copy()
                out.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    conf=float(box.conf[0]),
                    crop=crop,
                ))
        return out

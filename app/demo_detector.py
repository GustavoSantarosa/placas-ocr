"""Detector de DEMONSTRAÇÃO — SEM YOLO, SEM OCR.

Acha retângulos claros (como a 'placa' do vídeo sintético) por visão clássica,
só para ver captura + janela + bounding box funcionando sem baixar modelos.
NÃO use isto como detector de verdade — para placa real use app/detection.py (YOLO).
"""
from __future__ import annotations

import cv2
import numpy as np

from .detection import Detection


class DemoDetector:
    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thr = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out: list[Detection] = []
        h, w = image.shape[:2]
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch
            ratio = cw / ch if ch else 0
            # placa sintética: retângulo largo, nem minúsculo nem a tela toda
            if area < 1500 or area > 0.5 * w * h:
                continue
            if not (1.5 < ratio < 6.0):
                continue
            x2, y2 = min(w, x + cw), min(h, y + ch)
            out.append(Detection(
                bbox=(x, y, x2, y2),
                conf=0.99,
                crop=image[y:y2, x:x2].copy(),
            ))
        return out

"""Desenho das bounding boxes (modo detecção e janela de debug)."""
from __future__ import annotations

import cv2
import numpy as np


def draw_detections(image: np.ndarray, detections, labels=None, label: str | None = None) -> np.ndarray:
    """Desenha as bboxes. `labels` (lista) dá um texto por detecção (ex.: a placa lida);
    `label` força um texto fixo em todas (modo demo)."""
    out = image.copy()
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        txt = label
        if txt is None and labels is not None and i < len(labels) and labels[i]:
            txt = labels[i]
        if txt is None:
            txt = f"placa {det.conf:.2f}"
        cv2.putText(out, txt, (x1, max(12, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


def show(image: np.ndarray, window: str = "placas-ocr") -> bool:
    """Mostra o frame. Retorna False se o usuário apertou 'q'."""
    cv2.imshow(window, image)
    return (cv2.waitKey(1) & 0xFF) != ord("q")

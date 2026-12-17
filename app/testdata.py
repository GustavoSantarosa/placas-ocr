"""Gera um .mp4 sintético de teste (placa desenhada, sem depender de modelo/stream)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_sample_video(path: str | Path, plate_text: str = "ABC1D23",
                      seconds: int = 3, fps: int = 10) -> Path:
    """Desenha uma 'placa' deslizando pela tela e salva um .mp4.

    Não é uma placa real — serve para exercitar captura + desenho de bbox
    e o pipeline ponta a ponta sem precisar de câmera/stream.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    total = seconds * fps
    for i in range(total):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        x = 40 + int((w - 220) * (i / max(1, total - 1)))
        y = 150
        cv2.rectangle(frame, (x, y), (x + 180, y + 60), (230, 230, 230), -1)
        cv2.rectangle(frame, (x, y), (x + 180, y + 60), (0, 0, 0), 2)
        cv2.putText(frame, plate_text, (x + 10, y + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        writer.write(frame)

    writer.release()
    return path

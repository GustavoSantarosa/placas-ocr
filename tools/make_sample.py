"""Gera um vídeo de teste em samples/exemplo.mp4.

    python tools/make_sample.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.testdata import make_sample_video  # noqa: E402

if __name__ == "__main__":
    out = make_sample_video("samples/exemplo.mp4", plate_text="ABC1D23", seconds=4, fps=10)
    print(f"gerado: {out.resolve()}")

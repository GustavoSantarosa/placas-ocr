"""Baixa um modelo YOLO de detecção de placa para models/placa_yolo.pt.

    python tools/download_model.py

Usa o 'yasirfaizahmed/license-plate-object-detection' (Apache-2.0), fine-tune de
yolov8n no dataset Keremberke. A DETECÇÃO da placa é geométrica e funciona bem em
placa BR; o OCR (fast-plate-ocr) é que cobre o alfabeto Mercosul.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "models" / "placa_yolo.pt"

REPO = "yasirfaizahmed/license-plate-object-detection"
FILE = "best.pt"


def main() -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Instale: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    print(f"baixando {REPO}/{FILE} ...")
    src = hf_hub_download(REPO, FILE)
    DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, DST)
    print(f"salvo em {DST} ({DST.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

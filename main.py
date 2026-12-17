"""PoC de ALPR (placas brasileiras) — ponto de entrada.

Exemplos:
    # Pipeline completo usando o config.yaml
    python main.py

    # Só desenhar as bounding boxes (validar a detecção)
    python main.py --detect-only

    # Ligar persistência JSONL (atenção LGPD — ver README)
    python main.py --persist

    # Rodar sobre um arquivo específico (sobrescreve o config)
    python main.py --source-type file --source samples/exemplo.mp4
"""
from __future__ import annotations

import argparse

from app.config import load_config
from app.pipeline import run, run_demo, run_detect_only


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PoC de ALPR para placas brasileiras")
    p.add_argument("-c", "--config", default="config.yaml", help="caminho do config.yaml")
    p.add_argument("--detect-only", action="store_true",
                   help="só captura + detecção YOLO, desenhando as bounding boxes")
    p.add_argument("--demo", action="store_true",
                   help="janela de demonstração SEM YOLO/OCR (visão clássica no vídeo sintético)")
    p.add_argument("--persist", action="store_true",
                   help="liga a persistência JSONL (DESLIGADA por padrão — LGPD)")
    p.add_argument("--show", action="store_true", help="mostra a janela de debug")
    p.add_argument("--source", help="sobrescreve source.uri do config")
    p.add_argument("--source-type", choices=["file", "rtsp", "hls"],
                   help="sobrescreve source.type do config")
    p.add_argument("--model", help="sobrescreve detection.model_path do config")
    p.add_argument("--fps", type=float, help="sobrescreve source.fps do config")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # overrides de linha de comando
    if args.source:
        cfg.source.uri = args.source
    if args.source_type:
        cfg.source.type = args.source_type
    if args.model:
        cfg.detection.model_path = args.model
    if args.fps:
        cfg.source.fps = args.fps
    if args.persist:
        cfg.output.persist = True
    if args.show:
        cfg.debug.show_window = True

    if args.demo:
        run_demo(cfg)
    elif args.detect_only:
        run_detect_only(cfg)
    else:
        run(cfg)


if __name__ == "__main__":
    main()

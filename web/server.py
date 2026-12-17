"""Painel web da PoC de ALPR (Flask).

    python -m web.server            # abre em http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from app.config import load_config
from web.runner import PipelineRunner

ROOT = Path(__file__).resolve().parents[1]


def _load_env() -> None:
    """Carrega o .env (KEY=VALUE por linha) no ambiente, sem dependência externa."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_env()

app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"))
runner = PipelineRunner()


# ---------------- página ----------------
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


# ---------------- streaming MJPEG ----------------
def _mjpeg():
    boundary = b"--frame"
    while True:
        jpeg = runner.latest_jpeg()
        if jpeg is not None:
            yield (boundary + b"\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        time.sleep(0.05)  # ~20 fps de envio


@app.route("/video_feed")
def video_feed():
    return Response(_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ---------------- API ----------------
@app.route("/api/state")
def api_state():
    return jsonify(runner.snapshot())


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(force=True) or {}
    cfg = load_config(ROOT / "config.yaml")

    # overrides vindos da UI
    src = data.get("source", {})
    if src.get("type"):
        cfg.source.type = src["type"]
    if src.get("uri"):
        cfg.source.uri = src["uri"]
    if src.get("fps"):
        cfg.source.fps = float(src["fps"])
    headers = src.get("headers") or {}
    cfg.source.headers = {k: v for k, v in headers.items() if v}

    det = data.get("detection", {})
    if det.get("model_path"):
        cfg.detection.model_path = det["model_path"]
    if det.get("conf_threshold") is not None:
        cfg.detection.conf_threshold = float(det["conf_threshold"])

    voting = data.get("voting", {})
    if voting.get("min_votes") is not None:
        cfg.voting.min_votes = int(voting["min_votes"])

    cfg.output.persist = bool(data.get("persist", False))

    mode = data.get("mode", "demo")  # demo | full
    try:
        runner.start(cfg, mode)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 400
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    runner.stop()
    return jsonify({"ok": True})


@app.route("/api/test_source", methods=["POST"])
def api_test_source():
    """Tenta abrir a fonte e ler 1 frame — útil p/ validar URL+headers de câmera HLS
    antes de iniciar o pipeline. Não liga YOLO/OCR."""
    import cv2
    from app.capture import _open  # usa o mesmo caminho de abertura (headers etc.)
    from app.config import load_config as _lc

    data = request.get_json(force=True) or {}
    cfg = _lc(ROOT / "config.yaml")
    src = data.get("source", {})
    cfg.source.type = src.get("type", cfg.source.type)
    cfg.source.uri = src.get("uri", cfg.source.uri)
    cfg.source.headers = {k: v for k, v in (src.get("headers") or {}).items() if v}

    cap = _open(cfg.source)
    try:
        if not cap.isOpened():
            return jsonify({"ok": False, "error": "não abriu (URL/headers inválidos ou stream recusado)"})
        ok, frame = cap.read()
        if not ok or frame is None:
            return jsonify({"ok": False, "error": "abriu mas não veio frame (codec/WebRTC não suportado?)"})
        h, w = frame.shape[:2]
        return jsonify({"ok": True, "resolution": f"{w}x{h}"})
    finally:
        cap.release()


@app.route("/api/make_sample", methods=["POST"])
def api_make_sample():
    """Gera o vídeo sintético de teste e devolve o caminho."""
    from app.testdata import make_sample_video
    out = make_sample_video(ROOT / "samples" / "exemplo.mp4", seconds=4, fps=10)
    return jsonify({"ok": True, "path": str(out)})


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    args = p.parse_args()
    # threaded=True: o MJPEG ocupa uma conexão longa; precisamos atender a API em paralelo
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()

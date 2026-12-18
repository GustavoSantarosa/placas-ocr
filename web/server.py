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


@app.route("/frame.jpg")
def frame_jpg():
    """Último frame como JPEG único (sem stream). O front faz polling disto —
    não deixa conexão presa nem acumula memória como o MJPEG numa <img>."""
    jpeg = runner.latest_jpeg()
    if jpeg is None:
        return Response(b"", status=204)
    return Response(jpeg, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.route("/frames/<path:fname>")
def frames_file(fname):
    """Serve as imagens de veículos salvas (output/frames/)."""
    return send_from_directory(str(ROOT / "output" / "frames"), fname)


# ---------------- histórico de placas ----------------
@app.route("/api/history")
def api_history():
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    query = request.args.get("q", "")
    return jsonify(runner.history(page=page, per_page=per_page, query=query))


@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    runner.clear_history()
    return jsonify({"ok": True})


# ---------------- DataHub (token pelo painel) ----------------
@app.route("/api/datahub", methods=["GET"])
def api_datahub_get():
    tok = os.environ.get("DATAHUB_TOKEN", "")
    masked = (tok[:8] + "…" + tok[-4:]) if len(tok) > 12 else ("" if not tok else "configurado")
    return jsonify({"enabled": bool(tok), "masked": masked})


@app.route("/api/datahub", methods=["POST"])
def api_datahub_set():
    """Configura/testa o token do DataHub pelo painel. Guarda em memória (env do
    processo). Com persist=true, também grava no .env (dado sensível — opt-in)."""
    data = request.get_json(force=True) or {}
    token = (data.get("token") or "").strip()
    if not token:
        os.environ.pop("DATAHUB_TOKEN", None)
        return jsonify({"ok": True, "enabled": False, "msg": "token removido"})

    # testa antes de aceitar: consulta uma placa conhecida pelo SDK (timeout
    # maior p/ não falhar à toa quando o pipeline está rodando e a rede ocupada).
    from falcon_datahub import FalconDataHub
    from falcon_datahub.exceptions import AuthError, FalconError, ForbiddenError

    try:
        resp = FalconDataHub(token=token, timeout=15.0).vehicle.search(
            data.get("test_plate", "UQZ4F27")
        )
    except (AuthError, ForbiddenError):
        # Erro claro de credencial: rejeita o token.
        return jsonify({"ok": False,
                        "error": "token inválido ou sem permissão data:read"}), 400
    except FalconError as exc:
        # Timeout/cota/rede/not-found: o token pode estar ok; aceita e avisa.
        os.environ["DATAHUB_TOKEN"] = token
        if data.get("persist"):
            _persist_env("DATAHUB_TOKEN", token)
        return jsonify({"ok": True, "enabled": True, "sample": None,
                        "warn": f"salvo, mas não validei agora ({type(exc).__name__})"})

    # salva o token; validou com sucesso.
    os.environ["DATAHUB_TOKEN"] = token
    if data.get("persist"):
        _persist_env("DATAHUB_TOKEN", token)

    d = resp.data if isinstance(resp.data, dict) else {}
    sample = f"{d.get('marca', '')} {d.get('modelo', '')}".strip() or None
    return jsonify({"ok": True, "enabled": True, "sample": sample})


def _persist_env(key: str, value: str) -> None:
    env = ROOT / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    out, found = [], False
    for ln in lines:
        if ln.strip().startswith(f"{key}="):
            out.append(f"{key}={value}"); found = True
        else:
            out.append(ln)
    if not found:
        out.append(f"{key}={value}")
    env.write_text("\n".join(out) + "\n", encoding="utf-8")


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
        # teto de 10 fps: acima disso o YOLO satura a CPU e trava o painel
        cfg.source.fps = max(1.0, min(10.0, float(src["fps"])))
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

    # HLS: a variante (/0/, /1/...) muda por câmera; acha a que responde 200.
    if cfg.source.type == "hls":
        from app.capture import resolve_hls_variant
        cfg.source.uri = resolve_hls_variant(cfg.source.uri, cfg.source.headers)

    cap = _open(cfg.source)
    try:
        if not cap.isOpened():
            return jsonify({"ok": False, "error": "não abriu (URL/headers inválidos ou stream recusado)"})
        ok, frame = cap.read()
        if not ok or frame is None:
            return jsonify({"ok": False, "error": "abriu mas não veio frame (codec/WebRTC não suportado?)"})
        h, w = frame.shape[:2]
        return jsonify({"ok": True, "resolution": f"{w}x{h}", "uri": cfg.source.uri})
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

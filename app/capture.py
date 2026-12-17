"""CAPTURA: lê frames de arquivo, RTSP ou HLS, com amostragem e reconexão.

Para HLS que exige headers (Referer/Origin), montamos a env var
OPENCV_FFMPEG_CAPTURE_OPTIONS que o backend FFmpeg do OpenCV lê.
"""
from __future__ import annotations

import os
import time
from typing import Iterator

import cv2

from .config import SourceConfig


def _ffmpeg_options_from_headers(headers: dict) -> None:
    """Injeta headers HTTP no backend FFmpeg do OpenCV.

    OPENCV_FFMPEG_CAPTURE_OPTIONS usa 'chave;valor' separados por '|'.
    Os headers vão num único campo 'headers' com '\\r\\n' entre eles.
    """
    if not headers:
        return
    header_blob = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    opts = f"headers;{header_blob}"
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts


def _open(source: SourceConfig) -> cv2.VideoCapture:
    if source.type in ("hls", "rtsp"):
        _ffmpeg_options_from_headers(source.headers)
    cap = cv2.VideoCapture(source.uri, cv2.CAP_FFMPEG)
    return cap


def frames(source: SourceConfig) -> Iterator["Frame"]:
    """Gera frames já amostrados a `source.fps`, com reconexão para streams."""
    is_stream = source.type in ("rtsp", "hls")
    retries = 0

    while True:
        cap = _open(source)
        if not cap.isOpened():
            cap.release()
            if not _should_retry(source, is_stream, retries):
                raise RuntimeError(f"Não consegui abrir a fonte: {source.uri}")
            retries += 1
            print(f"[captura] falha ao abrir, retry {retries} em {source.reconnect.backoff_seconds}s")
            time.sleep(source.reconnect.backoff_seconds)
            continue

        retries = 0
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
        # Intervalo em frames p/ atingir o fps alvo (só faz sentido com fps nativo conhecido).
        step = max(1, int(round(src_fps / source.fps))) if src_fps > 0 else 1

        idx = 0
        ts0 = time.time()
        last_emit = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1

            if src_fps > 0:
                # Fonte com fps conhecido (arquivo/rtsp bem comportado): pula frames.
                if idx % step != 0:
                    continue
                ts = idx / src_fps
            else:
                # Fps desconhecido (alguns HLS): amostra por relógio de parede.
                now = time.time()
                if now - last_emit < 1.0 / source.fps:
                    continue
                last_emit = now
                ts = now - ts0

            yield Frame(index=idx, timestamp=ts, image=frame)

        cap.release()

        if source.type == "file":
            return  # fim do arquivo -> acabou

        if not _should_retry(source, is_stream, retries):
            return
        retries += 1
        print(f"[captura] stream caiu, reconectando ({retries}) em {source.reconnect.backoff_seconds}s")
        time.sleep(source.reconnect.backoff_seconds)


def _should_retry(source: SourceConfig, is_stream: bool, retries: int) -> bool:
    if not is_stream or not source.reconnect.enabled:
        return False
    if source.reconnect.max_retries == 0:
        return True
    return retries < source.reconnect.max_retries


class Frame:
    """Um frame amostrado da fonte."""

    __slots__ = ("index", "timestamp", "image")

    def __init__(self, index: int, timestamp: float, image):
        self.index = index
        self.timestamp = timestamp
        self.image = image

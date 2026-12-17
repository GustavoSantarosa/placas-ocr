"""Carrega e valida o config.yaml em dataclasses simples."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ReconnectConfig:
    enabled: bool = True
    max_retries: int = 0          # 0 = infinito
    backoff_seconds: float = 3.0


@dataclass
class SourceConfig:
    type: str = "file"            # file | rtsp | hls
    uri: str = ""
    headers: dict = field(default_factory=dict)
    fps: float = 2.0
    reconnect: ReconnectConfig = field(default_factory=ReconnectConfig)


@dataclass
class DetectionConfig:
    model_path: str = "models/placa_yolo.pt"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    plate_class_id: int = -1


@dataclass
class OcrConfig:
    backend: str = "fast_plate"   # fast_plate | paddle
    fast_plate_model: str = "cct-xs-v1-global-model"
    conf_threshold: float = 0.5


@dataclass
class TrackingConfig:
    iou_match: float = 0.3
    max_age: int = 5


@dataclass
class VotingConfig:
    min_votes: int = 3


@dataclass
class OutputConfig:
    persist: bool = False
    json_path: str = "output/placas.jsonl"


@dataclass
class DebugConfig:
    show_window: bool = False


@dataclass
class Config:
    source: SourceConfig
    detection: DetectionConfig
    ocr: OcrConfig
    tracking: TrackingConfig
    voting: VotingConfig
    output: OutputConfig
    debug: DebugConfig


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    src = raw.get("source", {})
    reconnect = ReconnectConfig(**src.get("reconnect", {}))
    source = SourceConfig(
        type=src.get("type", "file"),
        uri=src.get("uri", ""),
        headers={k: v for k, v in (src.get("headers") or {}).items() if v},
        fps=float(src.get("fps", 2.0)),
        reconnect=reconnect,
    )

    return Config(
        source=source,
        detection=DetectionConfig(**raw.get("detection", {})),
        ocr=OcrConfig(**raw.get("ocr", {})),
        tracking=TrackingConfig(**raw.get("tracking", {})),
        voting=VotingConfig(**raw.get("voting", {})),
        output=OutputConfig(**raw.get("output", {})),
        debug=DebugConfig(**raw.get("debug", {})),
    )

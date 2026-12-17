"""OCR: lê o texto da placa recortada.

Backend padrão: fast-plate-ocr.
    - Modelos leves (ONNX) treinados ESPECIFICAMENTE em placas de licença,
      inclusive globais/Mercosul. Não precisa de GPU, roda em ~ms por placa
      e já devolve o texto num alfabeto de placa (sem precisar de pós-processo
      pesado de layout, como num OCR genérico).
Backend alternativo: PaddleOCR.
    - OCR genérico (bom para texto em geral), porém mais pesado e exige
      recortar/alinhar bem a placa. Útil se o fast-plate não cobrir o seu caso.
Por isso o padrão é fast-plate-ocr: menos dependências, mais foco no domínio.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import OcrConfig

_RUIDO = re.compile(r"[^A-Z0-9]")


def normalize(text: str) -> str:
    """Maiúsculas, sem espaços nem ruído."""
    return _RUIDO.sub("", (text or "").upper())


@dataclass
class OcrResult:
    text: str
    conf: float


class _FastPlateBackend:
    def __init__(self, cfg: OcrConfig):
        from fast_plate_ocr import LicensePlateRecognizer

        self.cfg = cfg
        self.model = LicensePlateRecognizer(cfg.fast_plate_model)

    def read(self, crop: np.ndarray) -> OcrResult:
        preds = self.model.run(crop, return_confidence=True)
        if not preds:
            return OcrResult("", 0.0)
        pred = preds[0]
        text = normalize(pred.plate)
        # char_probs vem por caractere; usamos a média como confiança da leitura.
        probs = getattr(pred, "char_probs", None)
        conf = float(np.mean(probs)) if probs is not None else 1.0
        return OcrResult(text, conf)


class _PaddleBackend:
    def __init__(self, cfg: OcrConfig):
        from paddleocr import PaddleOCR

        self.cfg = cfg
        self.model = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

    def read(self, crop: np.ndarray) -> OcrResult:
        res = self.model.ocr(crop, cls=True)
        if not res or not res[0]:
            return OcrResult("", 0.0)
        # Concatena os pedaços lidos e pega a confiança média.
        texts, confs = [], []
        for line in res[0]:
            txt, conf = line[1][0], line[1][1]
            texts.append(txt)
            confs.append(conf)
        text = normalize("".join(texts))
        conf = float(np.mean(confs)) if confs else 0.0
        return OcrResult(text, conf)


class PlateOcr:
    def __init__(self, cfg: OcrConfig):
        self.cfg = cfg
        if cfg.backend == "paddle":
            self.backend = _PaddleBackend(cfg)
        else:
            self.backend = _FastPlateBackend(cfg)

    def read(self, crop: np.ndarray) -> OcrResult:
        if crop is None or crop.size == 0:
            return OcrResult("", 0.0)
        return self.backend.read(crop)

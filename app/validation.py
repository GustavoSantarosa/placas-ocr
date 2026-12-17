"""VALIDAÇÃO: confere a leitura contra os dois padrões brasileiros."""
from __future__ import annotations

import re

# Antigo: LLL NNNN   (ex.: ABC1234)
ANTIGO = re.compile(r"^[A-Z]{3}[0-9]{4}$")
# Mercosul: LLL N L NN (ex.: ABC1D23)
MERCOSUL = re.compile(r"^[A-Z]{3}[0-9][A-Z][0-9]{2}$")


def plate_kind(text: str) -> str | None:
    """Retorna 'antigo', 'mercosul' ou None se não bate em nenhum padrão."""
    if ANTIGO.match(text):
        return "antigo"
    if MERCOSUL.match(text):
        return "mercosul"
    return None


def is_valid(text: str) -> bool:
    return plate_kind(text) is not None

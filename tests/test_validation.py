from app.validation import is_valid, plate_kind
from app.ocr import normalize


def test_placa_antiga():
    assert plate_kind("ABC1234") == "antigo"
    assert is_valid("ABC1234")


def test_placa_mercosul():
    assert plate_kind("ABC1D23") == "mercosul"
    assert is_valid("ABC1D23")


def test_invalidas():
    assert plate_kind("AB1234") is None       # letras de menos
    assert plate_kind("ABCD123") is None      # formato errado
    assert plate_kind("1234ABC") is None
    assert not is_valid("")


def test_normalize():
    assert normalize("abc 1d23") == "ABC1D23"
    assert normalize("A.B-C 1 2 3 4") == "ABC1234"
    assert normalize("  mercosul: abc1d23  ") == "MERCOSULABC1D23"

from app.config import TrackingConfig, VotingConfig
from app.tracking import Tracker, iou


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (100, 100, 110, 110)) == 0.0
    # metade de sobreposição
    assert 0.3 < iou((0, 0, 10, 10), (5, 0, 15, 10)) < 0.4


def _tracker(min_votes=3):
    return Tracker(TrackingConfig(iou_match=0.3, max_age=5), VotingConfig(min_votes=min_votes))


def test_confirma_apos_min_votes():
    t = _tracker(min_votes=3)
    bbox = (0, 0, 100, 50)
    assert t.update(bbox, "ABC1D23") is None       # voto 1
    assert t.update(bbox, "ABC1D23") is None       # voto 2
    conf = t.update(bbox, "ABC1D23")               # voto 3 -> confirma
    assert conf is not None
    assert conf.plate == "ABC1D23"
    assert conf.votes == 3
    # não emite de novo
    assert t.update(bbox, "ABC1D23") is None


def test_leitura_mais_frequente_vence():
    t = _tracker(min_votes=2)
    bbox = (0, 0, 100, 50)
    t.update(bbox, "ABC1D23")
    t.update(bbox, "XYZ9K88")
    conf = t.update(bbox, "ABC1D23")   # ABC1D23 chega a 2 primeiro
    assert conf is not None
    assert conf.plate == "ABC1D23"


def test_bbox_distante_vira_track_novo():
    t = _tracker(min_votes=1)
    c1 = t.update((0, 0, 100, 50), "ABC1D23")
    c2 = t.update((500, 300, 600, 350), "XYZ9K88")
    assert c1.track_id != c2.track_id

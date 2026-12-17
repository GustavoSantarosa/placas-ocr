"""Teste de captura sobre um .mp4 local sintético — não depende de stream."""
from app.capture import frames
from app.config import SourceConfig
from app.testdata import make_sample_video


def test_le_frames_de_arquivo(tmp_path):
    video = make_sample_video(tmp_path / "amostra.mp4", seconds=2, fps=10)
    src = SourceConfig(type="file", uri=str(video), fps=2)

    got = list(frames(src))
    # 2s a 10fps nativo, amostrado a 2fps -> ~4 frames
    assert len(got) >= 3
    assert got[0].image is not None
    assert got[0].image.shape == (360, 640, 3)
    # timestamps crescentes
    ts = [f.timestamp for f in got]
    assert ts == sorted(ts)

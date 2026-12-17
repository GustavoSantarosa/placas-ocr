"""VOTAÇÃO ENTRE FRAMES: tracking simples por IoU + votação da leitura.

Mantém um track por veículo (casado pela sobreposição das bounding boxes
entre frames) e acumula as leituras válidas de OCR. Só confirma a placa quando
a mesma leitura aparece >= min_votes vezes no track; emite a mais frequente.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .config import TrackingConfig, VotingConfig


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    votes: Counter = field(default_factory=Counter)
    age: int = 0            # frames desde a última atualização
    emitted: bool = False   # já confirmou a placa?

    def add_reading(self, text: str) -> None:
        self.votes[text] += 1

    def best(self) -> tuple[str, int]:
        if not self.votes:
            return "", 0
        text, count = self.votes.most_common(1)[0]
        return text, count


@dataclass
class Confirmation:
    track_id: int
    plate: str
    votes: int


class Tracker:
    def __init__(self, tcfg: TrackingConfig, vcfg: VotingConfig):
        self.tcfg = tcfg
        self.vcfg = vcfg
        self._tracks: list[Track] = []
        self._next_id = 1

    def _match(self, bbox) -> Track | None:
        best, best_iou = None, self.tcfg.iou_match
        for t in self._tracks:
            score = iou(t.bbox, bbox)
            if score >= best_iou:
                best, best_iou = t, score
        return best

    def update(self, bbox, reading: str | None) -> Confirmation | None:
        """Casa a detecção a um track, registra a leitura e confirma se estável.

        `reading` deve ser uma leitura já VALIDADA (ou None se inválida).
        Retorna uma Confirmation só na primeira vez que o track estabiliza.
        """
        track = self._match(bbox)
        if track is None:
            track = Track(track_id=self._next_id, bbox=bbox)
            self._next_id += 1
            self._tracks.append(track)

        track.bbox = bbox
        track.age = 0
        if reading:
            track.add_reading(reading)

        if not track.emitted:
            text, count = track.best()
            if text and count >= self.vcfg.min_votes:
                track.emitted = True
                return Confirmation(track_id=track.track_id, plate=text, votes=count)
        return None

    def candidates(self) -> list[tuple[int, str, int]]:
        """Melhor leitura provisória de cada track ativo (track_id, placa, votos).

        Útil para a UI mostrar o que está sendo lido AGORA, antes de confirmar.
        """
        out = []
        for t in self._tracks:
            text, count = t.best()
            if text:
                out.append((t.track_id, text, count))
        return out

    def age_out(self) -> None:
        """Envelhece e descarta tracks que sumiram."""
        for t in self._tracks:
            t.age += 1
        self._tracks = [t for t in self._tracks if t.age <= self.tcfg.max_age]

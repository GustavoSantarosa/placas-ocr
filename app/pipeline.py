"""Orquestra o pipeline completo: captura -> detecção -> OCR -> validação -> votação."""
from __future__ import annotations

from .capture import frames
from .config import Config
from .detection import PlateDetector
from .draw import draw_detections, show
from .ocr import PlateOcr
from .output import Sink
from .tracking import Tracker
from .validation import is_valid


def run_detect_only(cfg: Config) -> None:
    """Fase 2: só captura + detecção, desenhando as bounding boxes.

    Serve para validar visualmente que o modelo está achando as placas,
    antes de ligar OCR/votação.
    """
    detector = PlateDetector(cfg.detection)
    for frame in frames(cfg.source):
        dets = detector.detect(frame.image)
        vis = draw_detections(frame.image, dets)
        if not show(vis):
            break
    import cv2
    cv2.destroyAllWindows()


def run_demo(cfg: Config) -> None:
    """Demo SEM YOLO/OCR: detecta a 'placa' do vídeo sintético por visão clássica
    e abre uma janela com o vídeo + bounding box. Só para ver o fluxo funcionando.
    """
    from .demo_detector import DemoDetector

    detector = DemoDetector()
    for frame in frames(cfg.source):
        dets = detector.detect(frame.image)
        vis = draw_detections(frame.image, dets, label="placa (demo)")
        if not show(vis):
            break
    import cv2
    cv2.destroyAllWindows()


def run(cfg: Config) -> None:
    """Pipeline completo."""
    detector = PlateDetector(cfg.detection)
    ocr = PlateOcr(cfg.ocr)
    tracker = Tracker(cfg.tracking, cfg.voting)
    sink = Sink(cfg.output)

    try:
        for frame in frames(cfg.source):
            dets = detector.detect(frame.image)

            for det in dets:
                result = ocr.read(det.crop)
                reading = None
                if result.conf >= cfg.ocr.conf_threshold and is_valid(result.text):
                    reading = result.text

                confirmation = tracker.update(det.bbox, reading)
                if confirmation is not None:
                    # confiança reportada = da detecção que fechou a votação
                    sink.emit(
                        plate=confirmation.plate,
                        timestamp=frame.timestamp,
                        confidence=det.conf,
                        track_id=confirmation.track_id,
                    )

            tracker.age_out()

            if cfg.debug.show_window:
                vis = draw_detections(frame.image, dets)
                if not show(vis):
                    break
    finally:
        sink.close()
        if cfg.debug.show_window:
            import cv2
            cv2.destroyAllWindows()

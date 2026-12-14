"""Chaîne de traitement : une image entre, une image annotée sort.

    image → (miroir) → détection → suivi → dessin → image annotée + mesures

`FrameProcessor` est le seul objet dont ont besoin la ligne de commande,
l'interface graphique et les scripts d'évaluation : tout le reste est
interchangeable (détecteur, réglages, habillage).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from .annotate import Annotator, OverlayInfo, color_for
from .config import AppConfig
from .detectors import Detection, FaceDetector, create_detector
from .tracker import IouTracker, Track


@dataclass
class ProcessedFrame:
    """Résultat du traitement d'une image."""

    frame: np.ndarray
    detections: list[Detection]
    tracks: list[Track]
    fps: float
    processing_ms: float


def draw_landmarks(frame: np.ndarray, detections: Iterable[Detection]) -> None:
    """Dessine les 5 points de repère du visage fournis par YuNet."""
    for detection in detections:
        for index, point in enumerate(detection.landmarks):
            center = (int(point[0]), int(point[1]))
            cv2.circle(frame, center, 2, (250, 250, 250), -1, cv2.LINE_AA)
            cv2.circle(frame, center, 2, color_for(index + 1), 1, cv2.LINE_AA)


class FrameProcessor:
    """Assemble détecteur, suivi et habillage graphique."""

    def __init__(
        self,
        config: AppConfig | None = None,
        detector: FaceDetector | None = None,
        warmup: bool = True,
    ) -> None:
        self.config = config or AppConfig()
        self.detector = detector or create_detector(self.config.detector.kind, self.config.detector)
        self.tracker = IouTracker(self.config.tracker)
        self.annotator = Annotator(self.config.display)
        self.frame_index = 0
        self.started_at = time.perf_counter()
        self._fps = 0.0
        self._last_time: float | None = None
        self.paused = False
        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        """Une image blanche pour payer le coût d'initialisation hors mesure."""
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        try:
            self.detector.detect(dummy)
        except Exception:  # noqa: BLE001 - un échec ici ne doit pas bloquer
            pass

    @property
    def fps(self) -> float:
        return self._fps

    def process(self, frame: np.ndarray, frame_index: int | None = None) -> ProcessedFrame:
        """Détecte, suit et annote une image."""
        self.frame_index = self.frame_index + 1 if frame_index is None else frame_index
        start = time.perf_counter()

        if self.config.display.mirror:
            frame = cv2.flip(frame, 1)

        detections = self.detector.detect(frame)
        height, width = frame.shape[:2]
        tracks = self.tracker.update(detections, (width, height))

        if self.config.display.show_landmarks:
            draw_landmarks(frame, detections)

        now = time.perf_counter()
        if self._last_time is not None:
            instantaneous = 1.0 / max(now - self._last_time, 1e-6)
            self._fps = instantaneous if self._fps == 0.0 else 0.85 * self._fps + 0.15 * instantaneous
        self._last_time = now

        info = OverlayInfo(
            detector_name=self.detector.name,
            fps=self._fps,
            visible=len(tracks),
            detections=len(detections),
            created=self.tracker.created,
            frame_index=self.frame_index,
            elapsed=now - self.started_at,
            paused=self.paused,
        )
        annotated = self.annotator.draw(frame, tracks, info)
        return ProcessedFrame(
            frame=annotated,
            detections=detections,
            tracks=tracks,
            fps=self._fps,
            processing_ms=(time.perf_counter() - start) * 1000.0,
        )

    def close(self) -> None:
        self.detector.close()

    def __enter__(self) -> "FrameProcessor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

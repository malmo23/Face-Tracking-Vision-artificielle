"""Tests de la chaîne image → détection → suivi → annotation, sans modèle réel."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.config import AppConfig, DetectorConfig, DisplayConfig, TrackerConfig
from face_tracking.detectors import Detection, FaceDetector
from face_tracking.pipeline import FrameProcessor


class FakeDetector(FaceDetector):
    """Détecteur factice : renvoie toujours un visage à la position demandée."""

    name = "faux détecteur"

    def __init__(self, box: tuple[float, float, float, float] = (40.0, 30.0, 50.0, 50.0)) -> None:
        super().__init__(DetectorConfig())
        self.box = box
        self.calls = 0
        self.last_frame: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        self.last_frame = frame.copy()
        return [Detection(box=self.box, score=0.9)]


class PipelineTests(unittest.TestCase):
    def make_processor(self, detector: FakeDetector | None = None) -> FrameProcessor:
        config = AppConfig(
            tracker=TrackerConfig(min_hits=1),
            display=DisplayConfig(show_help=False),
        )
        return FrameProcessor(config, detector=detector or FakeDetector(), warmup=False)

    def test_process_returns_annotation_and_metrics(self) -> None:
        processor = self.make_processor()
        frame = np.full((240, 320, 3), 90, dtype=np.uint8)
        result = processor.process(frame, 1)

        self.assertEqual(result.frame.shape, frame.shape)
        self.assertEqual(result.frame.dtype, np.uint8)
        self.assertEqual(len(result.detections), 1)
        self.assertEqual([track.track_id for track in result.tracks], [1])
        self.assertGreaterEqual(result.processing_ms, 0.0)
        self.assertEqual(processor.frame_index, 1)

    def test_identifier_stays_stable(self) -> None:
        processor = self.make_processor()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for index in range(1, 6):
            result = processor.process(frame, index)
        self.assertEqual([track.track_id for track in result.tracks], [1])
        self.assertEqual(processor.tracker.created, 1)
        self.assertGreater(result.fps, 0.0)

    def test_mirror_flips_the_image_seen_by_the_detector(self) -> None:
        import cv2

        detector = FakeDetector()
        config = AppConfig(
            tracker=TrackerConfig(min_hits=1),
            display=DisplayConfig(mirror=True),
        )
        processor = FrameProcessor(config, detector=detector, warmup=False)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :160] = 255
        processor.process(frame, 1)

        self.assertIsNotNone(detector.last_frame)
        self.assertTrue(np.array_equal(detector.last_frame, cv2.flip(frame, 1)))
        self.assertFalse(np.array_equal(detector.last_frame[:, :1], frame[:, :1]))

    def test_paused_flag_is_reported(self) -> None:
        processor = self.make_processor()
        processor.paused = True
        result = processor.process(np.zeros((240, 320, 3), dtype=np.uint8), 1)
        self.assertEqual(result.frame.shape[:2], (240, 320))


if __name__ == "__main__":
    unittest.main()

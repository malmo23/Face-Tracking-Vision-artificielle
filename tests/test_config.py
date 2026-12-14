"""Tests des réglages : validation et calcul de l'échelle de détection."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.config import DetectorConfig, DisplayConfig, TrackerConfig
from face_tracking.detectors import FaceDetector, create_detector, model_path, YUNET_MODEL


class DetectorConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        config = DetectorConfig()
        self.assertEqual(config.max_side, 1280)
        self.assertEqual(config.min_face_size, 24)

    def test_invalid_values_are_rejected(self) -> None:
        for changes in (
            {"scale": 0.1},
            {"scale": 1.5},
            {"max_side": -1},
            {"score_threshold": 0.0},
            {"score_threshold": 1.0},
            {"min_face_size": 4},
            {"nms_threshold": -0.1},
            {"nms_threshold": 1.5},
            {"top_k": 0},
            {"haar_scale_factor": 1.0},
            {"haar_min_neighbors": 0},
            {"haar_min_size": 4},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    DetectorConfig(**changes)

    def test_unknown_detector_is_reported(self) -> None:
        with self.assertRaises(ValueError):
            create_detector("magic", DetectorConfig())

    def test_model_lookup(self) -> None:
        path = model_path(YUNET_MODEL)
        self.assertTrue(str(path).endswith(YUNET_MODEL))


class WorkingImageTests(unittest.TestCase):
    """Vérifie la réduction automatique des images 4K."""

    @staticmethod
    def _detector(**changes: object) -> FaceDetector:
        return FaceDetector(DetectorConfig(**changes))  # type: ignore[arg-type]

    def test_small_frame_is_not_resized(self) -> None:
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        image, scale = self._detector()._working_image(frame)
        self.assertIs(image, frame)
        self.assertEqual(scale, 1.0)

    def test_large_frame_is_capped(self) -> None:
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        image, scale = self._detector()._working_image(frame)
        self.assertEqual(max(image.shape[:2]), 1280)
        self.assertAlmostEqual(scale, 1280 / 3840, places=3)

    def test_manual_scale_still_applies(self) -> None:
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        image, scale = self._detector(scale=0.5)._working_image(frame)
        self.assertEqual(image.shape[:2], (270, 480))
        self.assertEqual(scale, 0.5)

    def test_zero_max_side_disables_the_cap(self) -> None:
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        image, scale = self._detector(max_side=0)._working_image(frame)
        self.assertIs(image, frame)
        self.assertEqual(scale, 1.0)


class ImmutabilityTests(unittest.TestCase):
    def test_configs_are_frozen(self) -> None:
        for config in (DetectorConfig(), TrackerConfig(), DisplayConfig()):
            with self.subTest(config=type(config).__name__):
                with self.assertRaises(Exception):
                    config.kind = "autre"  # type: ignore[misc]


class TrackerConfigTests(unittest.TestCase):
    def test_invalid_values_are_rejected(self) -> None:
        for changes in (
            {"max_distance_ratio": 0.0},
            {"max_size_ratio": 0.5},
            {"max_missed": -1},
            {"min_hits": 0},
            {"trail_length": 0},
            {"velocity_smoothing": 1.5},
            {"box_smoothing": -0.1},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    TrackerConfig(**changes)


if __name__ == "__main__":
    unittest.main()

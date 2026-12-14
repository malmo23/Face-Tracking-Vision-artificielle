"""Tests des entrées/sorties : accents, vidéo temporaire, tailles impaires."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.fileio import VideoSink, read_image, write_image


class ImageIoTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name) / "dossier_éà"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_roundtrip_with_accents(self) -> None:
        image = np.full((32, 48, 3), 200, dtype=np.uint8)
        image[:8, :8] = (10, 20, 30)
        path = self.root / "photo_éà.png"
        self.assertTrue(write_image(path, image))
        self.assertTrue(path.exists())
        again = read_image(path)
        self.assertIsNotNone(again)
        self.assertEqual(again.shape, image.shape)
        self.assertTrue(np.array_equal(again, image))

    def test_missing_file_returns_none(self) -> None:
        self.assertIsNone(read_image(self.root / "absent.png"))

    def test_unknown_suffix_falls_back_to_png(self) -> None:
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        target = self.root / "capture.xyz"
        self.assertTrue(write_image(target, image))
        self.assertTrue(target.with_suffix(".png").exists())

    def test_unwritable_path_returns_false(self) -> None:
        blocker = self.root / "fichier"
        blocker.write_text("x", encoding="utf-8")
        self.assertFalse(write_image(blocker / "image.png", np.zeros((4, 4, 3), np.uint8)))


class VideoSinkTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name) / "sorties_éà"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_writes_and_saves(self) -> None:
        frame = np.full((64, 80, 3), 127, dtype=np.uint8)
        path = self.root / "clip_éà.mp4"
        sink = VideoSink(path, 25.0, (80, 64))
        self.assertTrue(sink.opened)
        for _ in range(5):
            sink.write(frame)
        sink.release()
        self.assertTrue(sink.saved)
        self.assertEqual(sink.written, 5)
        self.assertTrue(path.exists())
        self.assertFalse(list(self.root.glob(".facetrack-*")))

    def test_no_frame_means_no_file(self) -> None:
        path = self.root / "vide.mp4"
        sink = VideoSink(path, 25.0, (80, 64))
        sink.release()
        self.assertFalse(sink.saved)
        self.assertFalse(path.exists())
        self.assertFalse(list(self.root.glob(".facetrack-*")))

    def test_odd_size_is_rounded_down(self) -> None:
        sink = VideoSink(self.root / "impair.mp4", 25.0, (81, 65))
        self.assertEqual(sink.size, (80, 64))
        sink.write(np.zeros((65, 81, 3), dtype=np.uint8))
        sink.release()
        self.assertEqual(sink.written, 1)

    def test_unwritable_target_does_not_raise(self) -> None:
        blocker = self.root / "obstacle"
        blocker.write_text("x", encoding="utf-8")
        sink = VideoSink(blocker / "clip.mp4", 25.0, (80, 64))
        self.assertFalse(sink.opened)
        sink.release()
        self.assertFalse(sink.saved)

    def test_invalid_parameters(self) -> None:
        for fps, size in ((0.0, (80, 64)), (25.0, (0, 0)), (25.0, (1, 64))):
            with self.subTest(fps=fps, size=size):
                sink = VideoSink(self.root / "invalide.mp4", fps, size)
                self.assertFalse(sink.opened)


if __name__ == "__main__":
    unittest.main()

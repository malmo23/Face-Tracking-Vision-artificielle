"""Tests des sources : image fixe, fichier absent, messages d'erreur."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.fileio import write_image
from face_tracking.video import VideoSource, is_image, parse_source


class SourceTests(unittest.TestCase):
    def test_image_detection(self) -> None:
        self.assertTrue(is_image("photo.PNG"))
        self.assertTrue(is_image("photo.jpeg"))
        self.assertFalse(is_image("clip.mp4"))

    def test_parse_source(self) -> None:
        self.assertEqual(parse_source("0"), 0)
        self.assertEqual(parse_source("7"), 7)
        self.assertEqual(parse_source(" clip.mp4 "), "clip.mp4")

    def test_missing_file_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            VideoSource("fichier_absent_12345.mp4")

    def test_unreadable_file_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faux.mp4"
            path.write_bytes(b"pas une video")
            with self.assertRaises(RuntimeError):
                VideoSource(str(path))

    def test_image_source_once_or_loop(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo_éà.png"
            self.assertTrue(write_image(path, np.full((24, 32, 3), 90, np.uint8)))

            source = VideoSource(str(path))
            self.assertTrue(source.is_image)
            self.assertEqual((source.width, source.height), (32, 24))
            ok, frame = source.read()
            self.assertTrue(ok)
            self.assertEqual(frame.shape, (24, 32, 3))
            self.assertFalse(source.read()[0])
            source.release()

            looping = VideoSource(str(path), loop_image=True)
            self.assertTrue(looping.read()[0])
            self.assertTrue(looping.read()[0])
            looping.release()

    def test_to_dict(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.png"
            write_image(path, np.zeros((10, 10, 3), np.uint8))
            source = VideoSource(str(path))
            data = source.to_dict()
            source.release()
            self.assertTrue(data["image_fixe"])
            self.assertEqual(data["largeur"], 10)
            self.assertEqual(data["hauteur"], 10)


if __name__ == "__main__":
    unittest.main()

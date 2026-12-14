"""Tests de la ligne de commande : validation et exécution de bout en bout."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking import cli
from face_tracking.detectors import yunet_available
from face_tracking.fileio import VideoSink
from face_tracking.video import VideoSource, parse_source


class ParseSourceTests(unittest.TestCase):
    def test_webcam_index(self) -> None:
        self.assertEqual(parse_source("0"), 0)
        self.assertEqual(parse_source(1), 1)

    def test_quoted_path(self) -> None:
        self.assertEqual(parse_source('"assets/demo_sequence.mp4"'), "assets/demo_sequence.mp4")

    def test_spaces_are_trimmed(self) -> None:
        self.assertEqual(parse_source("  assets/clip vidéo.mp4  "), "assets/clip vidéo.mp4")


class ParserTests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = cli.build_parser().parse_args([])
        self.assertEqual(args.detector, "yunet")
        self.assertEqual(args.max_side, 1280)
        self.assertEqual(args.scale, 1.0)

    def test_bad_scale_is_rejected(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["--source", "0", "--no-display", "--scale", "2.0"])

    def test_bad_max_side_is_rejected(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["--source", "0", "--no-display", "--max-side", "-5"])

    def test_bad_min_hits_is_rejected(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["--source", "0", "--no-display", "--min-hits", "0"])

    def test_bad_max_frames_is_rejected(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["--source", "0", "--no-display", "--max-frames", "-1"])

    def test_bad_detector_options_are_rejected(self) -> None:
        for option, value in (("--nms", "2.0"), ("--min-neighbors", "0"), ("--score", "1.0")):
            with self.subTest(option=option):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        cli.main(["--source", "0", "--no-display", option, value])

    def test_missing_source_returns_error(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["--source", "fichier_qui_nexiste_pas.mp4", "--no-display"])
        self.assertEqual(code, 1)

    def test_list_detectors(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.main(["--list-detectors"])
        self.assertEqual(code, 0)
        self.assertIn("yunet", buffer.getvalue())


@unittest.skipUnless(yunet_available(), "modèle YuNet absent")
class EndToEndTests(unittest.TestCase):
    """Traite une mini-vidéo et vérifie les fichiers produits."""

    def test_video_to_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "essai_éà"
            root.mkdir()
            video = root / "entrée_éà.mp4"
            frame = np.full((120, 160, 3), 120, dtype=np.uint8)

            sink = VideoSink(video, 10.0, (160, 120))
            self.assertTrue(sink.opened)
            for _ in range(4):
                sink.write(frame)
            sink.release()
            self.assertTrue(sink.saved)

            output = root / "sortie_éà.mp4"
            csv_path = root / "pistes_éà.csv"
            json_path = root / "synthese_éà.json"
            with contextlib.redirect_stdout(io.StringIO()) as log:
                code = cli.main([
                    "--source", str(video),
                    "--output", str(output),
                    "--csv", str(csv_path),
                    "--json", str(json_path),
                    "--no-display",
                    "--max-frames", "2",
                ])
            self.assertEqual(code, 0, log.getvalue())
            self.assertTrue(output.exists())
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())

            summary = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["images_traitees"], 2)

            source = VideoSource(str(video))
            self.assertEqual((source.width, source.height), (160, 120))
            source.release()


if __name__ == "__main__":
    unittest.main()

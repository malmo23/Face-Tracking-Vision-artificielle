"""Tests des mesures : CSV lisible par Excel et synthèse Markdown."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.metrics import (
    CsvTrackWriter,
    FrameRecord,
    StatsRecorder,
    summary_markdown,
)
from face_tracking.tracker import Track


class StatsTests(unittest.TestCase):
    def test_summary_is_complete(self) -> None:
        recorder = StatsRecorder(detector_name="test", source_label="source")
        for index in range(1, 5):
            recorder.add(FrameRecord(index, detections=3, visible=2, fps=25.0, processing_ms=10.0))
        summary = recorder.summary(created=4, finished_lifetimes=[10, 20])

        self.assertEqual(summary["images_traitees"], 4)
        self.assertEqual(summary["detections_totales"], 12)
        self.assertAlmostEqual(summary["detections_par_image"], 3.0)
        self.assertEqual(summary["visages_simultanes_max"], 2)
        self.assertEqual(summary["duree_vie_moyenne"], 15.0)
        self.assertIn("test", summary["detecteur"])

    def test_markdown_contains_french_labels(self) -> None:
        recorder = StatsRecorder(detector_name="test", source_label="source")
        recorder.add(FrameRecord(1, 1, 1, 25.0, 10.0))
        markdown = summary_markdown(recorder.summary(created=1, finished_lifetimes=[]))
        self.assertIn("| Mesure | Valeur |", markdown)
        self.assertIn("Images traitées", markdown)
        self.assertIn("Détecteur", markdown)


class CsvTests(unittest.TestCase):
    def test_csv_has_bom_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pistes_éà.csv"
            track = Track(track_id=7, box=(1.0, 2.0, 30.0, 40.0), hits=3, missed=1)
            with CsvTrackWriter(path) as writer:
                writer.write(12, track)

            raw = path.read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0][0], "image")
            self.assertEqual(rows[1][0], "12")
            self.assertEqual(rows[1][1], "7")
            self.assertEqual(rows[1][6], "0.75")


if __name__ == "__main__":
    unittest.main()

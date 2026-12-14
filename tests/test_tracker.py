"""Tests du suivi : IoU, conservation des identifiants, oubli des pistes."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.config import TrackerConfig
from face_tracking.detectors import Detection
from face_tracking.tracker import IouTracker, iou

FRAME = (640, 480)


def face(x: float, y: float, size: float = 60.0, score: float = 0.9) -> Detection:
    return Detection(box=(x, y, size, size), score=score)


def advance(tracker: IouTracker, detections: list[Detection]):
    """Avance d'une image, avec une taille d'image explicite."""
    return tracker.update(detections, FRAME)


class IouTests(unittest.TestCase):
    def test_identical_boxes(self) -> None:
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjoint_boxes(self) -> None:
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 10, 10)), 0.0)

    def test_half_overlap(self) -> None:
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 1 / 3, places=6)


class TrackerTests(unittest.TestCase):
    def test_identifier_is_stable(self) -> None:
        tracker = IouTracker(TrackerConfig())
        identifiers = []
        for step in range(10):
            tracks = advance(tracker, [face(100 + 3 * step, 100)])
            identifiers.extend(track.track_id for track in tracks)
        self.assertEqual(set(identifiers), {1})
        self.assertEqual(tracker.created, 1)
        self.assertEqual(identifiers[0], 1)

    def test_min_hits_hides_new_tracks(self) -> None:
        tracker = IouTracker(TrackerConfig(min_hits=3))
        self.assertEqual(advance(tracker, [face(100, 100)]), [])
        self.assertEqual(advance(tracker, [face(101, 100)]), [])
        visible = advance(tracker, [face(102, 100)])
        self.assertEqual([track.track_id for track in visible], [1])

    def test_short_occlusion_keeps_identifier(self) -> None:
        tracker = IouTracker(TrackerConfig(max_missed=5))
        advance(tracker, [face(100, 100)])
        advance(tracker, [face(101, 100)])
        for _ in range(4):
            advance(tracker, [])
        visible = advance(tracker, [face(104, 100)])
        self.assertEqual([track.track_id for track in visible], [1])
        self.assertEqual(tracker.created, 1)

    def test_long_occlusion_forgets_track(self) -> None:
        tracker = IouTracker(TrackerConfig(max_missed=2))
        advance(tracker, [face(100, 100)])
        for _ in range(4):
            advance(tracker, [])
        self.assertEqual(tracker.tracks, {})
        self.assertEqual(len(tracker.finished_lifetimes), 1)
        advance(tracker, [face(100, 100)])
        self.assertEqual(tracker.created, 2)

    def test_two_faces_keep_distinct_identifiers(self) -> None:
        tracker = IouTracker(TrackerConfig(min_hits=1))
        first_ids = None
        for step in range(8):
            tracks = advance(tracker, [face(100 + 2 * step, 100), face(400 - 2 * step, 300)])
            self.assertEqual(len(tracks), 2)
            identifiers = [track.track_id for track in tracks]
            if first_ids is None:
                first_ids = identifiers
            self.assertEqual(identifiers, first_ids)
        self.assertEqual(tracker.created, 2)

    def test_far_detection_starts_a_new_track(self) -> None:
        tracker = IouTracker(TrackerConfig(min_hits=1, max_distance_ratio=0.05))
        advance(tracker, [face(10, 10)])
        tracks = advance(tracker, [face(600, 440)])
        self.assertEqual(tracker.created, 2)
        self.assertEqual([track.track_id for track in tracks], [2])

    def test_trail_is_bounded(self) -> None:
        tracker = IouTracker(TrackerConfig(trail_length=5))
        for step in range(20):
            advance(tracker, [face(100 + step, 100)])
        track = tracker.tracks[1]
        self.assertLessEqual(len(track.history), 5)

    def test_reset_clears_state(self) -> None:
        tracker = IouTracker()
        advance(tracker, [face(100, 100)])
        tracker.reset()
        self.assertEqual(tracker.tracks, {})
        self.assertEqual(tracker.created, 0)


if __name__ == "__main__":
    unittest.main()

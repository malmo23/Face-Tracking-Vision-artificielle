"""Génère les figures du rapport à partir des fichiers du projet.

    python tools/capture_figures.py

Produit dans `figures/` :
    comparaison_detecteurs.png  Haar contre YuNet sur une même photo
    suivi_en_action.png         quatre images de la séquence de démonstration
    points_visage.png           les cinq points de repère fournis par YuNet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from face_tracking.annotate import Annotator, OverlayInfo, draw_detections, _ascii  # noqa: E402
from face_tracking.config import AppConfig, DisplayConfig, DetectorConfig, FIGURES_DIR  # noqa: E402
from face_tracking.detectors import create_detector, haar_available  # noqa: E402
from face_tracking.fileio import read_image, write_image  # noqa: E402
from face_tracking.pipeline import FrameProcessor  # noqa: E402

BACKGROUND = (20, 23, 28)


def caption(image: np.ndarray, title: str, subtitle: str = "", width: int | None = None) -> np.ndarray:
    """Ajoute un bandeau de titre au-dessus de l'image."""
    if width is not None and image.shape[1] != width:
        ratio = width / image.shape[1]
        image = cv2.resize(image, (width, int(image.shape[0] * ratio)), interpolation=cv2.INTER_AREA)
    bar_height = 54 if subtitle else 38
    bar = np.full((bar_height, image.shape[1], 3), BACKGROUND, dtype=np.uint8)
    cv2.putText(bar, _ascii(title), (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(bar, _ascii(subtitle), (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (150, 160, 175), 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def hstack(images: list[np.ndarray], gap: int = 10) -> np.ndarray:
    """Assemble des images horizontalement sur un fond sombre."""
    height = max(image.shape[0] for image in images)
    padded = []
    for image in images:
        if image.shape[0] < height:
            filler = np.full((height - image.shape[0], image.shape[1], 3), BACKGROUND, dtype=np.uint8)
            image = np.vstack([image, filler])
        padded.append(image)
        padded.append(np.full((height, gap, 3), BACKGROUND, dtype=np.uint8))
    return np.hstack(padded[:-1])


def grid(images: list[np.ndarray], columns: int = 2, gap: int = 10) -> np.ndarray:
    """Assemble des images en grille."""
    rows = []
    for start in range(0, len(images), columns):
        chunk = images[start:start + columns]
        while len(chunk) < columns:
            chunk.append(np.full_like(chunk[0], BACKGROUND))
        rows.append(hstack(chunk, gap))
        rows.append(np.full((gap, rows[-1].shape[1], 3), BACKGROUND, dtype=np.uint8))
    return np.vstack(rows[:-1])


def detector_panel(image: np.ndarray, kind: str, width: int = 640) -> np.ndarray:
    """Détecte une image avec un détecteur donné et renvoie le panneau annoté."""
    detector = create_detector(kind, DetectorConfig(kind=kind, score_threshold=0.6, max_side=0))
    panel = image.copy()
    started = time.perf_counter()
    detections = detector.detect(panel)
    elapsed = (time.perf_counter() - started) * 1000
    draw_detections(panel, detections, color=(90, 220, 140) if kind == "yunet" else (70, 170, 255))
    panel = cv2.resize(panel, (width, int(panel.shape[0] * width / panel.shape[1])),
                       interpolation=cv2.INTER_AREA)
    label = "YuNet (reseau de neurones)" if kind == "yunet" else "Haar Cascade (classique)"
    return caption(panel, label, f"{len(detections)} visages detectes en {elapsed:.0f} ms")


def figure_comparison(source: Path, destination: Path) -> bool:
    image = read_image(source)
    if image is None:
        print(f"Image introuvable : {source}")
        return False
    # On travaille à une largeur raisonnable pour que la figure reste lisible.
    width = 1400
    if image.shape[1] > width:
        image = cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])),
                           interpolation=cv2.INTER_AREA)
    panels = []
    panels.append(detector_panel(image, "yunet", width=680))
    if haar_available():
        panels.append(detector_panel(image, "haar", width=680))
    figure = hstack(panels, gap=12)
    if not write_image(destination, figure):
        print(f"Impossible d'écrire {destination}")
        return False
    print(f"Figure : {destination}")
    return True


def figure_tracking(video: Path, destination: Path) -> bool:
    config = AppConfig(
        detector=DetectorConfig(kind="yunet", score_threshold=0.6),
        display=DisplayConfig(show_trails=True, show_help=False),
    )
    processor = FrameProcessor(config)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        print(f"Vidéo introuvable : {video}\nLancez tools/make_demo_video.py")
        return False
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    wanted = {int(total * ratio) for ratio in (0.12, 0.38, 0.64, 0.88)}
    panels = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            result = processor.process(frame, index)
            if index in wanted:
                panels.append(caption(result.frame, f"Image {index}",
                                      f"{len(result.tracks)} visages suivis, "
                                      f"{processor.tracker.created} identifiants crees"))
            if len(panels) == 4 and index > max(wanted):
                break
    finally:
        capture.release()
        processor.close()
    if not panels:
        return False
    figure = grid([cv2.resize(panel, (760, int(panel.shape[0] * 760 / panel.shape[1])),
                              interpolation=cv2.INTER_AREA) for panel in panels], columns=2)
    if not write_image(destination, figure):
        print(f"Impossible d'écrire {destination}")
        return False
    print(f"Figure : {destination}")
    return True


def figure_landmarks(source: Path, destination: Path) -> bool:
    image = read_image(source)
    if image is None:
        return False
    detector = create_detector("yunet", DetectorConfig(kind="yunet", score_threshold=0.7, max_side=0))
    detections = sorted(detector.detect(image), key=lambda d: d.area, reverse=True)
    if not detections:
        return False
    best = detections[len(detections) // 2]  # un visage de taille moyenne, plus lisible
    x, y, w, h = best.box
    margin = 0.45
    x0 = max(int(x - w * margin), 0)
    y0 = max(int(y - h * margin), 0)
    x1 = min(int(x + w * (1 + margin)), image.shape[1])
    y1 = min(int(y + h * (1 + margin)), image.shape[0])
    crop = image[y0:y1, x0:x1].copy()
    shift = np.array([x0, y0], dtype=np.float64)
    box = (int(x - x0), int(y - y0), int(w), int(h))
    cv2.rectangle(crop, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (90, 220, 140), 2)
    for point in best.landmarks:
        center = tuple(int(v) for v in (np.array(point) - shift))
        cv2.circle(crop, center, 3, (0, 220, 255), -1, cv2.LINE_AA)
    scale = max(2.0, 320 / max(crop.shape[1], 1))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    crop = caption(crop, "Points de repere YuNet",
                   "yeux, nez, coins de bouche : fournis par le reseau")
    if not write_image(destination, crop):
        print(f"Impossible d'écrire {destination}")
        return False
    print(f"Figure : {destination}")
    return True


def main() -> int:
    source = ROOT / "assets" / "source_group.jpg"
    video = ROOT / "assets" / "demo_sequence.mp4"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    produced = 0
    produced += figure_comparison(source, FIGURES_DIR / "comparaison_detecteurs.png")
    produced += figure_landmarks(source, FIGURES_DIR / "points_visage.png")
    if video.exists():
        produced += figure_tracking(video, FIGURES_DIR / "suivi_en_action.png")
    else:
        print("Séquence absente : lancez tools/make_demo_video.py pour la créer.")
    print(f"\n{produced} figure(s) générée(s) dans {FIGURES_DIR}")
    return 0 if produced else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())

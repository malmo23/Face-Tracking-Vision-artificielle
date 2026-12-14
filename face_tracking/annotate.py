"""Dessin des rectangles, identifiants, traînées et compteurs sur l'image.

Tout se fait avec OpenCV (`cv2.rectangle`, `cv2.putText`...). Comme la police
Hershey d'OpenCV ne sait pas afficher les accents, un petit utilitaire
(`_ascii`) les retire au moment du dessin : le code source peut rester en
français accentué.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from .config import DisplayConfig
from .tracker import Track, to_int_box

# Couleurs BGR bien distinctes, lisibles sur fond clair comme sur fond sombre.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (80, 200, 120),
    (70, 165, 255),
    (255, 145, 70),
    (215, 105, 255),
    (60, 220, 240),
    (135, 135, 255),
    (90, 235, 255),
    (120, 255, 175),
    (255, 105, 165),
    (160, 255, 100),
    (200, 200, 90),
    (255, 180, 120),
)

WHITE = (240, 240, 240)
DARK = (16, 18, 22)
ACCENT = (235, 200, 80)


def color_for(track_id: int) -> tuple[int, int, int]:
    """Couleur stable pour un identifiant donné."""
    return PALETTE[(track_id - 1) % len(PALETTE)]


def _ascii(text: str) -> str:
    """Retire les accents, car la police OpenCV ne les connaît pas."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _panel(frame: np.ndarray, x: int, y: int, width: int, height: int,
           color: tuple[int, int, int] = DARK, alpha: float = 0.62) -> None:
    """Rectangle semi-transparent, dessiné sans recopier toute l'image."""
    height_frame, width_frame = frame.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, width_frame), min(y + height, height_frame)
    if x1 <= x0 or y1 <= y0:
        return
    region = frame[y0:y1, x0:x1]
    tint = np.empty_like(region)
    tint[:] = color
    cv2.addWeighted(tint, alpha, region, 1.0 - alpha, 0.0, region)


def _corner_box(frame: np.ndarray, box: tuple[int, int, int, int],
                color: tuple[int, int, int], thickness: int = 2) -> None:
    """Rectangle fin + coins épais : rendu net sans surcharger l'image."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
    length = max(8, min(w, h) // 4)
    for (px, py, dx, dy) in (
        (x, y, 1, 1),
        (x + w, y, -1, 1),
        (x, y + h, 1, -1),
        (x + w, y + h, -1, -1),
    ):
        cv2.line(frame, (px, py), (px + dx * length, py), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * length), color, thickness, cv2.LINE_AA)


@dataclass
class OverlayInfo:
    """Informations affichées dans le bandeau (HUD)."""

    detector_name: str = ""
    fps: float = 0.0
    visible: int = 0
    detections: int = 0
    created: int = 0
    frame_index: int = 0
    elapsed: float = 0.0
    paused: bool = False


class Annotator:
    """Applique tout l'habillage graphique sur une image."""

    def __init__(self, config: DisplayConfig | None = None) -> None:
        self.config = config or DisplayConfig()

    def draw(self, frame: np.ndarray, tracks: list[Track], info: OverlayInfo) -> np.ndarray:
        """Dessine les pistes puis le bandeau et renvoie l'image annotée."""
        for track in tracks:
            if self.config.show_trails:
                self._draw_trail(frame, track)
        for track in tracks:
            self._draw_track(frame, track)
        if self.config.show_hud:
            self._draw_hud(frame, info)
        if self.config.show_help:
            self._draw_help(frame)
        return frame

    # -- éléments ------------------------------------------------------------
    def _draw_trail(self, frame: np.ndarray, track: Track) -> None:
        points = track.history
        if len(points) < 3:
            return
        # Si le visage bouge à peine, la traînée se réduit à des points : on l'omet.
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        extent = max(max(xs) - min(xs), max(ys) - min(ys))
        if extent < max(24.0, 0.6 * track.box[2]):
            return
        color = color_for(track.track_id)
        count = len(points)
        for index in range(1, count):
            ratio = index / count
            shade = tuple(int(channel * (0.25 + 0.75 * ratio)) for channel in color)
            start = (int(points[index - 1][0]), int(points[index - 1][1]))
            end = (int(points[index][0]), int(points[index][1]))
            cv2.line(frame, start, end, shade, 2 if ratio > 0.6 else 1, cv2.LINE_AA)

    def _draw_track(self, frame: np.ndarray, track: Track) -> None:
        cfg = self.config
        color = color_for(track.track_id)
        box = to_int_box(track.box)
        x, y, w, h = box
        _corner_box(frame, box, color, cfg.box_thickness)

        if not (cfg.show_ids or cfg.show_confidence):
            return

        label = f"Visage {track.track_id}"
        if cfg.show_confidence:
            label += f"  {track.score * 100:.0f}%"
        if w < cfg.label_min_width:
            return  # visage trop petit : on garde le cadre, sans étiquette

        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), baseline = cv2.getTextSize(_ascii(label), font, cfg.font_scale, 1)
        pad_x, pad_y = 6, 4
        label_h = text_h + baseline + 2 * pad_y
        label_y = y - label_h - 2
        if label_y < 0:  # pas de place au-dessus : on colle le libellé dans le cadre
            label_y = y + 2
        label_w = text_w + 2 * pad_x
        _panel(frame, x, label_y, label_w, label_h, color=color, alpha=0.85)
        baseline_y = label_y + label_h - pad_y - baseline
        cv2.putText(frame, _ascii(label), (x + pad_x, baseline_y), font, cfg.font_scale,
                    DARK, 1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, info: OverlayInfo) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        small = max(0.40, self.config.font_scale - 0.12)
        lines = [
            (f"Visages : {info.visible}", 0.58),
            (f"FPS : {info.fps:5.1f}   ID : {info.created}", small),
        ]
        if info.detector_name:
            lines.append((info.detector_name, small))

        width = 0
        for text, scale in lines:
            (text_w, _), _ = cv2.getTextSize(_ascii(text), font, scale, 1)
            width = max(width, text_w)
        width += 24
        line_height = 22
        height = line_height * len(lines) + 12

        frame_height, frame_width = frame.shape[:2]
        # Bandeau en bas à gauche : les visages occupent plutôt le centre.
        x = 12
        y = max(0, frame_height - height - 12)
        _panel(frame, x, y, width, height, color=DARK, alpha=0.66)
        cv2.line(frame, (x, y), (x, y + height), ACCENT, 2)
        text_y = y + 10
        for text, scale in lines:
            cv2.putText(frame, _ascii(text), (x + 14, text_y + 6), font, scale, WHITE, 1, cv2.LINE_AA)
            text_y += line_height
        if info.paused:
            cv2.putText(frame, "PAUSE", (frame_width - 120, 40), font, 0.9, ACCENT, 2, cv2.LINE_AA)

    def _draw_help(self, frame: np.ndarray) -> None:
        text = "Q quitter  |  S capture  |  ESPACE pause  |  T traînées  |  H aide"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.38, self.config.font_scale - 0.14)
        (text_w, text_h), baseline = cv2.getTextSize(_ascii(text), font, scale, 1)
        height_frame, width_frame = frame.shape[:2]
        panel_w = text_w + 20
        panel_h = text_h + baseline + 10
        x = max(12, width_frame - panel_w - 14)
        y = max(0, height_frame - panel_h - 12)
        _panel(frame, x, y, panel_w, panel_h, color=DARK, alpha=0.55)
        cv2.putText(frame, _ascii(text), (x + 10, y + panel_h - baseline - 4), font, scale,
                    WHITE, 1, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, detections, color: tuple[int, int, int] = ACCENT) -> None:
    """Dessine uniquement les détections brutes (utile pour les figures)."""
    for detection in detections:
        box = to_int_box(detection.box)
        _corner_box(frame, box, color, 1)

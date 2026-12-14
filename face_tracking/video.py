"""Lecture d'une source vidéo : webcam, fichier vidéo ou image fixe.

La classe `VideoSource` masque les différences entre ces trois cas pour que
le reste du programme n'ait qu'à appeler `read()` en boucle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .config import IMAGE_SUFFIXES
from .fileio import read_image


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def parse_source(value: str | int) -> int | str:
    """Convertit "0" en 0 (index de webcam) et garde les chemins tels quels.

    Les espaces et les guillemets collés par l'utilisateur (glisser-déposer dans
    PowerShell) sont retirés, sans toucher aux espaces internes d'un chemin.
    """
    if isinstance(value, int):
        return value
    text = str(value).strip().strip('"').strip("'")
    return int(text) if text.isdigit() else text


class VideoSource:
    """Source d'images : webcam, fichier vidéo ou image fixe."""

    def __init__(self, source: str | int, loop_image: bool = False) -> None:
        self.raw_source = parse_source(source)
        self.is_image = isinstance(self.raw_source, str) and is_image(self.raw_source)
        self.loop_image = loop_image
        self._image: np.ndarray | None = None
        self._image_done = False
        self._capture: cv2.VideoCapture | None = None

        if self.is_image:
            image = read_image(self.raw_source)
            if image is None:
                raise FileNotFoundError(
                    f"Image illisible ou introuvable : {self.raw_source}"
                )
            self._image = image
            self.width = image.shape[1]
            self.height = image.shape[0]
            self.fps = 25.0
            self.frame_count = 1
            self.label = f"image {Path(str(self.raw_source)).name}"
            return

        # CAP_DSHOW accélère l'ouverture de la webcam sous Windows, mais certaines
        # caméras virtuelles (OBS, captures) ne répondent qu'au backend par défaut :
        # on réessaie donc avec CAP_ANY avant d'abandonner.
        if isinstance(self.raw_source, int) and sys.platform.startswith("win"):
            self._capture = cv2.VideoCapture(self.raw_source, cv2.CAP_DSHOW)
            if not self._capture.isOpened():
                self._capture.release()
                self._capture = cv2.VideoCapture(self.raw_source)
        else:
            self._capture = cv2.VideoCapture(self.raw_source)
        if not self._capture.isOpened():
            if isinstance(self.raw_source, int):
                raise RuntimeError(
                    f"Webcam {self.raw_source} inaccessible. "
                    "Vérifiez qu'elle est branchée et qu'aucune autre application "
                    "ne l'utilise, puis essayez --source 1."
                )
            if "://" not in str(self.raw_source) and not Path(str(self.raw_source)).exists():
                raise FileNotFoundError(
                    f"Fichier introuvable : {self.raw_source}"
                )
            raise RuntimeError(
                f"Impossible de lire {self.raw_source!r}. "
                "Le format ou le codec n'est peut-être pas pris en charge ; "
                "convertissez la vidéo en MP4 H.264."
            )
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 0 < fps <= 240 else 25.0
        self.frame_count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.label = f"webcam {self.raw_source}" if isinstance(self.raw_source, int) else Path(str(self.raw_source)).name

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Renvoie (succès, image). Les images fixes peuvent être rejouées en boucle."""
        if self.is_image:
            if self._image is None:
                return False, None
            if self._image_done and not self.loop_image:
                return False, None
            self._image_done = True
            return True, self._image.copy()

        assert self._capture is not None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def to_dict(self) -> dict[str, object]:
        return {
            "source": str(self.raw_source),
            "label": self.label,
            "largeur": self.width,
            "hauteur": self.height,
            "fps_declare": round(self.fps, 2),
            "images_annoncees": self.frame_count,
            "image_fixe": self.is_image,
        }

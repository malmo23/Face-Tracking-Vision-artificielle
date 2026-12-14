"""Lecture et écriture de fichiers, robustes aux chemins accentués.

OpenCV pose un problème connu sous Windows : `cv2.imread` et `cv2.imwrite`
passent le chemin à des bibliothèques C qui utilisent la page de code locale.
Un fichier `vidéo_élève.png` est alors écrit ou cherché sous un nom différent
(« image_Ǹ��.png »). Les octets transitent donc par NumPy, qui utilise les
appels Unicode de Windows : plus aucune dépendance à la page de code.

Les vidéos écrites passent par un fichier temporaire ASCII, puis sont renommées
à la fermeture. Cela évite aussi les fichiers de sortie vides ou tronqués quand
le codec refuse un nom ou quand le programme s'arrête en cours d'écriture.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def read_image(path: str | Path) -> np.ndarray | None:
    """Lit une image (BGR) même si le chemin contient des accents ou des espaces."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def write_image(path: str | Path, image: np.ndarray, *, quality: int | None = None) -> bool:
    """Écrit une image ; renvoie False (sans lever d'exception) en cas d'échec."""
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        suffix = ".png"
        destination = destination.with_suffix(".png")
    params: list[int] = []
    if quality is not None and suffix in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    try:
        ok, buffer = cv2.imencode(suffix, image, params)
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        buffer.tofile(str(destination))
    except OSError:
        return False
    return True


def _codec_for(suffix: str) -> str:
    """Codec OpenCV adapté au conteneur demandé."""
    if suffix in (".avi",):
        return "XVID"
    if suffix in (".mkv", ".mov", ".mp4", ".m4v"):
        return "mp4v"
    return "MJPG"


class VideoSink:
    """Écriture d'une vidéo via un fichier temporaire, puis renommage atomique.

    API volontairement proche de `cv2.VideoWriter` (`opened`, `write`,
    `release`) pour rester lisible dans la ligne de commande et l'interface.
    Les dimensions sont arrondies à des nombres pairs : plusieurs codecs
    (dont mp4v) refusent les largeurs ou hauteurs impaires.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.saved = False
        self.written = 0
        self.errors = 0
        self._writer: cv2.VideoWriter | None = None
        if not self.path.suffix:
            self.path = self.path.with_suffix(".mp4")
        # Nom ASCII court : certains codecs refusent les caractères accentués.
        self._temporary = self.path.parent / f".facetrack-{uuid.uuid4().hex[:8]}{self.path.suffix}"
        width = max(int(size[0]) - int(size[0]) % 2, 2)
        height = max(int(size[1]) - int(size[1]) % 2, 2)
        self.size = (width, height)
        self.opened = False
        if fps <= 0 or size[0] < 2 or size[1] < 2:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            codec = _codec_for(self.path.suffix.lower())
            self._writer = cv2.VideoWriter(
                str(self._temporary),
                cv2.VideoWriter.fourcc(*codec),
                float(fps),
                self.size,
            )
            self.opened = bool(self._writer.isOpened())
        except (OSError, cv2.error):
            self._writer = None

    def write(self, frame: np.ndarray) -> None:
        """Ajoute une image ; les dimensions sont ajustées si nécessaire."""
        if not self.opened or self._writer is None:
            return
        height, width = frame.shape[:2]
        if (width, height) != self.size:
            if width >= self.size[0] and height >= self.size[1]:
                frame = frame[: self.size[1], : self.size[0]]
            else:
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        try:
            self._writer.write(frame)
            self.written += 1
        except cv2.error:
            self.errors += 1

    def release(self) -> None:
        """Finalise la vidéo et la renomme ; supprime le temporaire si vide."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        try:
            if (self.opened and self.written > 0
                    and self._temporary.exists() and self._temporary.stat().st_size > 0):
                os.replace(self._temporary, self.path)
                self.saved = True
            else:
                self._temporary.unlink(missing_ok=True)
        except OSError:
            self._temporary.unlink(missing_ok=True)
            self.saved = False

    def __enter__(self) -> "VideoSink":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

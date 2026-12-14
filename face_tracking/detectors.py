"""Détecteurs de visages.

Deux détecteurs sont proposés derrière la même interface `FaceDetector.detect` :

* `YuNetDetector` : réseau de neurones convolutif (modèle ONNX de 230 Ko fourni
  par l'équipe OpenCV). Rapide et robuste aux petits visages et aux profils.
* `HaarDetector` : classificateur en cascade historique, très pédagogique mais
  sensible à la pose et à la lumière.

Les deux renvoient une liste de `Detection` exprimée **dans les coordonnées de
l'image d'origine**, même lorsque le détecteur travaille sur une image réduite
(paramètre `scale`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import MODELS_DIR, DetectorConfig

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
HAAR_FRONTAL_MODEL = "haarcascade_frontalface_default.xml"

_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Detection:
    """Un visage détecté dans une image."""

    box: tuple[float, float, float, float]  # x, y, largeur, hauteur
    score: float = 1.0  # confiance entre 0 et 1 (1.0 pour Haar)
    landmarks: tuple[tuple[float, float], ...] = field(default_factory=tuple)

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2.0, y + h / 2.0

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


def models_dir() -> Path:
    """Dossier des modèles (surchargeable avec la variable FACE_TRACKING_MODELS)."""
    override = os.environ.get("FACE_TRACKING_MODELS")
    return Path(override) if override else MODELS_DIR


def model_path(filename: str) -> Path:
    """Chemin d'un modèle, en acceptant aussi les fichiers posés à la racine."""
    candidates = [
        models_dir() / filename,
        _REPO_ROOT / filename,
        _REPO_ROOT / "models" / filename,
        Path.cwd() / filename,
        Path.cwd() / "models" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return models_dir() / filename


def yunet_available() -> bool:
    """Vrai si le module OpenCV expose FaceDetectorYN et si le modèle est présent."""
    return hasattr(cv2, "FaceDetectorYN") and model_path(YUNET_MODEL).exists()


def haar_available() -> bool:
    """Vrai si CascadeClassifier existe et si le fichier XML est présent.

    OpenCV 5 a retiré `CascadeClassifier` et livré sans fichiers Haar : le
    projet embarque donc ses propres XML et sait le signaler proprement.
    """
    if not hasattr(cv2, "CascadeClassifier"):
        return False
    return model_path(HAAR_FRONTAL_MODEL).exists()


class FaceDetector:
    """Interface commune aux détecteurs."""

    name = "detector"

    def detect(self, frame: np.ndarray) -> list[Detection]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        """Libère les ressources éventuelles (rien par défaut)."""

    # -- utilitaires partagés -------------------------------------------------
    def _working_image(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Réduit l'image et renvoie (image de travail, facteur appliqué).

        Deux limites se combinent : le réglage `scale` choisi par l'utilisateur
        et `max_side`, qui évite d'envoyer une image 4K entière au détecteur.
        Une vidéo 960×540 n'est donc jamais réduite avec les réglages par défaut,
        tandis qu'une vidéo 4K l'est fortement : c'est ce qui rend le programme
        utilisable sur un ordinateur sans carte graphique.
        """
        height, width = frame.shape[:2]
        scale = self.config.scale
        if self.config.max_side > 0:
            scale = min(scale, self.config.max_side / max(height, width, 1))
        if scale >= 0.999:
            return frame, 1.0
        resized = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return resized, scale

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config

    def _clip(self, box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
        """Ramène un rectangle dans les limites de l'image."""
        x, y, w, h = box
        x = min(max(x, 0.0), max(width - 1.0, 0.0))
        y = min(max(y, 0.0), max(height - 1.0, 0.0))
        w = min(w, float(width) - x)
        h = min(h, float(height) - y)
        return float(x), float(y), float(max(w, 1.0)), float(max(h, 1.0))

    def _big_enough(self, box: tuple[float, float, float, float]) -> bool:
        """Écarte les détections trop petites pour être suivies de façon fiable."""
        size = self.config.min_face_size
        return box[2] >= size and box[3] >= size


class YuNetDetector(FaceDetector):
    """Détecteur YuNet (réseau de neurones ONNX) via `cv2.FaceDetectorYN`."""

    name = "YuNet (réseau de neurones)"

    def __init__(self, config: DetectorConfig | None = None) -> None:
        super().__init__(config or DetectorConfig())
        path = model_path(YUNET_MODEL)
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "Cette version d'OpenCV ne fournit pas FaceDetectorYN "
                f"(version installée : {cv2.__version__}). Installez opencv-python < 5."
            )
        if not path.exists():
            raise FileNotFoundError(
                f"Modèle YuNet introuvable : {path}\n"
                "Lancez  python tools/fetch_models.py  pour le télécharger."
            )
        self._detector = cv2.FaceDetectorYN.create(
            str(path),
            "",
            (320, 320),  # taille provisoire, ajustée à chaque image
            float(self.config.score_threshold),
            float(self.config.nms_threshold),
            int(self.config.top_k),
        )
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        image, scale = self._working_image(frame)
        work_h, work_w = image.shape[:2]
        if self._input_size != (work_w, work_h):
            self._detector.setInputSize((work_w, work_h))
            self._input_size = (work_w, work_h)

        _, faces = self._detector.detect(image)
        if faces is None:
            return []

        detections: list[Detection] = []
        for row in faces:
            x, y, w, h = (float(v) / scale for v in row[:4])
            score = float(row[-1])
            points = tuple(
                (float(row[4 + 2 * i]) / scale, float(row[5 + 2 * i]) / scale) for i in range(5)
            )
            if w < 2 or h < 2:
                continue
            clipped = self._clip((x, y, w, h), width, height)
            if not self._big_enough(clipped):
                continue
            detections.append(
                Detection(box=clipped, score=score, landmarks=points)
            )
        return detections


class HaarDetector(FaceDetector):
    """Détecteur Haar Cascade (méthode classique de Viola & Jones)."""

    name = "Haar Cascade (classique)"

    def __init__(self, config: DetectorConfig | None = None) -> None:
        super().__init__(config or DetectorConfig())
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "Cette version d'OpenCV ne fournit plus CascadeClassifier "
                f"(version installée : {cv2.__version__}). Installez opencv-python < 5."
            )
        path = model_path(HAAR_FRONTAL_MODEL)
        if not path.exists():
            raise FileNotFoundError(
                f"Fichier Haar introuvable : {path}\n"
                "Lancez  python tools/fetch_models.py  pour le télécharger."
            )
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise RuntimeError(f"Impossible de charger le classificateur Haar : {path}")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        image, scale = self._working_image(frame)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # améliore le contraste avant la détection

        min_size = max(int(self.config.haar_min_size * scale), 8)
        raw = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self.config.haar_scale_factor,
            minNeighbors=self.config.haar_min_neighbors,
            minSize=(min_size, min_size),
        )
        detections: list[Detection] = []
        for x, y, w, h in raw:
            box = self._clip((float(x) / scale, float(y) / scale,
                              float(w) / scale, float(h) / scale), width, height)
            if not self._big_enough(box):
                continue
            detections.append(Detection(box=box))
        return detections


def create_detector(kind: str | None = None, config: DetectorConfig | None = None) -> FaceDetector:
    """Fabrique le détecteur demandé et lève une erreur claire si indisponible."""
    cfg = config or DetectorConfig()
    kind = (kind or cfg.kind).lower()
    if kind in ("yunet", "dnn", "neurone"):
        return YuNetDetector(cfg)
    if kind in ("haar", "cascade"):
        return HaarDetector(cfg)
    raise ValueError(f"Détecteur inconnu : {kind!r} (attendu : 'yunet' ou 'haar')")


def available_detectors() -> dict[str, bool]:
    """Tableau de disponibilité, utilisé par la ligne de commande et l'interface."""
    return {
        "yunet": yunet_available(),
        "haar": haar_available(),
    }

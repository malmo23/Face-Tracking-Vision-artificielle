"""Paramètres centralisés du projet.

Tous les réglages sont regroupés ici sous forme de dataclasses immuables
(`frozen=True`). On peut donc les passer à n'importe quelle fonction sans
craindre qu'elle les modifie par erreur : pour changer une valeur on utilise
`dataclasses.replace(cfg, champ=valeur)`.

Les identifiants restent en anglais (standard dans le code), les commentaires,
les docstrings et les textes affichés à l'écran sont en français.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Racine du projet = dossier qui contient le paquet `face_tracking/`.
# Dans un exécutable PyInstaller, les ressources sont extraites dans `_MEIPASS`
# (lecture seule) : les fichiers produits vont donc à côté de l'exécutable.
FROZEN = bool(getattr(sys, "frozen", False))
if FROZEN:
    PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
OUTPUT_DIR = (Path(sys.executable).resolve().parent / "output") if FROZEN else PROJECT_ROOT / "output"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Sources vidéo acceptées par `VideoSource`.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


@dataclass(frozen=True)
class DetectorConfig:
    """Réglages du détecteur de visages."""

    kind: str = "yunet"  # "yunet" (réseau de neurones) ou "haar" (classique)
    scale: float = 1.0  # 1.0 = pleine résolution, 0.5 = deux fois plus rapide
    max_side: int = 1280  # réduit automatiquement les images plus grandes (0 = aucune limite)
    min_face_size: int = 24  # côté minimal d'un visage retenu, en pixels
    # YuNet (FaceDetectorYN) :
    score_threshold: float = 0.6  # confiance minimale pour garder une détection
    nms_threshold: float = 0.3  # suppression des rectangles qui se recouvrent
    top_k: int = 500
    # Haar Cascade :
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_size: int = 30

    def __post_init__(self) -> None:
        if not 0.2 <= self.scale <= 1.0:
            raise ValueError("scale doit être compris entre 0.2 et 1.0")
        if self.max_side < 0:
            raise ValueError("max_side doit être positif ou nul (0 = pleine résolution)")
        if not 0.0 < self.score_threshold < 1.0:
            raise ValueError("score_threshold doit être compris entre 0 et 1")
        if not 0.0 <= self.nms_threshold <= 1.0:
            raise ValueError("nms_threshold doit être compris entre 0 et 1")
        if self.top_k < 1:
            raise ValueError("top_k doit valoir au moins 1")
        if self.haar_scale_factor <= 1.0:
            raise ValueError("haar_scale_factor doit être strictement supérieur à 1")
        if self.haar_min_neighbors < 1:
            raise ValueError("haar_min_neighbors doit valoir au moins 1")
        if self.haar_min_size < 8:
            raise ValueError("haar_min_size doit valoir au moins 8 pixels")
        if self.min_face_size < 8:
            raise ValueError("min_face_size doit valoir au moins 8 pixels")


@dataclass(frozen=True)
class TrackerConfig:
    """Réglages de l'association entre deux images successives."""

    max_distance_ratio: float = 0.10  # rayon accepté, en fraction de la diagonale
    max_size_ratio: float = 1.8  # deux tailles (aires) trop différentes ne s'apparient pas
    max_missed: int = 20  # images manquées avant d'oublier un identifiant
    min_hits: int = 2  # détections nécessaires avant d'afficher un identifiant
    velocity_smoothing: float = 0.45  # lissage de la vitesse estimée (0 = figée)
    box_smoothing: float = 0.35  # lissage du rectangle affiché
    trail_length: int = 28  # nombre de positions gardées pour la traînée

    def __post_init__(self) -> None:
        if self.max_distance_ratio <= 0:
            raise ValueError("max_distance_ratio doit être strictement positif")
        if self.max_size_ratio < 1.0:
            raise ValueError("max_size_ratio doit valoir au moins 1.0")
        if self.max_missed < 0:
            raise ValueError("max_missed doit être positif ou nul")
        if self.min_hits < 1:
            raise ValueError("min_hits doit valoir au moins 1")
        if self.trail_length < 1:
            raise ValueError("trail_length doit valoir au moins 1")
        for name in ("velocity_smoothing", "box_smoothing"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} doit être compris entre 0 et 1")


@dataclass(frozen=True)
class DisplayConfig:
    """Réglages de l'affichage (fenêtre, vidéo enregistrée, captures)."""

    show_trails: bool = True
    show_ids: bool = True
    show_confidence: bool = False
    show_landmarks: bool = False
    show_hud: bool = True
    show_help: bool = True
    mirror: bool = False  # miroir horizontal (confortable à la webcam)
    box_thickness: int = 2
    font_scale: float = 0.5
    label_min_width: int = 72  # sous cette largeur, le libellé est masqué (anti-surcharge)


@dataclass(frozen=True)
class AppConfig:
    """Configuration complète d'une exécution."""

    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    display: DisplayConfig = DisplayConfig()

    def with_detector(self, **changes: object) -> "AppConfig":
        """Retourne une copie de la configuration avec un détecteur modifié."""
        from dataclasses import replace

        return replace(self, detector=replace(self.detector, **changes))

    def with_tracker(self, **changes: object) -> "AppConfig":
        """Retourne une copie de la configuration avec un suivi modifié."""
        from dataclasses import replace

        return replace(self, tracker=replace(self.tracker, **changes))

    def with_display(self, **changes: object) -> "AppConfig":
        """Retourne une copie de la configuration avec un affichage modifié."""
        from dataclasses import replace

        return replace(self, display=replace(self.display, **changes))

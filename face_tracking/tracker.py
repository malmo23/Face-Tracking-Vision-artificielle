"""Suivi multi-visages par recouvrement (IoU) et prédiction de mouvement.

Principe, en trois étapes à chaque image :

1. **Prédiction** : chaque piste mémorise une vitesse (déplacement du centre
   entre deux images). On projette son rectangle dans l'image suivante.
2. **Appariement** : on calcule un coût pour chaque couple (piste, détection)
   à partir du recouvrement IoU et de la distance des centres. Les couples les
   moins coûteux sont associés en premier (appariement glouton).
3. **Cycle de vie** : une piste non détectée vieillit (elle est conservée
   quelques images pour tolérer un masquage), puis est oubliée. Une nouvelle
   détection crée un identifiant, confirmé après `min_hits` images.

Le résultat ne dépend pas de l'ordre des détections et reste très simple à
expliquer à l'oral : « on relie chaque rectangle à celui de l'image précédente
qui lui ressemble le plus en position et en taille ».
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import TrackerConfig
from .detectors import Detection

Box = tuple[float, float, float, float]


def box_center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def iou(first: Box, second: Box) -> float:
    """Intersection sur union de deux rectangles (0 = disjoints, 1 = identiques)."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - intersection
    return float(intersection / union) if union > 0 else 0.0


def _lerp(start: float, end: float, weight: float) -> float:
    return start + (end - start) * weight


def to_int_box(box: Box) -> tuple[int, int, int, int]:
    """Convertit un rectangle flottant en rectangle entier (pour le dessin)."""
    x, y, w, h = box
    return int(round(x)), int(round(y)), max(int(round(w)), 1), max(int(round(h)), 1)


@dataclass
class Track:
    """Une piste : l'identifiant temporaire attribué à un visage."""

    track_id: int
    box: Box
    score: float = 1.0
    velocity: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    missed: int = 0
    age: int = 1
    first_frame: int = 0
    last_frame: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def center(self) -> tuple[float, float]:
        return box_center(self.box)

    @property
    def lifetime(self) -> int:
        """Nombre d'images depuis la création de la piste."""
        return self.age

    def predicted_box(self) -> Box:
        """Rectangle projeté dans l'image suivante grâce à la vitesse estimée."""
        dx, dy = self.velocity
        x, y, w, h = self.box
        return x + dx, y + dy, w, h

    def confidence(self) -> float:
        """Indice de fiabilité : part des images où la piste a été détectée."""
        total = self.hits + self.missed
        return self.hits / total if total else 0.0


class IouTracker:
    """Association gloutonne des détections aux pistes existantes."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.tracks: dict[int, Track] = {}
        self.created = 0  # nombre total d'identifiants créés
        self.finished_lifetimes: list[int] = []  # durées de vie des pistes terminées
        self.frame_index = 0

    # -- API publique --------------------------------------------------------
    def update(
        self,
        detections: list[Detection],
        frame_size: tuple[int, int],
    ) -> list[Track]:
        """Fait avancer le suivi d'une image et renvoie les pistes visibles.

        `frame_size` (largeur, hauteur) est obligatoire : sans lui, la distance
        maximale d'appariement ne peut pas être calculée et une détection
        éloignée risquerait d'être rattachée à tort à une piste existante.
        """
        self.frame_index += 1
        max_distance = self._max_distance(frame_size)
        pairs = self._build_pairs(detections, max_distance)
        assignments, used_detections = self._assign(pairs)

        # 1. Mise à jour des pistes appariées.
        for track_id, det_index in assignments.items():
            self._update_track(self.tracks[track_id], detections[det_index])

        # 2. Vieillissement des pistes non appariées.
        for track_id in list(self.tracks):
            track = self.tracks[track_id]
            if track_id in assignments:
                continue
            track.missed += 1
            track.age += 1
            # On prolonge le rectangle par la prédiction : une piste masquée
            # peut ainsi retrouver son identifiant quand le visage réapparaît.
            track.box = track.predicted_box()
            if track.missed > self.config.max_missed:
                self.finished_lifetimes.append(track.age)
                del self.tracks[track_id]

        # 3. Création des pistes pour les détections restantes.
        for index, detection in enumerate(detections):
            if index in used_detections:
                continue
            self.created += 1
            track = Track(
                track_id=self.created,
                box=detection.box,
                score=detection.score,
                first_frame=self.frame_index,
                last_frame=self.frame_index,
            )
            track.history.append(track.center)
            self.tracks[track.track_id] = track

        return self.visible_tracks()

    def visible_tracks(self) -> list[Track]:
        """Pistes détectées dans l'image courante et assez confirmées pour l'affichage."""
        visible = [
            track
            for track in self.tracks.values()
            if track.missed == 0 and track.hits >= self.config.min_hits
        ]
        return sorted(visible, key=lambda track: track.track_id)

    # -- détails -------------------------------------------------------------
    def _max_distance(self, frame_size: tuple[int, int]) -> float:
        width, height = frame_size
        diagonal = math.hypot(width, height)
        return self.config.max_distance_ratio * diagonal

    def _build_pairs(self, detections: list[Detection], max_distance: float) -> list[tuple[float, int, int]]:
        """Liste (coût, identifiant de piste, indice de détection) triée."""
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self.tracks.items():
            if track.missed > self.config.max_missed:
                continue
            predicted = track.predicted_box()
            px, py = box_center(predicted)
            for index, detection in enumerate(detections):
                # Filtre de taille : un visage ne double pas de taille en une image.
                ratio = (predicted[2] * predicted[3]) / max(detection.area, 1e-6)
                if not (1.0 / self.config.max_size_ratio <= ratio <= self.config.max_size_ratio):
                    continue
                distance = math.hypot(px - detection.center[0], py - detection.center[1])
                if distance > max_distance:
                    continue
                overlap = iou(predicted, detection.box)
                # Coût : le recouvrement compte le plus, la distance départage.
                cost = 0.65 * (1.0 - overlap) + 0.35 * min(distance / max(max_distance, 1e-6), 1.0)
                pairs.append((cost, track_id, index))
        pairs.sort(key=lambda item: item[0])
        return pairs

    def _assign(self, pairs: list[tuple[float, int, int]]) -> tuple[dict[int, int], set[int]]:
        """Appariement glouton : chaque piste et chaque détection servent une fois."""
        assignments: dict[int, int] = {}
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _cost, track_id, det_index in pairs:
            if track_id in used_tracks or det_index in used_detections:
                continue
            assignments[track_id] = det_index
            used_tracks.add(track_id)
            used_detections.add(det_index)
        return assignments, used_detections

    def _update_track(self, track: Track, detection: Detection) -> None:
        cfg = self.config
        old_center = track.center
        new_center = detection.center

        # Vitesse : moyenne mobile des déplacements observés.
        measured_dx = new_center[0] - old_center[0]
        measured_dy = new_center[1] - old_center[1]
        vx, vy = track.velocity
        weight = cfg.velocity_smoothing
        track.velocity = (
            _lerp(vx, measured_dx, weight),
            _lerp(vy, measured_dy, weight),
        )

        # Rectangle affiché : mélange entre l'ancien et le nouveau pour éviter
        # le tremblement dû aux variations de la détection.
        smoothed = tuple(
            _lerp(old, new, 1.0 - cfg.box_smoothing)
            for old, new in zip(track.box, detection.box)
        )
        track.box = smoothed  # type: ignore[assignment]
        track.score = detection.score
        track.hits += 1
        track.missed = 0
        track.age += 1
        track.last_frame = self.frame_index
        # La traînée suit le centre lissé, sinon elle dessine le bruit du détecteur.
        track.history.append(track.center)
        if len(track.history) > cfg.trail_length:
            del track.history[0]

    # -- statistiques --------------------------------------------------------
    def reset(self) -> None:
        self.tracks.clear()
        self.created = 0
        self.finished_lifetimes.clear()
        self.frame_index = 0

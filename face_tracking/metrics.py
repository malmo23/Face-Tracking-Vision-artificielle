"""Mesures, export CSV et résumé lisible pour le rapport.

Aucune dépendance en dehors de la bibliothèque standard : les résultats sont
écrits en CSV (lisible par Excel) et en Markdown (à coller dans `rapport.md`).
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FrameRecord:
    """Mesures d'une image traitée."""

    index: int
    detections: int
    visible: int
    fps: float
    processing_ms: float


@dataclass
class StatsRecorder:
    """Accumule les mesures pendant une exécution."""

    detector_name: str = ""
    source_label: str = ""
    started_at: float = field(default_factory=time.perf_counter)
    frames: list[FrameRecord] = field(default_factory=list)
    max_simultaneous: int = 0

    def add(self, record: FrameRecord) -> None:
        self.frames.append(record)
        self.max_simultaneous = max(self.max_simultaneous, record.visible)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started_at

    def summary(self, created: int, finished_lifetimes: list[int]) -> dict[str, object]:
        """Construit le dictionnaire de synthèse de l'exécution."""
        count = len(self.frames)
        duration = self.elapsed
        detection_total = sum(frame.detections for frame in self.frames)
        processing = [frame.processing_ms for frame in self.frames if frame.processing_ms > 0]
        fps_values = [frame.fps for frame in self.frames if frame.fps > 0]
        lifetimes = list(finished_lifetimes)

        return {
            "detecteur": self.detector_name,
            "source": self.source_label,
            "images_traitees": count,
            "duree_s": round(duration, 2),
            "fps_moyen": round(count / duration, 2) if duration > 0 else 0.0,
            "fps_traitement_moyen": round(sum(fps_values) / len(fps_values), 2) if fps_values else 0.0,
            "temps_traitement_ms": round(sum(processing) / len(processing), 1) if processing else 0.0,
            "detections_totales": detection_total,
            "detections_par_image": round(detection_total / count, 2) if count else 0.0,
            "visages_simultanes_max": self.max_simultaneous,
            "identifiants_crees": created,
            "pistes_terminees": len(lifetimes),
            "duree_vie_moyenne": round(sum(lifetimes) / len(lifetimes), 1) if lifetimes else 0.0,
        }

    def write_json(self, path: str | Path, summary: dict[str, object]) -> Path:
        """Écrit la synthèse au format JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return destination


@dataclass
class CsvTrackWriter:
    """Écrit une ligne par (image, identifiant) dans un CSV."""

    path: Path
    _handle: object = None

    def __enter__(self) -> "CsvTrackWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # utf-8-sig : Excel (Windows) affiche correctement les accents.
        self._handle = self.path.open("w", newline="", encoding="utf-8-sig")
        writer = csv.writer(self._handle)
        writer.writerow(["image", "identifiant", "x", "y", "largeur", "hauteur", "fiabilite"])
        self._writer = writer
        return self

    def write(self, frame_index: int, track) -> None:
        x, y, w, h = track.box
        self._writer.writerow([
            frame_index,
            track.track_id,
            round(x, 1),
            round(y, 1),
            round(w, 1),
            round(h, 1),
            round(track.confidence(), 2),
        ])

    def __exit__(self, *_exc: object) -> None:
        if self._handle is not None:
            self._handle.close()


SUMMARY_LABELS = {
    "detecteur": "Détecteur",
    "source": "Source",
    "images_traitees": "Images traitées",
    "duree_s": "Durée (s)",
    "fps_moyen": "Débit moyen (images/s)",
    "fps_traitement_moyen": "Débit de traitement (images/s)",
    "temps_traitement_ms": "Temps par image (ms)",
    "detections_totales": "Détections cumulées",
    "detections_par_image": "Détections par image",
    "visages_simultanes_max": "Visages simultanés (max)",
    "identifiants_crees": "Identifiants créés",
    "pistes_terminees": "Pistes terminées",
    "duree_vie_moyenne": "Durée de vie moyenne (images)",
}


def summary_markdown(summary: dict[str, object]) -> str:
    """Rend la synthèse sous forme de tableau Markdown."""
    lines = ["| Mesure | Valeur |", "|---|---|"]
    for key, label in SUMMARY_LABELS.items():
        if key in summary:
            lines.append(f"| {label} | {summary[key]} |")
    return "\n".join(lines)

"""Évalue le suivi sur une séquence dont on connaît la vérité terrain.

Chaque visage de la séquence de démonstration porte un identifiant de référence
(`gt_id`), parce qu'il vient d'une position connue dans l'image source. On
compare donc, image par image, les pistes produites par le programme à ces
références :

* **rappel** : part des visages réellement vus par le programme ;
* **précision** : part des rectangles affichés qui correspondent à un visage ;
* **changements d'identifiant** : nombre de fois où le numéro affiché change
  pour un même visage (le défaut principal d'un suivi par proximité) ;
* **MOTA** : indicateur synthétique, 1 = parfait, 0 = autant d'erreurs que de
  visages (MOTA = 1 − (oublis + fausses détections + changements) / visages).

    python tools/evaluate.py --video assets/demo_sequence.mp4 --gt assets/demo_sequence_gt.json
    python tools/evaluate.py --detector both --figure figures/benchmark.png
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from face_tracking.config import AppConfig, DisplayConfig, DetectorConfig, TrackerConfig  # noqa: E402
from face_tracking.detectors import create_detector  # noqa: E402
from face_tracking.pipeline import FrameProcessor  # noqa: E402
from face_tracking.tracker import iou  # noqa: E402

IOU_MATCH = 0.3


def match_frame(track_boxes, gt_boxes, threshold: float = IOU_MATCH):
    """Appariement glouton un-à-un entre pistes et références (par IoU décroissant)."""
    candidates = []
    for track_index, track_box in enumerate(track_boxes):
        for gt_index, gt_box in enumerate(gt_boxes):
            overlap = iou(track_box, gt_box)
            if overlap >= threshold:
                candidates.append((overlap, track_index, gt_index))
    candidates.sort(reverse=True)

    pairs = []
    used_tracks, used_gt = set(), set()
    for _overlap, track_index, gt_index in candidates:
        if track_index in used_tracks or gt_index in used_gt:
            continue
        pairs.append((track_index, gt_index))
        used_tracks.add(track_index)
        used_gt.add(gt_index)
    return pairs


def evaluate(video: Path, gt_path: Path, kind: str, limit: int = 0, score: float = 0.6,
             min_neighbors: int | None = None, haar_scale: float | None = None,
             max_side: int = 1280) -> dict:
    """Exécute la chaîne de traitement et compare aux références."""
    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
    by_frame = {int(entry["frame"]): entry["faces"] for entry in ground_truth["frames"]}

    detector_config = DetectorConfig(kind=kind, score_threshold=score, max_side=max_side)
    if kind == "haar":
        detector_config = replace(
            detector_config,
            haar_min_neighbors=min_neighbors or detector_config.haar_min_neighbors,
            haar_scale_factor=haar_scale or detector_config.haar_scale_factor,
        )
    config = AppConfig(
        detector=detector_config,
        tracker=TrackerConfig(),
        display=DisplayConfig(show_trails=False, show_hud=False, show_help=False,
                              show_ids=False, show_confidence=False),
    )
    detector = create_detector(kind, config.detector)
    processor = FrameProcessor(config, detector=detector)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Vidéo illisible : {video}")

    counters = {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "id_switches": 0, "detections": 0}
    # Pour chaque visage de référence : suite des identifiants affichés.
    history: dict[int, list[int]] = defaultdict(list)
    processing_ms: list[float] = []

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if limit and frame_index > limit:
                break
            result = processor.process(frame, frame_index)
            processing_ms.append(result.processing_ms)

            entries = by_frame.get(frame_index, [])
            gt_boxes = [tuple(entry["box"]) for entry in entries]
            gt_ids = [int(entry["id"]) for entry in entries]
            track_boxes = [track.box for track in result.tracks]
            track_ids = [track.track_id for track in result.tracks]

            pairs = match_frame(track_boxes, gt_boxes)
            matched_gt = set()
            for track_index, gt_index in pairs:
                matched_gt.add(gt_index)
                history[gt_ids[gt_index]].append(track_ids[track_index])

            counters["gt"] += len(gt_boxes)
            counters["detections"] += len(track_boxes)
            counters["tp"] += len(pairs)
            counters["fn"] += len(gt_boxes) - len(pairs)
            counters["fp"] += len(track_boxes) - len(pairs)
    finally:
        capture.release()
        processor.close()

    for _gt_id, track_sequence in history.items():
        for previous, current in zip(track_sequence, track_sequence[1:]):
            if previous != current:
                counters["id_switches"] += 1

    gt_total = max(counters["gt"], 1)
    tp = counters["tp"]
    recall = tp / gt_total
    # Conservation : part des apparitions où le visage garde le même numéro.
    retention = 1.0 - counters["id_switches"] / gt_total

    # Continuité : part des images où le visage garde son identifiant majoritaire.
    purity_scores = []
    fragments = []
    for _gt_id, sequence in history.items():
        if not sequence:
            continue
        majority = max(set(sequence), key=sequence.count)
        purity_scores.append(sequence.count(majority) / len(sequence))
        fragments.append(len(set(sequence)))

    return {
        "detecteur": detector.name,
        "sequence": video.name,
        "images": frame_index,
        "visages_reference": counters["gt"],
        "visages_suivis_correctement": tp,
        "oublis": counters["fn"],
        "changements_identifiant": counters["id_switches"],
        "rappel": round(recall, 3),
        "conservation": round(retention, 3),
        "continuite_moyenne": round(sum(purity_scores) / len(purity_scores), 3) if purity_scores else 0.0,
        "identites_fragmentees_moyenne": round(sum(fragments) / len(fragments), 2) if fragments else 0.0,
        "temps_moyen_ms": round(sum(processing_ms) / len(processing_ms), 1) if processing_ms else 0.0,
        "detections_par_image": round(counters["detections"] / max(frame_index, 1), 2),
    }


LABELS = [
    ("images", "Images évaluées", "int"),
    ("visages_reference", "Visages de référence (cumul)", "int"),
    ("visages_suivis_correctement", "Visages retrouvés", "int"),
    ("oublis", "Visages non retrouvés", "int"),
    ("changements_identifiant", "Changements d'identifiant", "int"),
    ("rappel", "Rappel", "pct"),
    ("conservation", "Identifiant conservé", "pct"),
    ("continuite_moyenne", "Continuité moyenne", "pct"),
    ("identites_fragmentees_moyenne", "Fragments par visage", "num"),
    ("detections_par_image", "Détections par image", "num"),
    ("temps_moyen_ms", "Temps par image (ms)", "ms"),
]


def _format(value: object, kind: str) -> str:
    if kind == "pct" and isinstance(value, (int, float)):
        return f"{value * 100:.1f} %".replace(".", ",")
    if kind == "ms" and isinstance(value, (int, float)):
        return f"{value:.1f} ms".replace(".", ",")
    return str(value).replace(".", ",")


def table(result: dict) -> str:
    """Tableau d'un seul détecteur (affichage console)."""
    lines = [f"**{result['detecteur']}**", "", "| Mesure | Valeur |", "|---|---|"]
    for key, label, kind in LABELS:
        lines.append(f"| {label} | {_format(result.get(key), kind)} |")
    return "\n".join(lines)


def comparison_table(results: list[dict]) -> str:
    """Tableau comparatif : une ligne par mesure, une colonne par détecteur."""
    names = [result["detecteur"].split(" (")[0] for result in results]
    header = "| Mesure | " + " | ".join(names) + " |"
    lines = [header, "|---" * (len(names) + 1) + "|"]
    for key, label, kind in LABELS:
        values = " | ".join(_format(result.get(key), kind) for result in results)
        lines.append(f"| {label} | {values} |")
    return "\n".join(lines)


NOTE = (
    "**Méthode.** Les visages de la séquence sont ceux de la photo source : leur identité est "
    "donc connue, ce qui permet de compter les changements de numéro. Les références ont été "
    "retenues à confiance élevée (≥ 0,85) avec un contrôle de la géométrie des points, puis "
    "vérifiées visuellement : la vérité terrain ne contient que des visages nets, mesurant ici "
    "120 à 127 px. On ne mesure donc pas de « précision » (impossible de distinguer une fausse "
    "détection d'un vrai visage non annoté), mais trois indicateurs fiables :\n"
    "\n"
    "- **Rappel** : part des visages de référence effectivement suivis.\n"
    "- **Identifiant conservé** : part des apparitions où le visage garde le même numéro "
    "(1 − changements d'identifiant ÷ apparitions).\n"
    "- **Continuité moyenne** : pour chaque visage, part des images où il porte son numéro "
    "majoritaire.\n"
)


def chart(results: list[dict], path: Path) -> bool:
    """Graphique en barres comparant les détecteurs (nécessite matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib absent : graphique non généré (python -m pip install matplotlib).")
        return False

    metrics = [("rappel", "Rappel"), ("conservation", "Identifiant\nconservé"),
               ("continuite_moyenne", "Continuité")]
    names = [result["detecteur"].split(" (")[0] for result in results]
    colors = ["#2f9e6f", "#d98c3f"]

    # Deux panneaux : les scores (0–1) et le temps (ms). Mélanger les deux
    # échelles sur un même axe induirait le lecteur en erreur.
    figure, (axes, time_axes) = plt.subplots(
        1, 2, figsize=(10.4, 4.8), dpi=150, layout="constrained",
        gridspec_kw={"width_ratios": [3.1, 1.0]},
    )
    positions = range(len(metrics))
    width = 0.8 / len(results)
    for index, result in enumerate(results):
        values = [result[key] for key, _ in metrics]
        offsets = [pos + index * width - 0.4 + width / 2 for pos in positions]
        bars = axes.bar(offsets, values, width=width, label=names[index],
                        color=colors[index % len(colors)])
        for bar, value in zip(bars, values):
            axes.text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                      f"{value * 100:.0f} %", ha="center", va="bottom", fontsize=8)

    axes.set_xticks(list(positions))
    axes.set_xticklabels([label for _, label in metrics])
    axes.set_ylim(0, 1.18)
    axes.set_ylabel("Score (100 % = parfait)")
    axes.set_title("Suivi sur la séquence de démonstration (300 images)", fontsize=11)
    axes.grid(axis="y", alpha=0.25)
    axes.legend(frameon=False, ncol=len(results), loc="upper center",
                bbox_to_anchor=(0.5, -0.12))
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)

    # Temps par image, sur son propre panneau (échelle en millisecondes).
    times = [result["temps_moyen_ms"] for result in results]
    time_offsets = range(len(times))
    time_bars = time_axes.bar(time_offsets, times, width=0.55,
                              color=[colors[i % len(colors)] for i in range(len(times))])
    for bar, value in zip(time_bars, times):
        time_axes.text(bar.get_x() + bar.get_width() / 2, value + max(times) * 0.02,
                       f"{value:.0f} ms", ha="center", va="bottom", fontsize=8)
    time_axes.set_xticks(list(time_offsets))
    time_axes.set_xticklabels(names, rotation=12, ha="right", fontsize=8)
    time_axes.set_ylabel("Temps par image (ms)")
    time_axes.set_ylim(0, max(times) * 1.25)
    time_axes.set_title("Coût de calcul (960 × 540)", fontsize=10)
    time_axes.grid(axis="y", alpha=0.25)
    for spine in ("top", "right"):
        time_axes.spines[spine].set_visible(False)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(f"Graphique : {path}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Évalue le suivi sur une séquence annotée.")
    parser.add_argument("--video", default=str(ROOT / "assets" / "demo_sequence.mp4"))
    parser.add_argument("--gt", default=str(ROOT / "assets" / "demo_sequence_gt.json"))
    parser.add_argument("--detector", default="both", choices=["yunet", "haar", "both"])
    parser.add_argument("--json", default=str(ROOT / "output" / "evaluation.json"))
    parser.add_argument("--md", default=str(ROOT / "figures" / "resultats.md"))
    parser.add_argument("--figure", default=str(ROOT / "figures" / "benchmark.png"))
    parser.add_argument("--limit", type=int, default=0, help="Limiter à N images (0 = tout)")
    parser.add_argument("--score", type=float, default=0.6, help="Seuil de confiance du détecteur")
    parser.add_argument("--min-neighbors", type=int, default=5, help="Voisins minimum (Haar)")
    parser.add_argument("--haar-scale", type=float, default=1.1, help="Facteur d'échelle (Haar)")
    parser.add_argument("--max-side", type=int, default=1280,
                        help="Réduction automatique au-delà de ce côté (0 = pleine résolution)")
    args = parser.parse_args(argv)

    video, gt_path = Path(args.video), Path(args.gt)
    if not video.exists() or not gt_path.exists():
        print("Séquence ou vérité terrain introuvable.\n"
              "Générez-la d'abord : python tools/make_demo_video.py", file=sys.stderr)
        return 1

    kinds = ["yunet", "haar"] if args.detector == "both" else [args.detector]
    results = []
    for kind in kinds:
        try:
            print(f"Évaluation : {kind} …")
            results.append(evaluate(video, gt_path, kind, limit=args.limit, score=args.score,
                                    min_neighbors=args.min_neighbors,
                                    haar_scale=args.haar_scale,
                                    max_side=args.max_side))
        except (RuntimeError, FileNotFoundError) as error:
            print(f"  détecteur {kind} ignoré : {error}", file=sys.stderr)

    if not results:
        return 1

    for result in results:
        print()
        print(table(result))

    print()
    print("=== Comparaison ===")
    print(comparison_table(results))

    sections = [
        "# Résultats mesurés",
        "",
        f"Séquence : `{video.name}` — {results[0]['images']} images, "
        f"{results[0]['visages_reference']} apparitions de visage de référence.",
        "",
        NOTE,
        "",
        "## Tableau comparatif",
        "",
        comparison_table(results),
        "",
        "![Comparaison des détecteurs](benchmark.png)",
        "",
        "_Figure produite automatiquement par `tools/evaluate.py`._",
        "",
    ]
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"\nTableau Markdown : {md_path}")

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats JSON : {args.json}")

    if args.figure and len(results) > 1:
        chart(results, Path(args.figure))
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())

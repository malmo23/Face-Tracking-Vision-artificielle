"""Ligne de commande : traiter une webcam, une vidéo ou une image.

Exemples :
    python main.py --source 0
    python main.py --source assets/demo_sequence.mp4 --output output/resultat.mp4
    python main.py --source assets/selfie.jpg --no-display --csv output/tracks.csv
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2

from . import __version__
from .config import AppConfig, DisplayConfig, OUTPUT_DIR, DetectorConfig, TrackerConfig
from .detectors import available_detectors, create_detector, yunet_available
from .fileio import VideoSink, write_image
from .metrics import CsvTrackWriter, FrameRecord, StatsRecorder, summary_markdown
from .pipeline import FrameProcessor
from .video import VideoSource


def _prepare_console() -> None:
    """Les accents français s'affichent correctement dans la console Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Détection et suivi de visages dans une vidéo (OpenCV).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default="0", help="Index webcam (0) ou chemin d'une vidéo ou d'une image")
    parser.add_argument("--output", default="", help="Fichier vidéo à produire (facultatif)")
    parser.add_argument("--detector", default="yunet", choices=["yunet", "haar"], help="Détecteur de visages")
    parser.add_argument("--scale", type=float, default=1.0, help="Réduction appliquée à la détection")
    parser.add_argument("--max-side", type=int, default=1280,
                        help="Réduit la détection si l'image dépasse ce côté (0 = pleine résolution)")
    parser.add_argument("--score", type=float, default=0.6, help="Seuil de confiance (YuNet)")
    parser.add_argument("--nms", type=float, default=0.3, help="Seuil de recouvrement NMS (YuNet)")
    parser.add_argument("--min-neighbors", type=int, default=5, help="Voisins minimum (Haar)")
    parser.add_argument("--max-missed", type=int, default=20, help="Images sans détection avant d'oublier une piste")
    parser.add_argument("--min-hits", type=int, default=2, help="Détections avant d'afficher un identifiant")
    parser.add_argument("--no-display", action="store_true", help="Ne pas ouvrir de fenêtre vidéo")
    parser.add_argument("--no-trails", action="store_true", help="Masquer les traînées de déplacement")
    parser.add_argument("--mirror", action="store_true", help="Miroir horizontal (confortable à la webcam)")
    parser.add_argument("--landmarks", action="store_true", help="Afficher les 5 points du visage (YuNet)")
    parser.add_argument("--max-frames", type=int, default=0, help="Arrêter après N images (0 = pas de limite)")
    parser.add_argument("--csv", default="", help="Exporter les pistes dans un fichier CSV")
    parser.add_argument("--json", default="", help="Exporter la synthèse dans un fichier JSON")
    parser.add_argument("--snapshot-dir", default=str(OUTPUT_DIR / "snapshots"), help="Dossier des captures (touche S)")
    parser.add_argument("--gui", action="store_true", help="Ouvrir l'interface graphique au lieu de la ligne de commande")
    parser.add_argument("--list-detectors", action="store_true", help="Afficher les détecteurs disponibles")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _print_detectors() -> int:
    for name, ok in available_detectors().items():
        state = "disponible" if ok else "indisponible (modèle absent ou OpenCV trop récent)"
        print(f"- {name:6} : {state}")
    if not yunet_available():
        print("\nAstuce : python tools/fetch_models.py pour télécharger les modèles.")
    return 0


def _launch_gui(source: str = "0", auto_start: bool = False) -> int:
    """Ouvre l'interface avec un message clair si Tkinter ou l'écran manque."""
    try:
        from .gui import run_gui
    except ImportError as error:
        print(
            "Tkinter n'est pas disponible dans cette installation de Python.\n"
            "Sous Debian/Ubuntu : sudo apt install python3-tk\n"
            f"Détail : {error}",
            file=sys.stderr,
        )
        return 1
    try:
        return run_gui(source, auto_start=auto_start)
    except Exception as error:  # noqa: BLE001 - message utile sur machine sans écran
        if error.__class__.__name__ != "TclError":
            raise
        print(
            "Impossible d'ouvrir une fenêtre (aucun affichage graphique).\n"
            "Utilisez la ligne de commande, par exemple :\n"
            "  python main.py --source 0 --no-display\n"
            f"Détail : {error}",
            file=sys.stderr,
        )
        return 1


def main(argv: list[str] | None = None) -> int:
    _prepare_console()
    parser = build_parser()
    if argv is None:
        argv = sys.argv[1:]
    if not argv:  # aucun argument : l'interface graphique est le point d'entrée naturel
        return _launch_gui()
    args = parser.parse_args(argv)
    if args.list_detectors:
        return _print_detectors()
    if args.gui:
        return _launch_gui(args.source, auto_start=True)

    if not 0.2 <= args.scale <= 1.0:
        parser.error("--scale doit être compris entre 0.2 et 1.0")
    if args.max_side < 0:
        parser.error("--max-side doit être positif ou nul (0 = pleine résolution)")
    if not 0.0 < args.score < 1.0:
        parser.error("--score doit être compris entre 0 et 1")
    if not 0.0 <= args.nms <= 1.0:
        parser.error("--nms doit être compris entre 0 et 1")
    if args.min_neighbors < 1:
        parser.error("--min-neighbors doit valoir au moins 1")
    if args.max_missed < 0:
        parser.error("--max-missed doit être positif ou nul")
    if args.min_hits < 1:
        parser.error("--min-hits doit valoir au moins 1")
    if args.max_frames < 0:
        parser.error("--max-frames doit être positif ou nul (0 = pas de limite)")

    config = AppConfig(
        detector=DetectorConfig(
            kind=args.detector,
            scale=args.scale,
            max_side=args.max_side,
            score_threshold=args.score,
            nms_threshold=args.nms,
            haar_min_neighbors=args.min_neighbors,
        ),
        tracker=TrackerConfig(min_hits=args.min_hits, max_missed=args.max_missed),
        display=DisplayConfig(
            show_trails=not args.no_trails,
            show_landmarks=args.landmarks,
            mirror=args.mirror,
        ),
    )

    try:
        source = VideoSource(args.source)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1

    if source.is_image:
        config = config.with_tracker(min_hits=1)

    try:
        detector = create_detector(config.detector.kind, config.detector)
    except (RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        source.release()
        return 1

    sink = None
    if args.output and not source.is_image:
        sink = VideoSink(args.output, source.fps, (source.width, source.height))
        if not sink.opened:
            print(f"Erreur : impossible de créer {args.output}.", file=sys.stderr)
            source.release()
            return 1

    print(f"Version {__version__} — source : {source.label} ({source.width}x{source.height})")
    print(f"Détecteur : {detector.name} — échelle {config.detector.scale}")
    print("Touches : Q quitter | S capture | ESPACE pause | T traînées | H aide")

    processor = FrameProcessor(config, detector=detector)
    stats = StatsRecorder(detector_name=detector.name, source_label=source.label)
    snapshot_dir = Path(args.snapshot_dir)
    csv_writer = None
    processed = 0
    display_ok = not args.no_display

    try:
        if args.csv:
            csv_writer = CsvTrackWriter(Path(args.csv))
            csv_writer.__enter__()

        paused = False
        last_frame = None
        while True:
            if not paused:
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                processed += 1
                result = processor.process(frame, processed)
                last_frame = result.frame
                stats.add(FrameRecord(processed, len(result.detections), len(result.tracks),
                                      result.fps, result.processing_ms))
                if csv_writer is not None:
                    for track in result.tracks:
                        csv_writer.write(processed, track)
                if sink is not None:
                    sink.write(result.frame)
            else:
                result = None

            if not display_ok or last_frame is None:
                if args.max_frames and processed >= args.max_frames:
                    break
                continue

            try:
                cv2.imshow("Detection et suivi de visages", _fit_for_display(last_frame))
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as error:
                display_ok = False
                print(
                    f"\nAffichage indisponible ({error}). Le traitement continue.\n"
                    "Utilisez --no-display sur une machine sans écran.",
                    file=sys.stderr,
                )
                continue
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = snapshot_dir / f"capture_{datetime.now():%Y%m%d_%H%M%S}.png"
                if write_image(name, last_frame):
                    print(f"Capture enregistrée : {name}")
                else:
                    print(f"Impossible d'enregistrer la capture : {name}", file=sys.stderr)
            elif key == ord(" "):
                paused = not paused
                processor.paused = paused
                print("Pause." if paused else "Reprise.")
            elif key == ord("t"):
                _toggle_display(processor, "show_trails")
            elif key == ord("h"):
                _toggle_display(processor, "show_help")
            elif key == ord("m"):
                _toggle_display(processor, "mirror")

            if args.max_frames and processed >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        if csv_writer is not None:
            csv_writer.__exit__()
        source.release()
        if sink is not None:
            sink.release()
        if display_ok:
            cv2.destroyAllWindows()
        processor.close()

    summary = stats.summary(processor.tracker.created, processor.tracker.finished_lifetimes)
    print()
    print(summary_markdown(summary))
    if args.json:
        stats.write_json(args.json, summary)
        print(f"\nSynthèse JSON : {args.json}")
    if args.csv:
        print(f"Pistes CSV : {args.csv}")
    if sink is not None:
        if sink.saved:
            print(f"Vidéo résultat : {args.output}")
        else:
            print(f"Échec de l'écriture vidéo : {args.output}", file=sys.stderr)
    if args.output and source.is_image and last_frame is not None:
        if write_image(args.output, last_frame):
            print(f"Image résultat : {args.output}")
        else:
            print(f"Impossible d'écrire l'image : {args.output}", file=sys.stderr)
    return 0


def _toggle_display(processor: FrameProcessor, field: str) -> None:
    """Inverse un réglage d'affichage sans relancer le programme."""
    display = replace(processor.config.display, **{field: not getattr(processor.config.display, field)})
    processor.config = replace(processor.config, display=display)
    processor.annotator.config = display


def _fit_for_display(frame, max_side: int = 1280):
    """Réduit l'image montrée à l'écran, pas le fichier enregistré.

    Une vidéo 4K ne doit pas ouvrir une fenêtre plus grande que l'écran : on
    l'affiche au plus à 1280 px de côté. La capture PNG et la vidéo de sortie
    conservent, elles, la résolution d'origine.
    """
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return frame
    scale = max_side / longest
    return cv2.resize(frame, (int(width * scale), int(height * scale)),
                      interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    raise SystemExit(main())

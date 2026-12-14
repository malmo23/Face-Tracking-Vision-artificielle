"""Fabrique une séquence de démonstration à partir d'une image fixe.

Une photo est « filmée » par une caméra virtuelle : la fenêtre de cadrage se
déplace lentement dans l'image, ce qui fait entrer et sortir des visages. On
connaît donc exactement la position de chaque visage à chaque image : le script
écrit aussi la vérité terrain, utilisée par `tools/evaluate.py` pour mesurer
la stabilité des identifiants.

    python tools/make_demo_video.py --image assets/selfie.jpg

Options utiles :
    --out assets/demo_sequence.mp4 --gt assets/demo_sequence_gt.json
    --seconds 12 --fps 25 --size 960x540 --zoom 1.15 --shake 1.5
    --webcam 0 --seconds 8          # enregistrer un clip avec sa propre webcam
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from face_tracking.config import DetectorConfig  # noqa: E402
from face_tracking.detectors import create_detector  # noqa: E402
from face_tracking.fileio import VideoSink, read_image  # noqa: E402


def parse_size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Format attendu : LARGEURxHAUTEUR, par exemple 960x540") from error
    return width, height


def detect_source_faces(image: np.ndarray, score: float = 0.85) -> list[tuple[float, float, float, float]]:
    """Détecte une fois les visages de la photo : ce sont les identités de référence.

    Le seuil est élevé (0,85) car la vérité terrain doit être *fiable* : à seuil
    bas, YuNet confond un casque ou une texture de camouflage avec un visage, et
    ces fausses références faussent ensuite toutes les mesures. On exige aussi
    une géométrie de visage plausible (les deux yeux nettement séparés) : c'est
    le contrôle qui a permis de vérifier visuellement les références retenues.

    La détection se fait à pleine résolution (`max_side=0`) : la photo source
    mesure plusieurs milliers de pixels, et la réduire changerait légèrement les
    rectangles de référence. La vérité terrain livrée ne serait alors plus
    reproductible à l'identique.
    """
    detector = create_detector("yunet", DetectorConfig(kind="yunet", score_threshold=score, max_side=0))
    detections = detector.detect(image)
    boxes = []
    for detection in detections:
        x, y, w, h = detection.box
        if w < 16 or h < 16:
            continue
        points = detection.landmarks
        if len(points) >= 2:
            eye_distance = math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1])
            if eye_distance < 0.30 * w:
                continue  # points incohérents : ce n'est probablement pas un visage
        boxes.append(detection.box)
    boxes.sort(key=lambda box: (box[1], box[0]))
    return boxes


def crop_size_for(image_size: tuple[int, int], output_size: tuple[int, int],
                  zoom: float) -> tuple[int, int]:
    """Fenêtre de cadrage dans l'image source, au bon rapport d'aspect."""
    width, height = image_size
    out_w, out_h = output_size
    crop_h = min(float(height), out_h / max(zoom, 0.1))
    crop_w = crop_h * (out_w / out_h)
    if crop_w > width:
        crop_w = float(width)
        crop_h = crop_w * (out_h / out_w)
    return max(int(crop_w), 16), max(int(crop_h), 16)


def focus_center(faces: list[tuple[float, float, float, float]],
                 image_size: tuple[int, int], crop: tuple[int, int]) -> tuple[float, float]:
    """Centre du cadrage : au milieu des plus grands visages de la photo."""
    width, height = image_size
    crop_w, crop_h = crop
    if not faces:
        return width / 2, height / 2
    biggest = sorted(faces, key=lambda box: box[2] * box[3], reverse=True)[:10]
    center_x = sum(box[0] + box[2] / 2 for box in biggest) / len(biggest)
    center_y = sum(box[1] + box[3] / 2 for box in biggest) / len(biggest)
    center_x = min(max(center_x, crop_w / 2), width - crop_w / 2)
    center_y = min(max(center_y, crop_h / 2), height - crop_h / 2)
    return center_x, center_y


def camera_path(frames: int, image_size: tuple[int, int], crop: tuple[int, int],
                center: tuple[float, float]) -> list[tuple[float, float]]:
    """Trajectoire douce (Lissajous) du centre de la fenêtre de cadrage."""
    width, height = image_size
    crop_w, crop_h = crop
    center_x, center_y = center
    # Amplitude volontairement modérée : les visages restent cadrés, mais
    # quelques-uns entrent et sortent du champ (création / oubli d'identifiant).
    amplitude_x = min(crop_w * 0.16, max((width - crop_w) / 2, 0.0))
    amplitude_y = min(crop_h * 0.10, max((height - crop_h) / 2, 0.0))
    path = []
    for index in range(frames):
        progress = index / max(frames - 1, 1)
        x = center_x + amplitude_x * math.sin(2 * math.pi * progress * 0.75)
        y = center_y + amplitude_y * math.sin(2 * math.pi * progress * 1.6 + 0.7)
        path.append((x, y))
    return path


def visible_fraction(box: tuple[float, float, float, float], width: int, height: int) -> float:
    """Part du rectangle encore visible dans l'image de sortie."""
    x, y, w, h = box
    left, top = max(x, 0.0), max(y, 0.0)
    right, bottom = min(x + w, float(width)), min(y + h, float(height))
    if right <= left or bottom <= top:
        return 0.0
    return ((right - left) * (bottom - top)) / max(w * h, 1e-6)


def render_video(image: np.ndarray, source_name: str, output: Path, gt_path: Path | None,
                 faces: list[tuple[float, float, float, float]], *, seconds: float, fps: int,
                 size: tuple[int, int], zoom: float, shake: float,
                 gt_min_size: int = 32,
                 center_override: tuple[float, float] | None = None) -> dict:
    """Écrit la vidéo et, si demandé, la vérité terrain associée."""
    out_w, out_h = size
    height, width = image.shape[:2]
    crop_w, crop_h = crop_size_for((width, height), size, zoom)
    frames = max(int(seconds * fps), 1)
    center = center_override or focus_center(faces, (width, height), (crop_w, crop_h))
    path = camera_path(frames, (width, height), (crop_w, crop_h), center)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoSink(output, fps, (out_w, out_h))
    if not writer.opened:
        raise RuntimeError(f"Impossible de créer {output}")

    ground_truth: dict = {
        "source": source_name,
        "video": output.name,
        "fps": fps,
        "size": [out_w, out_h],
        "faces": len(faces),
        "crop": [crop_w, crop_h],
        "frames": [],
    }
    rng = np.random.default_rng(7)
    scale_x = out_w / crop_w
    scale_y = out_h / crop_h

    for index, (center_x, center_y) in enumerate(path):
        # Léger tremblement, comme une caméra tenue à la main.
        offset_x = rng.normal(0, shake)
        offset_y = rng.normal(0, shake)
        x0 = int(round(min(max(center_x - crop_w / 2 + offset_x, 0), width - crop_w)))
        y0 = int(round(min(max(center_y - crop_h / 2 + offset_y, 0), height - crop_h)))
        crop = image[y0:y0 + crop_h, x0:x0 + crop_w]
        frame = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)

        # Petite variation de luminosité pour éviter une séquence trop artificielle.
        gain = 1.0 + 0.04 * math.sin(index / 18.0)
        frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        writer.write(frame)

        if gt_path is not None:
            entries = []
            for face_id, (fx, fy, fw, fh) in enumerate(faces):
                box = ((fx - x0) * scale_x, (fy - y0) * scale_y, fw * scale_x, fh * scale_y)
                # La référence ne garde que les visages nettement visibles *dans la vidéo* :
                # un visage de 20 px ne peut pas être exigé d'un détecteur.
                if visible_fraction(box, out_w, out_h) < 0.65:
                    continue
                if box[2] < gt_min_size or box[3] < gt_min_size:
                    continue
                entries.append({"id": face_id, "box": [round(value, 1) for value in box]})
            ground_truth["frames"].append({"frame": index + 1, "faces": entries})

    writer.release()
    if not writer.saved:
        raise RuntimeError(f"Échec de l'écriture vidéo : {output}")
    if gt_path is not None:
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt_path.write_text(json.dumps(ground_truth, indent=1), encoding="utf-8")
    return ground_truth


def record_webcam(index: int, output: Path, seconds: float, fps: int) -> None:
    """Enregistre un clip avec la webcam : chacun peut filmer sa propre séquence."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        raise RuntimeError(f"Webcam {index} inaccessible.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoSink(output, fps, (width, height))
    if not writer.opened:
        capture.release()
        raise RuntimeError(f"Impossible de créer {output}")
    print(f"Enregistrement {seconds:.0f} s depuis la webcam {index} ({width}x{height}).")
    print("Appuyez sur Q pour arrêter plus tôt.")
    start = time.perf_counter()
    count = 0
    try:
        while time.perf_counter() - start < seconds:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
            count += 1
            cv2.imshow("Enregistrement - Q pour arreter", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        writer.release()
        cv2.destroyAllWindows()
    if not writer.saved:
        raise RuntimeError(f"Échec de l'écriture vidéo : {output}")
    print(f"Clip écrit : {output} ({count} images)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crée une séquence de démonstration à partir d'une image.")
    parser.add_argument("--image", default=str(ROOT / "assets" / "source_group.jpg"),
                        help="Image source contenant des visages")
    parser.add_argument("--out", default=str(ROOT / "assets" / "demo_sequence.mp4"), help="Vidéo à produire")
    parser.add_argument("--gt", default=str(ROOT / "assets" / "demo_sequence_gt.json"),
                        help="Vérité terrain (JSON) ; passer une chaîne vide pour ne pas l'écrire")
    parser.add_argument("--seconds", type=float, default=12.0, help="Durée de la séquence")
    parser.add_argument("--fps", type=int, default=25, help="Images par seconde")
    parser.add_argument("--size", type=parse_size, default=(960, 540), help="Taille de sortie LARGEURxHAUTEUR")
    parser.add_argument("--zoom", type=float, default=0.8,
                        help="Grossissement : 1.0 = cadrage serré, 0.4 = plan large sur un groupe")
    parser.add_argument("--center", default="", help="Centre du cadrage dans l'image, ex. 620,430 (facultatif)")
    parser.add_argument("--shake", type=float, default=1.2, help="Amplitude du tremblement en pixels")
    parser.add_argument("--gt-min-size", type=int, default=32,
                        help="Taille minimale (pixels de sortie) d'un visage de référence")
    parser.add_argument("--webcam", type=int, default=None,
                        help="Enregistrer un clip depuis cette webcam au lieu de l'image")
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if args.webcam is not None:
        record_webcam(args.webcam, out_path, args.seconds, args.fps)
        return 0

    image_file = Path(args.image)
    image = read_image(image_file)
    if image is None:
        print(f"Image illisible : {image_file}", file=sys.stderr)
        return 1

    faces = detect_source_faces(image)
    if not faces:
        print("Aucun visage détecté dans l'image : choisissez une photo plus nette.", file=sys.stderr)
        return 1
    print(f"{len(faces)} visages de référence dans {image_file.name} "
          f"({image.shape[1]}x{image.shape[0]})")

    gt_path = Path(args.gt) if args.gt else None
    center = None
    if args.center:
        try:
            center_x, center_y = (float(part) for part in args.center.split(","))
            center = (center_x, center_y)
        except ValueError:
            print("Option --center invalide : attendu X,Y", file=sys.stderr)
            return 1

    ground_truth = render_video(image, image_file.name, out_path, gt_path, faces,
                                seconds=args.seconds, fps=args.fps, size=args.size,
                                zoom=args.zoom, shake=args.shake, gt_min_size=args.gt_min_size,
                                center_override=center)
    print(f"Vidéo : {out_path} — {len(ground_truth['frames'])} images, "
          f"{args.size[0]}x{args.size[1]}, {args.fps} im/s")
    if gt_path is not None:
        total = sum(len(frame["faces"]) for frame in ground_truth["frames"])
        print(f"Vérité terrain : {gt_path} — {total} apparitions de visage au total")
    print(f"\nÉtape suivante : python main.py --source {out_path}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())

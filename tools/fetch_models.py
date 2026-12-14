"""Télécharge les modèles nécessaires dans le dossier `models/`.

Deux modèles sont utilisés :

* `face_detection_yunet_2023mar.onnx` — détecteur YuNet (230 Ko, licence MIT,
  dépôt opencv/opencv_zoo) ;
* `haarcascade_frontalface_default.xml` et `haarcascade_profileface.xml` —
  classificateurs Haar fournis avec OpenCV (licence Apache 2.0, dépôt
  opencv/opencv).

Ces fichiers ne sont pas livrés avec `opencv-python` 5.x, et le modèle YuNet est
absent du paquet OpenCV : ce script rend le projet reproductible sur n'importe
quelle machine.

    python tools/fetch_models.py
    python tools/fetch_models.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# (nom du fichier, adresse, taille attendue, empreinte SHA-256)
FILES: tuple[tuple[str, str, int, str], ...] = (
    (
        "face_detection_yunet_2023mar.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    (
        "haarcascade_frontalface_default.xml",
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
        "haarcascade_frontalface_default.xml",
        930127,
        "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0",
    ),
    (
        "haarcascade_profileface.xml",
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
        "haarcascade_profileface.xml",
        828514,
        "b39a4a3be45539db146a7fc1d3e761a292c196eb88421185e6a615b3055e612d",
    ),
)

USER_AGENT = "face-tracking-course-project/2.0 (educational)"


def _valid(path: Path, expected_size: int, expected_hash: str) -> bool:
    """Un fichier est valide s'il existe, a la bonne taille et la bonne empreinte."""
    if not path.exists() or path.stat().st_size != expected_size:
        return False
    head = path.open("rb").read(64)
    if head.startswith(b"version https://git-lfs"):
        return False
    if path.suffix == ".xml" and b"<cascade" not in path.open("rb").read(4096):
        return False
    return _sha256(path) == expected_hash[:16]


def _download(url: str, destination: Path) -> None:
    """Télécharge dans un fichier temporaire, puis renomme (pas de fichier à moitié écrit)."""
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            received = 0
            while chunk := response.read(65536):
                handle.write(chunk)
                received += len(chunk)
                if total:
                    print(f"\r  {destination.name} : {received * 100 // total:3d}%", end="")
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"\r  {destination.name} : terminé ({destination.stat().st_size} octets)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Télécharge les modèles de détection.")
    parser.add_argument("--force", action="store_true", help="Retélécharger même si le fichier existe")
    parser.add_argument("--check", action="store_true", help="Vérifier seulement, sans télécharger")
    args = parser.parse_args(argv)

    MODELS.mkdir(parents=True, exist_ok=True)
    missing = 0
    for name, url, size, digest in FILES:
        destination = MODELS / name
        if not args.force and _valid(destination, size, digest):
            print(f"[ok]     {name} ({destination.stat().st_size} octets, sha256 {digest[:16]}…)")
            continue
        if args.check:
            print(f"[manque] {name} (absent, incomplet ou corrompu)")
            missing += 1
            continue
        print(f"[télécharge] {name}")
        try:
            _download(url, destination)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            print(f"  échec : {error}\n  Vérifiez votre connexion, ou copiez le fichier à la main dans models/.")
            missing += 1
            continue
        if not _valid(destination, size, digest):
            print(f"  attention : {name} ne correspond pas au fichier attendu "
                  f"(taille ou empreinte SHA-256).")
            missing += 1

    if missing:
        print(f"\n{missing} fichier(s) manquant(s).")
        return 1
    print("\nTous les modèles sont prêts : vous pouvez lancer  python main.py")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())

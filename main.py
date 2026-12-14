"""Point d'entrée du projet.

Sans argument, l'interface graphique s'ouvre :

    python main.py

Avec des arguments, le traitement se fait en ligne de commande :

    python main.py --source 0
    python main.py --source assets/demo_sequence.mp4 --output output/resultat.mp4
"""
from __future__ import annotations

import sys


def _friendly_error(error: Exception) -> str:
    """Message d'aide quand une dépendance manque au premier lancement."""
    text = str(error)
    if getattr(sys, "frozen", False):
        return (
            "L'exécutable est incomplet ou endommagé.\n"
            "Reconstruisez-le avec :  powershell -File tools/build_exe.ps1\n"
            f"\nDétail technique : {error}"
        )
    if isinstance(error, ModuleNotFoundError) or "cv2" in text:
        return (
            "OpenCV n'est pas installé (ou pas accessible).\n"
            "Exécutez :\n"
            "  python -m venv .venv\n"
            "  .\\.venv\\Scripts\\Activate.ps1\n"
            "  python -m pip install -r requirements.txt\n"
            "  python tools/fetch_models.py\n"
            f"\nDétail technique : {error}"
        )
    return text


def main(argv: list[str] | None = None) -> int:
    try:
        from face_tracking.cli import main as cli_main
    except Exception as error:  # noqa: BLE001 - premier lancement sans dépendances
        print(_friendly_error(error), file=sys.stderr)
        return 1
    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env bash
# Fabrique l'exécutable autonome (dossier dist/SuiviVisages/).
# Usage : bash tools/build_exe.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON=".venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    PYTHON="python3"
fi

rm -rf build dist
"$PYTHON" -m PyInstaller --noconfirm --clean face_tracking.spec

if [ ! -d "dist/SuiviVisages" ]; then
    echo "Échec : dossier dist/SuiviVisages introuvable." >&2
    exit 1
fi

cp -f README.md DEPLOIEMENT.md dist/SuiviVisages/ 2>/dev/null || true

echo
echo "Terminé : $ROOT/dist/SuiviVisages"
echo "Test rapide : ./dist/SuiviVisages/SuiviVisages --list-detectors"

# Fabrique l'executable autonome Windows (dossier dist/SuiviVisages/).
# Usage : powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1
# (Messages sans accents : PowerShell 5 les lit correctement dans ce format.)
$ErrorActionPreference = "Stop"

$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

Write-Host "Nettoyage des anciennes versions..."
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue

Write-Host "Construction avec PyInstaller..."
& $python -m PyInstaller --noconfirm --clean face_tracking.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller a echoue (code $LASTEXITCODE)."
}

$target = Join-Path $root "dist\SuiviVisages"
if (-not (Test-Path (Join-Path $target "SuiviVisages.exe"))) {
    throw "L'executable n'a pas ete produit."
}

Copy-Item README.md $target -ErrorAction SilentlyContinue
Copy-Item DEPLOIEMENT.md $target -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "Termine : $target"
Write-Host "Test rapide : & '$target\SuiviVisages.exe' --list-detectors"
Write-Host "Pour distribuer : compressez le dossier SuiviVisages en .zip"

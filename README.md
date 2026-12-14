# Détection et suivi de visages dans une vidéo

Projet de vision artificielle (Python + OpenCV) : le programme localise les visages
dans chaque image d'une vidéo, leur attribue un **identifiant temporaire** et suit
ces identifiants d'une image à l'autre.

Deux détecteurs sont comparés : **YuNet** (réseau de neurones léger) et **Haar
Cascade** (méthode classique de Viola-Jones). Le suivi est assuré par une
association géométrique (recouvrement IoU, distance et prédiction de mouvement).

![Interface graphique du projet](figures/interface.png)

## En bref

- Interface graphique **Tkinter** : source, détecteur, réglages, options d'affichage.
- Ligne de commande complète pour les essais reproductibles (CSV, JSON, vidéo annotée).
- Démonstration hors ligne fournie : une séquence de 300 images et sa vérité terrain.
- Outils de mesure : rappel, stabilité des identifiants, temps par image.
- Résultat principal : **YuNet retrouve 99,7 % des visages de référence, Haar 20,2 %**, pour un temps par image deux fois plus court (29 ms contre 62 ms).
- Tout est en français : interface, messages, commentaires, documentation.

## Installation

### Prérequis : **Python 3.10 ou plus récent**, et une webcam ou un fichier vidéo.

```powershell
# Windows : création et activation de l'environnement virtuel
cd face_tracking_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Création et activation sur macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Installation des dépendances
python -m pip install -r requirements.txt

# Téléchargement et vérification des modèles (déjà fournis dans models/)
python tools/fetch_models.py
```

Si PowerShell refuse l'activation des scripts (`l'exécution de scripts est
désactivée`), lancez `Set-ExecutionPolicy -Scope Process Bypass` dans la fenêtre
courante, ou appelez directement `.\.venv\Scripts\python.exe main.py`. Sous macOS
ou Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/fetch_models.py
```

### Pourquoi OpenCV 4.x ?
OpenCV 5 a supprimé `cv2.CascadeClassifier` et ne fournit plus les fichiers
Haar Cascade. `requirements.txt` impose donc `opencv-python>=4.8,<5`.

## Démarrage rapide

```powershell
# Interface graphique (source par défaut : webcam 0)
python main.py

# Interface graphique avec la séquence de démonstration
python main.py --gui --source assets/demo_sequence.mp4

# Ligne de commande : webcam, avec fenêtre
python main.py --source 0

# Ligne de commande : vidéo, résultat enregistré + mesures exportées
python main.py --source assets/demo_sequence.mp4 `
               --output output/resultat.mp4 `
               --csv output/pistes.csv --json output/synthese.json
```

Sans argument, `python main.py` ouvre l'interface. Avec un argument, le
programme fonctionne en ligne de commande.

## L'interface graphique

| Élément | Rôle |
|---|---|
| **Source** | `0`, `1`… pour une webcam, ou le chemin d'un fichier vidéo / image |
| **Démo** | Charge la séquence fournie `assets/demo_sequence.mp4` (utile dans l'exécutable) |
| **Détecteur** | `yunet` (précision) ou `haar` (méthode classique) |
| **Échelle** | Réduction appliquée avant détection : plus bas = plus rapide |
| **Confiance minimale** | Seuil du détecteur YuNet (0,3 – 0,9) |
| **Voisins minimum** | Seuil du détecteur Haar (3 – 12) |
| **Mémoire d'une piste** | Nombre d'images sans détection avant d'oublier un identifiant |
| **Traînées / Points du visage** | Affiche l'historique du centre, ou les 5 points de YuNet |
| **Miroir** | Retourne l'image horizontalement (confortable à la webcam) |
| **Pleine résolution** | Désactive la réduction automatique à 1280 px (images 4K plus lentes) |
| **Enregistrer** | Écrit la vidéo annotée dans `output/` |
| **Capture PNG** | Enregistre l'image courante dans `output/snapshots/` |

Les réglages sont appliqués au prochain démarrage. La barre d'état affiche le
nombre de visages, les identifiants créés, les images par seconde et le numéro
de l'image.

## Ligne de commande

```powershell
python main.py [-h] [--source SOURCE] [--output OUTPUT] [--detector {yunet,haar}]
               [--scale SCALE] [--max-side MAX_SIDE] [--score SCORE] [--nms NMS]
               [--min-neighbors MIN_NEIGHBORS] [--max-missed MAX_MISSED]
               [--min-hits MIN_HITS] [--no-display] [--no-trails] [--mirror]
               [--landmarks] [--max-frames MAX_FRAMES] [--csv CSV] [--json JSON]
               [--snapshot-dir SNAPSHOT_DIR] [--gui] [--list-detectors] [--version]
```

### Exemples utiles :

```powershell
# Comparer les deux détecteurs sans fenêtre, sur 100 images
python main.py --source assets/demo_sequence.mp4 --detector haar --max-frames 100 --no-display

# Voir les détecteurs disponibles et les modèles manquants
python main.py --list-detectors

# Traitement plus rapide sur un ordinateur lent
python main.py --source ma_video.mp4 --scale 0.6

# Vidéo 4K : pleine résolution pour ne rater aucun petit visage (plus lent)
python main.py --source ma_video_4k.mp4 --max-side 0 --no-display
```

## Ressources de développement

```powershell
# Tests automatisés (bibliothèque standard uniquement)
python -m unittest discover -s tests -v

# Vérifier / télécharger les modèles
python tools/fetch_models.py --check

# Comparer les deux détecteurs et régénérer figures/resultats.md + benchmark.png
python tools/evaluate.py

# Régénérer les figures illustratives du rapport
python tools/capture_figures.py

# Fabriquer l'exécutable autonome (Windows)
powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1

# Sous macOS / Linux :
bash tools/build_exe.sh

`tools/` a besoin de `matplotlib` : `python -m pip install -r requirements-dev.txt`
(qui installe aussi PyInstaller pour l'exécutable).
```

## Compatibilité et déploiement

Le projet tourne sur **Windows 10/11, macOS 11+ et Linux 64 bits**, sans carte
graphique. Il faut Python 3.10 ou plus récent — sauf avec l'exécutable autonome,
qui embarque tout. Les webcams et les fichiers vidéo sont pris en charge ; une
session sans écran reste utilisable en ligne de commande avec `--no-display`.

Pour une autre machine, trois options sont détaillées dans [`DEPLOIEMENT.md`](DEPLOIEMENT.md) :

1. **Installation classique avec Python** — recommandée pour travailler.
2. **Dossier portable** — copie du dossier + création de venv sur la machine cible.
3. **Exécutable autonome** — `dist/SuiviVisages/SuiviVisages.exe` — aucune installation
   de Python sur le PC cible (environ 165 Mo).

### Tableau récapitulatif des performances (sur la machine de test)

| Source | Réglage | Temps par image | Débit |
|---|---|---|---|
| Séquence de démonstration 960 × 540 | défaut | 29–32 ms | ≈ 26 images/s |
| Vidéo 1080p (1920 × 1080) | réduction auto à 1280 px | 79 ms | ≈ 13 images/s |
| Vidéo 4K (3840 × 2160) | réduction auto à 1280 px | 76 ms | ≈ 13 images/s |
| Vidéo 4K | pleine résolution (`--max-side 0`) | 664 ms | ≈ 1,5 image/s |

La réduction automatique (`max_side`, 1280 px par défaut) est ce qui rend la 4K
utilisable : elle divise le temps de calcul par huit. Sur un PC plus lent,
ajoutez `--scale 0,75` ou `--max-side 960`. Sur un PC très puissant, l'option
« Pleine résolution » de l'interface (ou `--max-side 0`) conserve les visages
les plus petits.

### Formats et codecs

- **Entrées** : tout ce que lit FFmpeg via OpenCV — MP4 (H.264/H.265), AVI (MJPEG,
  Xvid), MOV, MKV, WebM, ainsi que PNG, JPEG, BMP, WebP, TIFF. Un fichier exotique
  (HEVC 10 bits, ProRes) peut échouer : convertissez-le en H.264 avec HandBrake ou
  `ffmpeg -i entree.mov -c:v libx264 sortie.mp4`.
- **Sorties vidéo** : MP4 (codec `mp4v`) par défaut, AVI (Xvid) ou MKV. L'écriture
  passe par un fichier temporaire puis un renommage : un arrêt brutal ne laisse pas
  de fichier tronqué, et les noms accentués (`vidéo_élève.mp4`) sont acceptés.
- **Images** : lecture et écriture via `imDecode`/`imEncode`, donc les chemins avec
  accents, espaces ou caractères chinois fonctionnent — défaut connu de
  `cv2.imread`/`cv2.imwrite` sous Windows, corrigé ici.
- **CSV** : encodage UTF-8 avec BOM, pour qu'Excel affiche correctement les accents.

### Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| « OpenCV n'est pas installé » | mauvais interpréteur Python | utilisez `.\.venv\Scripts\python.exe` ou activez le venv |
| « Modèle YuNet introuvable » | `models/` absent | `python tools/fetch_models.py` |
| « Impossible d'ouvrir la source 0 » | webcam absente ou déjà utilisée | fermez l'application qui utilise la caméra, essayez `--source 1` |
| Fenêtre impossible / pas d'affichage | session sans écran (SSH, serveur) | ajoutez `--no-display` |
| Aucune vidéo produite | codec ou dossier non inscriptible | changez l'extension en `.avi`, vérifiez les droits du dossier |
| Rendu saccadé en 4K | CPU limité | `--max-side 960` ou `--scale 0,75` |
| Accents mal affichés dans la console | page de code Windows | le programme force l'UTF-8 ; sinon `chcp 65001` |
| `python3-tk` manquant (Linux) | paquet Tkinter absent | `sudo apt install python3-tk` |
| macOS : caméra refusée | autorisation système | Réglages → Confidentialité → Caméra → autoriser le Terminal |

### Vie privée et sécurité

- Aucune image n'est envoyée sur le réseau : tout le traitement est local.
- Les vidéos et captures restent dans `output/` ; supprimez-les après usage.
- Les identifiants affichés sont temporaires et anonymes : ce projet ne fait
  pas de reconnaissance faciale et n'entraîne aucun modèle.
- Filmez uniquement des personnes consentantes ; pour une démonstration
  publique, préférez la séquence fournie ou une vidéo libre de droits.

### Vérifications avant de rendre le projet

```powershell
# 1. Tests automatisés (45 tests, aucune dépendance supplémentaire)
python -m unittest discover -s tests -v

# 2. Modèles présents et valides
python tools/fetch_models.py --check

# 3. Démonstration complète, sans fenêtre
python main.py --source assets/demo_sequence.mp4 --no-display `
               --output output/verification.mp4 --json output/verification.json

# 4. Résultats du rapport
python tools/evaluate.py
```

Si ces quatre commandes passent, le projet est prêt à être installé sur un
autre PC ou présenté en soutenance.

## Structure du dépôt

```
├── main.py                  point d'entrée (interface ou ligne de commande)
├── face_tracking/           le programme, découpé en modules
│   ├── config.py            réglages (dataclasses immuables)
│   ├── detectors.py         YuNet et Haar derrière une interface unique
│   ├── tracker.py           association, identifiants, lissage
│   ├── annotate.py          rectangles, traînées, points, bandeau
│   ├── pipeline.py          image → détection → suivi → dessin
│   ├── video.py             webcam, fichier vidéo, image fixe
│   ├── fileio.py            images/vidéos robustes aux chemins accentués
│   ├── metrics.py           mesures, CSV, synthèse JSON / Markdown
│   ├── cli.py               ligne de commande
│   └── gui.py               interface Tkinter
├── tools/                   scripts de préparation, de mesure et de build
│   ├── fetch_models.py      télécharge et vérifie les modèles
│   ├── make_demo_video.py   fabrique la séquence de démonstration
│   ├── evaluate.py          mesure les détecteurs, produit le tableau
│   ├── capture_figures.py   produit les figures du rapport
│   ├── build_exe.ps1/.sh    fabrique l'exécutable autonome
│   └── version_info.txt     métadonnées de l'exécutable
├── tests/                   tests automatisés (`unittest`)
├── models/                  YuNet (ONNX) + cascades Haar
├── assets/                  photo source, séquence de démo, vérité terrain
├── figures/                 figures et résultats du rapport
├── face_tracking.spec       recette PyInstaller
├── DEPLOIEMENT.md           installation, portabilité, fabrication de l'exécutable
├── README.md                cette page
└── output/                  résultats générés (ignoré par git)
```
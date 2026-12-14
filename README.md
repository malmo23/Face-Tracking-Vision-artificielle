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
- Réduction automatique des images 4K : une vidéo 3840 × 2160 passe de 1,5 à 13 images/s sans réglage.
- Chemins accentués (`vidéo_élève.mp4`) pris en charge, y compris pour les captures et les vidéos écrites.
- Exécutable autonome Windows/macOS/Linux : aucune installation de Python sur le PC de démonstration.
- Tout est en français : interface, messages, commentaires, documentation.

## Installation

Prérequis : **Python 3.10 ou plus récent**, et une webcam ou un fichier vidéo.

```powershell
cd face_tracking_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/fetch_models.py
```

Si PowerShell refuse l'activation (`l'exécution de scripts est désactivée`),
lancez `Set-ExecutionPolicy -Scope Process Bypass` dans la fenêtre courante, ou
appelez directement `.\.venv\Scripts\python.exe main.py`. Sous macOS ou Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/fetch_models.py
```

`tools/fetch_models.py` télécharge les modèles dans `models/` et vérifie leur
empreinte (le script est sans danger : il ne remplace pas un fichier valide).
Les modèles sont déjà présents dans le dépôt de rendu.

> **Pourquoi OpenCV 4.x ?** OpenCV 5 a supprimé `cv2.CascadeClassifier` et ne
> fournit plus les fichiers Haar Cascade. `requirements.txt` impose donc
> `opencv-python>=4.8,<5`.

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

Sans argument, `python main.py` ouvre l'interface. Avec un argument, le programme
fonctionne en ligne de commande.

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

```
python main.py [-h] [--source SOURCE] [--output OUTPUT] [--detector {yunet,haar}]
               [--scale SCALE] [--max-side MAX_SIDE] [--score SCORE] [--nms NMS]
               [--min-neighbors MIN_NEIGHBORS] [--max-missed MAX_MISSED]
               [--min-hits MIN_HITS] [--no-display] [--no-trails] [--mirror]
               [--landmarks] [--max-frames MAX_FRAMES] [--csv CSV] [--json JSON]
               [--snapshot-dir SNAPSHOT_DIR] [--gui] [--list-detectors] [--version]
```

Exemples utiles :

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

**Touches** dans la fenêtre vidéo : `Q` / `Échap` quitter, `S` capture PNG,
`Espace` pause, `T` traînées, `H` aide, `M` miroir.

## Sources de démonstration

| Fichier | Contenu |
|---|---|
| `assets/source_group.jpg` | Photo de groupe (11 visages de référence), domaine public |
| `assets/demo_sequence.mp4` | Séquence de 300 images (960×540, 25 im/s) générée à partir de la photo |
| `assets/demo_sequence_gt.json` | Vérité terrain : position et numéro de chaque visage, image par image |

La séquence est fabriquée en simulant un **mouvement de caméra** dans la photo :
les visages se déplacent, entrent et sortent du cadre, ce qui permet de tester
la création, la conservation et l'oubli des identifiants sans filmer personne.

```powershell
# Régénérer la séquence et sa vérité terrain
python tools/make_demo_video.py

# Utiliser votre propre image (le cadrage se centre sur les plus grands visages)
python tools/make_demo_video.py --image ma_photo.jpg --zoom 0.8

# Capturer votre propre séquence à la webcam (accord des personnes requis)
python tools/make_demo_video.py --webcam 0 --seconds 15
```

Pour un essai avec une vraie vidéo, il suffit de la passer à `--source` : aucun
format particulier n'est exigé.

## Résultats mesurés

Protocole : les 300 images de `assets/demo_sequence.mp4` sont traitées par chaque
détecteur avec les réglages par défaut (confiance 0,6 ; échelle 1,0), puis les
pistes sont comparées à la vérité terrain.

| Mesure | YuNet | Haar Cascade |
|---|---|---|
| Visages de référence (cumul) | 1094 | 1094 |
| Visages retrouvés | 1091 | 221 |
| Rappel | **99,7 %** | 20,2 % |
| Identifiant conservé | 100,0 % | 100,0 % |
| Continuité moyenne | 100,0 % | 100,0 % |
| Fragments par visage | 1,0 | 1,0 |
| Détections par image | 4,01 | 1,3 |
| Temps par image (960×540) | **29,0 ms** | 62,0 ms |

![Comparaison des détecteurs](figures/benchmark.png)

Lecture : YuNet retrouve presque tous les visages de la séquence et reste deux fois
plus rapide. Haar Cascade, lui, n'en voit qu'un sur cinq et manque systématiquement
les visages sous le casque ou dans l'ombre. Les deux détecteurs conservent
parfaitement les identifiants **sur les visages qu'ils détectent** : le principal
problème est la détection, pas l'association.

Relâcher les seuils de Haar (3 voisins, échelle 1,05) ferait monter le rappel à
29,1 %, et à 35,3 % avec 2 voisins — mais les détections passeraient alors de 1,3
à 7,1 par image (contre 3,7 visages réels) et le temps doublerait. Les réglages
par défaut restent donc le meilleur compromis.

> **Honnêteté de la mesure.** Les 11 visages de référence sont détectés par YuNet
> avec une confiance élevée (≥ 0,85) et un contrôle de la géométrie des points,
> puis vérifiés visuellement sur la photo. La vérité terrain reste dérivée de
> YuNet : elle ne permet pas de mesurer une « précision » absolue (on ne peut pas
> distinguer une fausse détection d'un vrai visage non annoté), mais elle est
> fiable pour le rappel et la stabilité des identifiants. Les chiffres complets
> sont dans [`figures/resultats.md`](figures/resultats.md) et se régénèrent avec
> `python tools/evaluate.py`.

## Comment ça marche

```text
Vidéo / webcam / image
        ↓
Lecture d'une image (VideoSource)
        ↓
Détection des visages : YuNet (ONNX) ou Haar Cascade
        ↓
Association avec les pistes existantes : IoU + distance + vitesse estimée
        ↓
Lissage du rectangle, gestion des identifiants et des oublis
        ↓
Dessin : rectangles, numéros, traînées, points, bandeau de mesures
        ↓
Affichage, enregistrement, CSV / JSON
```

**Détection.** YuNet est un réseau de neurones convolutif léger (fichier ONNX,
modèle `face_detection_yunet_2023mar`, licence MIT, OpenCV Zoo). Il fournit un
rectangle, un score de confiance et cinq points du visage (yeux, nez, coins de la
bouche). Haar Cascade applique le principe de Viola-Jones : caractéristiques en
escalier, images intégrales et cascade de classificateurs, sur une image en
niveaux de gris égalisée en contraste.

**Suivi.** À chaque image, les pistes existantes sont comparées aux nouvelles
détections. Chaque couple piste/détection reçoit un coût qui combine le
recouvrement (IoU) et la distance des centres ; seuls les couples assez proches et
de taille comparable sont examinés, puis les moins coûteux sont appariés en
premier. Le rectangle affiché est lissé pour éviter le tremblement, et une piste
non détectée est conservée quelques images avant d'être oubliée. Les numéros sont
**locaux à la vidéo** : ils ne désignent pas l'identité des personnes.

## Organisation du projet

```text
face_tracking_project/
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
│   └── build_exe.ps1/.sh    fabrique l'exécutable autonome
├── tests/                   tests automatisés (`unittest`)
├── models/                  YuNet (ONNX) + cascades Haar
├── assets/                  photo source, séquence de démo, vérité terrain
├── figures/                 figures et résultats du rapport
├── face_tracking.spec       recette PyInstaller
├── DEPLOIEMENT.md           installation, portabilité, exécutable
└── output/                  résultats générés (ignoré par git)
```

## Outils de développement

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
```

`tools/` a besoin de `matplotlib` : `python -m pip install -r requirements-dev.txt`
(qui installe aussi PyInstaller pour l'exécutable).

## Compatibilité et déploiement

Le projet tourne sur **Windows 10/11, macOS 11+ et Linux 64 bits**, sans carte
graphique. Il faut Python 3.10 ou plus récent — sauf avec l'exécutable autonome,
qui embarque tout. Les webcams et les fichiers vidéo sont pris en charge ; une
session sans écran reste utilisable en ligne de commande avec `--no-display`.

Pour une autre machine, trois options sont détaillées dans
[`DEPLOIEMENT.md`](DEPLOIEMENT.md) : installation classique avec Python, copie
du dossier portable, ou exécutable construit avec `tools/build_exe.ps1`
(environ 165 Mo, aucune installation sur le PC cible).

Le programme réduit automatiquement les images à 1280 px de côté pour la
détection : une vidéo 4K passe ainsi de 1,5 à 13 images/s, et la séquence de
démonstration reste à environ 26 images/s. Les chemins accentués et les noms de
fichiers non ASCII sont gérés pour les images comme pour les vidéos.

```powershell
# Vérification rapide après installation
python -m unittest discover -s tests -v
```

## Limites

- Pas de reconnaissance faciale : les identifiants sont temporaires et anonymes.
- Les visages très petits, flous, de profil ou occultés sont mal détectés,
  surtout avec Haar Cascade.
- Deux visages qui se croisent peuvent échanger leurs numéros.
- La séquence de démonstration est synthétique (mouvement de caméra dans une
  photo) : elle ne contient ni flou de mouvement, ni changement d'éclairage.
- Les temps mesurés dépendent de la machine et de la résolution.

## Vie privée

Pour toute démonstration, filmez avec l'accord des personnes et gardez les vidéos
en local. Ce projet ne stocke aucun visage et n'entraîne aucun modèle : les
images sont traitées à la volée, puis oubliées. Supprimez les vidéos de test
lorsqu'elles ne sont plus utiles.

## Rapport et soutenance

Le dossier académique complet est dans [`rapport.md`](rapport.md) : méthode,
protocole expérimental, résultats chiffrés, analyse des erreurs, limites,
améliorations et plan de présentation orale.

Quelques figures du rapport :

| | |
|---|---|
| ![Détection YuNet et Haar](figures/comparaison_detecteurs.png) | ![Points du visage](figures/points_visage.png) |
| Comparaison des détecteurs sur une image | Cinq points du visage fournis par YuNet |

![Suivi en action](figures/suivi_en_action.png)

## Crédits

- Photo de démonstration : *RIMPAC 2022 – Faces of MOUT*, U.S. Marine Corps,
  photo de Lance Cpl. Haley Fourmet Gustavsen, **domaine public**
  ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:220715-M-GI936-1001_-_RIMPAC_2022_-_Faces_of_MOUT.jpg)).
- Détecteur YuNet : modèle du [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
  licence MIT (Wu, Peng et Yu, *YuNet: A Tiny Millisecond-Level Face Detector*, 2023).
- Haar Cascade : fichiers fournis par le dépôt OpenCV (licence Apache 2.0).
- Réalisé avec OpenCV, NumPy et Tkinter.
#   F a c e - T r a c k i n g - V i s i o n - a r t i f i c i e l l e  
 
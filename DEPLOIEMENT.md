# Déploiement et compatibilité

Ce document répond à deux questions : **sur quels ordinateurs le projet
fonctionne-t-il ?** et **comment l'installer ou le distribuer ?**

## 1. Réponse courte

Oui, le projet fonctionne sur la grande majorité des PC récents, sans carte
graphique et sans connexion Internet une fois installé :

| Système | Version minimale | État |
|---|---|---|
| Windows | 10 ou 11, 64 bits | ✅ testé (Windows 11, Python 3.14, OpenCV 4.14) |
| macOS | 11 Big Sur ou plus récent, Intel ou Apple Silicon | ✅ compatible (roue `opencv-python` universelle) |
| Linux | Ubuntu 20.04 / Debian 11 ou équivalent, 64 bits | ✅ compatible (paquet `python3-tk` requis pour l'interface) |

Ce qui est **nécessaire** :

- un processeur 64 bits (x86-64 ou ARM64) ;
- Python 3.10 ou plus récent — **ou** l'exécutable autonome, qui n'a pas besoin
  de Python ;
- 400 Mo d'espace disque pour l'environnement Python (233 Mo mesurés) ou
  environ 165 Mo pour l'exécutable autonome ;
- une webcam **uniquement** pour le direct ; les fichiers vidéo et les images
  fonctionnent sans caméra.

Ce qui n'est **pas** nécessaire : carte graphique, CUDA, accès administrateur,
Internet (les modèles sont fournis dans `models/`).

Ce qui ne fonctionne **pas** : Windows 7/8, Python 32 bits, Android, iOS,
ChromeOS, et les serveurs sans affichage graphique pour l'interface Tkinter
(la ligne de commande reste utilisable avec `--no-display`).

### Performances mesurées sur la machine de test

| Source | Réglage | Temps par image | Débit |
|---|---|---|---|
| Séquence de démonstration 960 × 540 | défaut | 29–32 ms | ≈ 26 images/s |
| Vidéo 1080p (1920 × 1080) | réduction auto à 1280 px | 79 ms | ≈ 13 images/s |
| Vidéo 4K (3840 × 2160) | réduction auto à 1280 px | 76 ms | ≈ 13 images/s |
| Vidéo 4K | pleine résolution (`--max-side 0`) | 664 ms | ≈ 1,5 image/s |

La réduction automatique (`max_side`, 1280 px par défaut) est ce qui rend la 4K
utilisable : elle divise le temps de calcul par huit. Sur un PC plus lent,
ajoutez `--scale 0.75` ou `--max-side 960`. Sur un PC très puissant, l'option
« Pleine résolution » de l'interface (ou `--max-side 0`) conserve les visages
les plus petits.

## 2. Trois façons de déployer

### A. Installation classique avec Python (recommandée pour travailler)

```powershell
cd face_tracking_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/fetch_models.py       # inutile si models/ est déjà fourni
python main.py                      # interface graphique
python main.py --source assets/demo_sequence.mp4 --no-display
```

Sous Linux ou macOS, remplacez l'activation par `source .venv/bin/activate`.
`tools/fetch_models.py` ne télécharge que les fichiers absents ou invalides et
vérifie leur empreinte SHA-256 : une installation peut donc être préparée hors
ligne en copiant `models/` à la main.

Pour les outils de mesure et de figures :

```powershell
python -m pip install -r requirements-dev.txt
python tools/evaluate.py
```

### B. Dossier portable, sans installation

Le projet n'a aucune dépendance système cachée : un dossier contenant
`main.py`, `face_tracking/`, `models/`, `assets/` et un environnement virtuel
fonctionne tel quel sur la même famille de système.

```powershell
# Sur une machine de même architecture, après l'installation A :
Compress-Archive -Path main.py, face_tracking, models, assets, requirements.txt `
                 -DestinationPath suivi_visages.zip
```

Sur la machine cible, décompressez puis créez un nouvel environnement
(un `.venv` n'est **pas** portable d'un PC à l'autre) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

> Un `.venv` copié tel quel peut fonctionner si le chemin et la version de
> Python sont identiques, mais ce n'est pas garanti. En cas de doute,
> recréez-le : c'est la méthode fiable.

### C. Exécutable autonome (recommandé pour une démonstration ou un jury)

L'exécutable embarque Python, OpenCV, Tkinter, les modèles et la séquence de
démonstration. **Aucune installation n'est nécessaire sur le PC cible.**

```powershell
# Une seule fois, sur la machine de construction :
python -m pip install -r requirements-dev.txt
powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1
```

Résultat : `dist\SuiviVisages\SuiviVisages.exe` (dossier d'environ 165 Mo).
Lancez l'exécutable sans argument pour ouvrir l'interface, ou avec les mêmes
options que `main.py` :

```powershell
.\dist\SuiviVisages\SuiviVisages.exe
.\dist\SuiviVisages\SuiviVisages.exe --list-detectors
.\dist\SuiviVisages\SuiviVisages.exe --source "C:\videos\essai.mp4" --no-display --output sortie.mp4
```

Pour distribuer, compressez le **dossier entier** `dist\SuiviVisages` (pas
seulement le `.exe`) :

```powershell
Compress-Archive -Path dist\SuiviVisages -DestinationPath SuiviVisages_windows.zip
```

Les fichiers produits (vidéos annotées, captures, CSV) sont écrits dans un
sous-dossier `output/` créé à côté de l'exécutable. Déposez donc le dossier
dans un emplacement où l'utilisateur a le droit d'écrire (Bureau, Documents,
clé USB) : un dossier système en lecture seule empêcherait l'enregistrement.

Sous macOS ou Linux, la même recette s'applique :

```bash
python3 -m pip install -r requirements-dev.txt
bash tools/build_exe.sh
./dist/SuiviVisages/SuiviVisages
```

Les binaires PyInstaller ne sont **pas** multiplateformes : construisez
l'exécutable sur le système où il doit tourner (Windows → `.exe`, macOS →
binaire Mach-O, Linux → binaire ELF). Un binaire macOS non signé est bloqué
au premier lancement : clic droit → **Ouvrir**, ou
`xattr -dr com.apple.quarantine dist/SuiviVisages`.

## 3. Préparer un poste pour une soutenance

1. Copier le dossier (ou l'exécutable) sur le PC de présentation.
2. Tester **hors ligne** : couper le Wi-Fi, lancer la démo fournie
   (bouton **Démo** de l'interface, ou `--source assets/demo_sequence.mp4`).
3. Vérifier la webcam si elle est utilisée (autorisation caméra, index `0`,
   puis `1` si plusieurs caméras).
4. Prévoir une vidéo de secours : `assets/demo_sequence.mp4` ne dépend
   d'aucune caméra.
5. Vérifier que le dossier `output/` est accessible en écriture.
6. Sur Windows, un exécutable non signé peut déclencher SmartScreen :
   « Informations complémentaires » → « Exécuter quand même ». Une signature
   de code n'est pas nécessaire pour un projet académique.

## 4. Formats et codecs

- **Entrées** : tout ce que lit FFmpeg via OpenCV — MP4 (H.264/H.265),
  AVI (MJPEG, Xvid), MOV, MKV, WebM, ainsi que PNG, JPEG, BMP, WebP, TIFF.
  Un fichier exotique (HEVC 10 bits, ProRes) peut échouer : convertissez-le
  en H.264 avec HandBrake ou `ffmpeg -i entree.mov -c:v libx264 sortie.mp4`.
- **Sorties vidéo** : MP4 (codec `mp4v`) par défaut, AVI (Xvid) ou MKV.
  L'écriture passe par un fichier temporaire puis un renommage : un arrêt
  brutal ne laisse pas de fichier tronqué, et les noms accentués
  (`vidéo_élève.mp4`) sont acceptés.
- **Images** : lecture et écriture via `imdecode`/`imencode`, donc les
  chemins avec accents, espaces ou caractères chinois fonctionnent — un
  défaut connu de `cv2.imread`/`cv2.imwrite` sous Windows, corrigé ici.
- **CSV** : encodage UTF-8 avec BOM, pour qu'Excel affiche correctement les
  accents.

## 5. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| « OpenCV n'est pas installé » | mauvais interpréteur Python | utilisez `.\.venv\Scripts\python.exe` ou activez le venv |
| « Modèle YuNet introuvable » | `models/` absent | `python tools/fetch_models.py` |
| « Impossible d'ouvrir la source 0 » | webcam absente ou déjà utilisée | fermez l'application qui utilise la caméra, essayez `--source 1` |
| Fenêtre impossible / pas d'affichage | session sans écran (SSH, serveur) | ajoutez `--no-display` |
| Aucune vidéo produite | codec ou dossier non inscriptible | changez l'extension en `.avi`, vérifiez les droits du dossier |
| Rendu saccadé en 4K | CPU limité | `--max-side 960` ou `--scale 0.75` |
| Accents mal affichés dans la console | page de code Windows | le programme force l'UTF-8 ; sinon `chcp 65001` |
| `python3-tk` manquant (Linux) | paquet Tkinter absent | `sudo apt install python3-tk` |
| macOS : caméra refusée | autorisation système | Réglages → Confidentialité → Caméra → autoriser le Terminal |

## 6. Vie privée et sécurité

- Aucune image n'est envoyée sur le réseau : tout le traitement est local.
- Les vidéos et captures restent dans `output/` ; supprimez-les après usage.
- Les identifiants affichés sont temporaires et anonymes : ce projet ne fait
  pas de reconnaissance faciale et n'entraîne aucun modèle.
- Filmez uniquement des personnes consentantes ; pour une démonstration
  publique, préférez la séquence fournie ou une vidéo libre de droits.

## 7. Vérifications avant de rendre le projet

```powershell
# 1. Tests automatisés (bibliothèque standard, aucune dépendance en plus)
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

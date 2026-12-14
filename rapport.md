# Détection et suivi de visages dans une vidéo

**Dossier de projet — vision artificielle**  
**Sujet :** *Face Detection and Tracking in Video*  
**Outils :** Python 3, OpenCV, Tkinter, NumPy  
**Livrables :** programme, interface graphique, séquence de démonstration annotée, mesures reproductibles, figures

---

## 1. Résumé

Ce projet réalise la détection de visages dans une vidéo, puis le suivi de ces visages d'une image à l'autre sous forme d'**identifiants temporaires**. Deux détecteurs sont comparés : **YuNet**, un réseau de neurones convolutif léger (fichier ONNX), et **Haar Cascade**, la méthode classique de Viola-Jones. Le suivi repose sur une association géométrique entre les rectangles de deux images successives : recouvrement (IoU), distance des centres, taille et prédiction de mouvement.

Le programme existe sous deux formes : une **interface graphique** (Tkinter) pour la démonstration, et une **ligne de commande** pour les essais reproductibles (export CSV/JSON, vidéo annotée). Une séquence de 300 images et sa vérité terrain sont fournies afin que les résultats puissent être vérifiés sans caméra.

Sur cette séquence, YuNet retrouve **99,7 %** des visages de référence contre **20,2 %** pour Haar Cascade, tout en étant **deux fois plus rapide** (29,0 ms contre 62,0 ms par image en 960×540). Les deux méthodes conservent parfaitement l'identifiant des visages qu'elles détectent (100 %) : la difficulté principale est la détection, pas l'association.

## 2. Introduction et problématique

Une vidéo est une succession d'images. Repérer un visage dans une image isolée est un problème de **détection** ; savoir que le visage de l'image *t* est le même que celui de l'image *t − 1* est un problème de **suivi**. Ces deux opérations sont indépendantes : un détecteur parfait image par image ne fournit toujours aucun identifiant stable, et un suivi parfait ne sert à rien si le visage n'est jamais détecté.

La problématique du projet est donc double :

1. **Où sont les visages ?** Localiser chaque visage par un rectangle, avec un score de confiance.
2. **Qui est qui ?** Associer les détections successives pour attribuer à chaque visage un numéro cohérent, puis gérer son apparition, son occultation temporaire et sa sortie du cadre.

Ces identifiants sont **locaux à la vidéo** : ils ne correspondent pas à l'identité civile des personnes. Le projet ne fait pas de reconnaissance faciale et ne compare aucun visage à une base de données.

**Objectifs pédagogiques :** mettre en œuvre une bibliothèque de vision (OpenCV), comprendre la complémentarité entre méthode classique et apprentissage profond, concevoir un algorithme de suivi simple et l'évaluer honnêtement sur des données annotées.

## 3. Notions et état de l'art

### 3.1 Détection de visages

**Viola-Jones (2001).** Le détecteur Haar Cascade repose sur trois idées : des caractéristiques simples en « marches d'escalier » (différences de luminance entre zones), calculées en temps constant grâce à l'**image intégrale**; une sélection des caractéristiques les plus discriminantes par **AdaBoost**; et une **cascade** de classificateurs de complexité croissante, qui élimine très vite les fenêtres sans visage. C'est une méthode rapide et interprétable, mais fragile aux poses non frontales, aux occultations et aux petits visages. OpenCV fournit des cascades pré-entraînées (`haarcascade_frontalface_default.xml`).

**YuNet (2023).** YuNet est un détecteur convolutional « tiny » conçu pour fonctionner en quelques millisecondes sur processeur. Il prédit simultanément les rectangles, les scores et **cinq points du visage** (yeux, nez, coins de la bouche). Le modèle utilisé (`face_detection_yunet_2023mar.onnx`, OpenCV Zoo, licence MIT) atteint ≈ 0,88 d'AP sur WIDER Face (sous-ensemble facile) et détecte des visages d'environ 10 à 300 pixels de côté. Il est disponible dans OpenCV via `cv2.FaceDetectorYN`.

### 3.2 Suivi multi-objets

Le suivi est ici de type *tracking-by-detection* : à chaque image, on détecte, puis on associe. Les approches classiques vont de l'association par distance ou IoU (simple, rapide) à l'algorithme hongrois avec modèle de mouvement (SORT, DeepSORT), en passant par des filtres de Kalman. Notre choix — **appariement glouton sur un coût combinant IoU, distance et taille**, avec vitesse estimée — est volontairement simple : il tient en une page de code, s'explique à l'oral et suffit pour une démonstration en temps réel.

## 4. Méthode

### 4.1 Architecture logicielle

Le programme est un paquet Python (`face_tracking/`) découpé en modules à responsabilité unique, plus un point d'entrée `main.py` :

| Module | Rôle |
|---|---|
| `config.py` | Tous les réglages, sous forme de dataclasses immuables (`frozen=True`) |
| `detectors.py` | Interface commune `detect(image) → list[Detection]` ; implémentations YuNet et Haar |
| `tracker.py` | Association, identifiants, lissage, cycle de vie des pistes |
| `annotate.py` | Rectangles, numéros, traînées, points du visage, bandeau de mesures |
| `pipeline.py` | Chaîne complète image → détection → suivi → dessin |
| `video.py` | Webcam, fichier vidéo ou image fixe, avec une interface uniforme |
| `fileio.py` | Lecture/écriture robuste : chemins accentués, vidéo écrite via fichier temporaire |
| `metrics.py` | Compteurs, export CSV, synthèse JSON / Markdown |
| `cli.py` | Ligne de commande (tous les réglages) |
| `gui.py` | Interface Tkinter (aucune dépendance supplémentaire) |

Ce découpage permet de remplacer un détecteur ou le suivi sans toucher au reste : `FrameProcessor` reçoit un détecteur et un `AppConfig`, et ne connaît que leurs interfaces.

### 4.2 Chaîne de traitement

```text
Vidéo / webcam / image
        ↓
Lecture d'une image                      (VideoSource)
        ↓
Détection des visages                    (YuNet ou Haar Cascade)
        ↓
Prédiction + appariement                 (IouTracker)
        ↓
Lissage, cycle de vie, identifiants
        ↓
Dessin                                   (Annotator)
        ↓
Affichage / enregistrement / CSV / JSON  (cli.py, gui.py)
```

### 4.3 Détection avec YuNet

À chaque image, on fixe la taille d'entrée du réseau à la taille réelle de l'image (`setInputSize`), puis on lit la matrice de sortie : une ligne par visage, avec `x, y, w, h`, le score et dix coordonnées (cinq points). Trois réglages contrôlent le résultat :

- **seuil de confiance** (0,6 par défaut) : élimine les détections douteuses ;
- **seuil NMS** (0,3) : supprime les rectangles qui se recouvrent trop ;
- **taille minimale** (24 px) : écarte les visages trop petits pour être suivis de façon stable.

Les rectangles sont ramenés dans les limites de l'image, puis les points sont conservés pour l'affichage optionnel.

**Réduction automatique.** Avant l'inférence, l'image est réduite si son plus grand côté dépasse `max_side` (1280 px par défaut). Les coordonnées sont ensuite multipliées par l'échelle inverse, donc les rectangles restent exprimés dans l'image d'origine : le réglage est invisible pour l'utilisateur. Sur la séquence de démonstration (960 × 540), rien ne change. Sur une vidéo 4K, le temps par image mesuré passe de 664 ms à 76 ms (1,5 à 13 images/s), au prix d'une perte possible sur les visages les plus petits ; l'option « pleine résolution » désactive cette réduction.

### 4.4 Détection avec Haar Cascade

L'image est convertie en niveaux de gris et son contraste est égalisé (`equalizeHist`). La cascade frontale est appliquée avec un facteur d'échelle de 1,1 et 5 voisins minimum, sur des fenêtres d'au moins 30 px. Une seconde cascade de profil (`haarcascade_profileface.xml`) est fournie dans `models/` mais n'est pas activée par défaut : son coût est élevé et elle produit davantage de fausses détections.

### 4.5 Association et cycle de vie des pistes

Chaque piste mémorise un rectangle lissé, une vitesse estimée (moyenne mobile des déplacements du centre) et un compteur d'images manquées.

**Prédiction.** Le rectangle de la piste est projeté dans l'image suivante : `x' = x + v_x`, `y' = y + v_y`.

**Coût d'appariement.** Pour chaque couple (piste, détection), on calcule

```text
coût = 0,65 × (1 − IoU) + 0,35 × min(distance / d_max, 1)
```

avec `IoU = aire(intersection) / aire(union)`. Deux garde-fous éliminent les couples aberrants : la distance entre le centre prédit et la détection doit rester inférieure à **10 % de la diagonale** de l'image, et le rapport d'aire doit rester dans un facteur **1,8**.

**Appariement glouton.** Les couples sont triés par coût croissant ; chacun n'est retenu que si la piste et la détection sont encore libres. C'est une approximation de l'algorithme hongrois, plus simple et suffisante ici.

**Cycle de vie.** Une détection non appariée crée une piste. Un identifiant n'est affiché qu'après `min_hits = 2` détections (anti-faux positifs). Une piste non détectée vieillit et reste « en mémoire » jusqu'à `max_missed = 20` images, ce qui permet de retrouver le même numéro après une occultation courte ; au-delà, elle est oubliée. Les pistes oubliées alimentent la statistique de durée de vie.

**Lissage.** Le rectangle affiché est un mélange convexe de l'ancien et du nouveau (`0,65 × ancien + 0,35 × nouveau`), et la traînée suit le centre lissé : l'affichage reste stable malgré le bruit du détecteur.

### 4.6 Affichage et mesures

L'annotation comprend le rectangle, le numéro (« Visage 3 »), éventuellement la confiance et les cinq points, une traînée colorée par identifiant et un bandeau discret (nombre de visages, FPS, identifiants créés, nom du détecteur). Les libellés sont masqués sous 72 px de large pour éviter la surcharge sur les visages lointains, et la traînée n'est dessinée que si le déplacement est significatif.

Le programme enregistre enfin :

- une **vidéo annotée** (option `--output`) ;
- un **CSV** des pistes (une ligne par piste et par image) ;
- une **synthèse JSON** (images traitées, FPS moyen, âge moyen des pistes, nombre d'identifiants créés).

## 5. Dispositif expérimental

### 5.1 Source et séquence de démonstration

La photo source (`assets/source_group.jpg`, 6219 × 4146) est une photographie de groupe du domaine public (U.S. Marine Corps, RIMPAC 2022). YuNet y détecte **11 visages** avec un seuil élevé (0,85) et un contrôle de la géométrie des cinq points ; ce sont les identités de référence.

La séquence `assets/demo_sequence.mp4` (300 images, 960 × 540, 25 im/s, 12 s) est fabriquée en simulant un **mouvement de caméra** dans la photo : une fenêtre de cadrage (1200 × 675 px de l'image source) se déplace lentement selon une trajectoire de Lissajous, avec un léger tremblement. Les visages se déplacent, entrent et sortent du champ. L'intérêt de ce montage est double : on connaît la position exacte de chaque visage à chaque image, et aucun être humain n'est filmé.

### 5.2 Vérité terrain

Le script `tools/make_demo_video.py` écrit, pour chaque image, la liste des visages visibles avec leur numéro d'origine et leur rectangle projeté. Un visage n'est retenu que si :

- au moins **65 %** de son rectangle est encore dans l'image (sinon sa position est mal définie) ;
- il mesure au moins **32 px** de côté dans la vidéo : seuil de sécurité, ici jamais atteint puisque tous les visages retenus font plus de 120 px.

On obtient **1094 apparitions de visage** sur les 300 images, soit environ 3,7 visages visibles par image. Tous mesurent entre 120 et 127 px de côté : la séquence est un plan serré, ce qui permet de tester le suivi sur des visages bien résolus.

> **Biais assumé.** La vérité terrain est dérivée des détections de YuNet sur la photo, et non d'une annotation humaine exhaustive. Elle est donc favorable à YuNet et ne permet pas de mesurer une « précision » absolue (on ne peut pas distinguer une fausse détection d'un vrai visage non annoté). En revanche, elle est fiable pour mesurer le **rappel** et la **stabilité des identifiants**, qui sont les deux questions du projet. Ce point est discuté en section 7.

**Une erreur de vérité terrain corrigée.** Une première version des références utilisait un seuil bas (0,45). Elle contenait un casque et des textures de camouflage pris pour des visages ; l'une de ces fausses références apparaissait 264 fois dans la séquence et faisait chuter artificiellement le rappel de YuNet à 77 %. Le seuil élevé (0,85) et le contrôle de la géométrie des points ont éliminé ces détections : les 11 références restantes ont été vérifiées visuellement. Cette anecdote illustre une règle simple : une vérité terrain doit être contrôlée avant de servir à conclure.

### 5.3 Indicateurs

Pour chaque image, chaque visage de référence est apparié à une piste si `IoU ≥ 0,3` (appariement glouton). On en déduit :

| Indicateur | Définition | Interprétation |
|---|---|---|
| **Rappel** | visages retrouvés / apparitions de référence | capacité à voir les visages |
| **Identifiant conservé** | 1 − changements d'identifiant / apparitions | stabilité globale des numéros |
| **Continuité moyenne** | moyenne, par visage, de la part des images où il porte son numéro majoritaire | qualité du suivi d'un visage donné |
| **Fragments par visage** | nombre moyen de numéros différents portés par un même visage | 1,0 = suivi parfait |
| **Temps par image** | moyenne du temps de traitement complet (détection + suivi + dessin) | coût de calcul |

Un « changement d'identifiant » est compté lorsqu'un visage de référence, déjà apparié, change de numéro de piste entre deux images consécutives.

### 5.4 Réglages et reproductibilité

Les deux détecteurs sont évalués avec les réglages par défaut : échelle 1,0, confiance 0,6 (YuNet), 5 voisins et 30 px minimum (Haar), suivi standard. Tout est reproduit par une commande :

```powershell
python tools/evaluate.py
```

qui écrit `figures/resultats.md`, `figures/benchmark.png` et `output/evaluation.json`. Les temps sont mesurés sur la machine de développement (Windows, processeur seul, sans GPU) ; ils varient de quelques millisecondes d'un passage à l'autre, mais l'ordre de grandeur reste stable (YuNet ≈ 29–35 ms, Haar ≈ 62–70 ms).

## 6. Résultats

### 6.1 Tableau comparatif

| Mesure | YuNet | Haar Cascade |
|---|---|---|
| Images évaluées | 300 | 300 |
| Apparitions de visage de référence | 1094 | 1094 |
| Visages retrouvés | 1091 | 221 |
| Visages non retrouvés | 3 | 873 |
| Changements d'identifiant | 0 | 0 |
| **Rappel** | **99,7 %** | 20,2 % |
| Identifiant conservé | 100,0 % | 100,0 % |
| Continuité moyenne | 100,0 % | 100,0 % |
| Fragments par visage | 1,00 | 1,00 |
| Détections par image | 4,01 | 1,30 |
| **Temps par image** | **29,0 ms** | 62,0 ms |
| Débit équivalent | ≈ 34 im/s | ≈ 16 im/s |

![Comparaison des détecteurs](figures/benchmark.png)

### 6.2 Analyse

**Détection.** YuNet retrouve 1091 des 1094 apparitions de visage (99,7 %) et ne manque que 3 images. Haar Cascade n'en retrouve que 221 (20,2 %), soit environ un visage sur cinq. L'écart n'est pas dû à la taille des visages — ils mesurent tous entre 120 et 127 px dans la vidéo — mais aux conditions : casques et lunettes qui masquent le haut du visage, ombres marquées, et seuil volontairement conservateur (5 voisins) qui élimine les détections hésitantes. YuNet, entraîné sur des visages de 10 à 300 px et sur des poses variées, résiste beaucoup mieux.

**Suivi.** Les deux méthodes conservent parfaitement l'identifiant : aucun changement sur 1091 visages suivis pour YuNet, aucun sur 221 pour Haar. La continuité moyenne et le nombre de fragments (1,0 dans les deux cas) confirment que, **lorsque le visage est détecté**, l'association IoU + vitesse fait son travail : les numéros restent stables, y compris lorsqu'un visage passe derrière un autre.

**Lecture importante.** La stabilité de Haar est obtenue sur un sous-ensemble facile : la cascade ne détecte que les visages les plus nets et les moins occultés, qui sont aussi les plus faciles à suivre. Il serait malhonnête d'en conclure que Haar « suit mieux » : il suit cinq fois moins de visages, donc il se trompe moins. YuNet détecte presque tout sans commettre un seul échange d'identifiant.

**Coût.** YuNet est environ deux fois plus rapide (29,0 ms contre 62,0 ms), malgré un réseau de neurones : la cascade Haar multiplie les passages à plusieurs échelles sur une image de 960 × 540, tandis que YuNet effectue une seule inférence. L'interface graphique ajoute la conversion et l'affichage de l'image, mais la séquence reste fluide sur la machine de test.

### 6.3 Erreurs typiques observées

- **Visages en bord de cadre** : les 3 seuls oublis de YuNet correspondent à des visages partiellement coupés par le bord de l'image.
- **Casques, lunettes et ombres** : ce sont les causes principales des échecs de Haar, qui rate quatre visages sur cinq même lorsqu'ils font 120 px.
- **Faux positifs** : rares avec le seuil 0,6 ; ils apparaissent surtout sur des textures très structurées (équipement, camouflage) lorsque l'on baisse les seuils.
- **Échanges d'identifiants** : aucun observé ici ; ils restent possibles quand deux visages se croisent et que l'un est momentanément manqué.

### 6.4 Sensibilité des réglages de Haar

Pour vérifier que les 20,2 % ne viennent pas d'un réglage trop strict, nous avons relancé l'évaluation en relâchant les paramètres de la cascade :

| Réglages | Rappel | Détections par image | Temps par image |
|---|---|---|---|
| 5 voisins, échelle 1,10 (défaut) | 20,2 % | 1,3 | 62 ms |
| 3 voisins, échelle 1,05 | 29,1 % | — | — |
| 2 voisins, échelle 1,05 | 35,3 % | 7,1 | 119 ms |

Relâcher les seuils fait gagner 15 points de rappel, mais multiplie les détections par cinq (7,1 par image, pour 3,7 visages réels) et double le temps de calcul. Les réglages par défaut restent donc le meilleur compromis : ils produisent peu de fausses détections, au prix d'un rappel faible. Ce résultat illustre la limite intrinsèque de la cascade frontale sur des visages casqués et ombragés.

### 6.5 Interface et démonstration

![Interface graphique](figures/interface.png)

L'interface permet de changer de source, de détecteur et de réglages sans ligne de commande, d'activer les traînées ou les points du visage, de faire une capture PNG et d'enregistrer la vidéo annotée. Un bouton **Démo** charge directement la séquence fournie, ce qui évite de chercher un fichier le jour de la soutenance. La case **Pleine résolution** désactive la réduction automatique pour les vidéos 4K. La barre d'état affiche en continu le nombre de visages, les identifiants créés, les FPS et le numéro d'image.

**Au-delà de la séquence de démonstration.** Le programme a aussi été essayé sur deux vidéos réelles fournies par l'équipe : une séquence 1080p à 30 im/s (foule, 57 visages) et une séquence 4K à 25 im/s. Avec la réduction automatique, le temps par image reste d'environ 76 à 79 ms (13 images/s) sur les deux, contre 167 ms en 1080p pleine résolution et 664 ms en 4K pleine résolution. Sur la vidéo 4K, les cinq visages principaux sont détectés dans les deux cas ; sur la vidéo 1080p très dense, la réduction à 1280 px fait perdre quelques visages de petite taille (49 au lieu de 57 sur une image), ce qui justifie l'option « pleine résolution » lorsque la précision prime sur la vitesse.

![Comparaison des détecteurs sur une image](figures/comparaison_detecteurs.png)

*À gauche YuNet, à droite Haar Cascade : YuNet retrouve les 11 visages de référence ; Haar n'en trouve que 6 et encadre par erreur une texture au bas de l'image.*

![Points du visage](figures/points_visage.png)

*Les cinq points fournis par YuNet (yeux, nez, coins de la bouche) permettent de vérifier que le réseau a bien compris l'orientation du visage.*

![Suivi en action](figures/suivi_en_action.png)

*Suivi sur la séquence de démonstration : rectangles, numéros et traînées. Les visages entrés depuis le bord du cadre ne sont détectés qu'une fois suffisamment visibles, et les profils marqués restent difficiles.*

## 7. Discussion

**Ce que les chiffres disent.** Le rappel mesure la qualité de la détection ; la continuité mesure la qualité de l'association. Les résultats montrent que notre suivi est irréprochable sur cette séquence (100 % de continuité, aucun échange d'identifiant) et que le facteur limitant est la détection de Haar. C'est un résultat classique en *tracking-by-detection* : améliorer le détecteur améliore immédiatement le suivi.

**Ce que les chiffres ne disent pas.** La vérité terrain étant dérivée de YuNet, le rappel de YuNet est mécaniquement favorable : les visages de référence sont ceux qu'il détecte avec une confiance élevée sur la photo. Le chiffre de 99,7 % doit donc se lire comme « YuNet retrouve les visages qu'il a lui-même identifiés », et non comme une mesure absolue. Haar, en revanche, est évalué sur les mêmes références sans aucun avantage. Une annotation manuelle image par image reste la seule façon d'obtenir une précision absolue ; un travail futur consisterait à annoter 30 images à la main et à comparer les deux mesures.

**Généralisation.** La séquence est synthétique et rapprochée : visages de 120 px, pas de flou de mouvement, pas de variation d'éclairage, pas de compression agressive. Sur une vraie vidéo de foule, avec des visages de 30 à 60 px, les performances seraient plus basses pour les deux détecteurs. Le programme accepte cependant n'importe quelle vidéo via `--source`, ce qui permet de refaire les mesures sur des séquences filmées par le groupe.

## 8. Limites

1. **Pas de reconnaissance faciale** : les numéros sont temporaires et ne permettent pas d'identifier une personne.
2. **Domaine testé restreint** : la séquence ne contient que des visages de 120 px environ ; les visages petits d'une foule ne sont pas couverts par la mesure.
3. **Occultations longues** : au-delà de 20 images sans détection, l'identifiant est perdu.
4. **Croisements** : deux visages qui se croisent peuvent échanger leurs numéros, surtout si l'un est manqué.
5. **Suivi purement géométrique** : aucune apparence n'est mémorisée ; un objet autre qu'un visage pourrait être suivi si le détecteur le proposait.
6. **Séquence de démonstration synthétique** : elle ne remplace pas un essai sur une vraie vidéo.
7. **Mesures dépendantes de la machine** : les temps sont indicatifs, pas absolus.
8. **Vidéos très définies** : la réduction automatique à 1280 px accélère fortement la 4K mais peut manquer les visages de moins de 36 px dans l'image d'origine (environ 24 px après réduction) ; il faut alors désactiver la réduction, au prix d'un traitement plus lent.

## 9. Améliorations possibles

- **Détection** : seuil adaptatif selon la taille des visages, ou modèle YuNet quantifié int8 pour gagner en vitesse.
- **Suivi** : filtre de Kalman et algorithme hongrois (SORT), ou ajout d'un descripteur d'apparence léger pour distinguer deux visages qui se croisent.
- **Mesures** : annotation manuelle d'un sous-ensemble pour calculer une précision réelle, et courbes rappel/précision en faisant varier le seuil.
- **Interface** : affichage de la courbe des mesures en direct, export d'un rapport depuis l'interface.
- **Robustesse** : détection multi-échelles pour les très petits visages, suivi des visages sortis puis rentrés dans le cadre.

## 10. Conclusion

Le projet met en œuvre une chaîne complète de vision artificielle : acquisition, détection, suivi, annotation et mesure. La comparaison entre un détecteur classique (Haar Cascade) et un détecteur neuronal léger (YuNet) illustre concrètement l'apport de l'apprentissage profond : **près de 80 points de rappel d'écart (99,7 % contre 20,2 %) pour un temps de calcul deux fois plus court** sur notre séquence. Le suivi géométrique, volontairement simple, conserve l'identifiant de tous les visages détectés.

Le programme est utilisable aussi bien par une interface graphique que par ligne de commande, et les résultats sont reproductibles par une commande unique. Il est vérifié par une suite de tests automatisés (`python -m unittest discover -s tests -v`), gère les chemins accentués et les vidéos 4K, et peut être distribué sous forme d'exécutable autonome pour les PC sans Python (voir `DEPLOIEMENT.md`). Les limites — petits visages, occultations, absence de reconnaissance — sont clairement identifiées et ouvrent des pistes d'amélioration réalistes.

## 11. Plan de la présentation orale (≈ 7 minutes)

1. **Sujet et problématique** (30 s) — détecter n'est pas suivre.
2. **Deux approches de détection** (1 min 30) — Viola-Jones vs YuNet, avec le schéma de la cascade et l'idée du réseau.
3. **Suivi par association** (1 min) — IoU, distance, vitesse, cycle de vie ; montrer l'image `suivi_en_action.png`.
4. **Démonstration live** (1 min 30) — interface, changement de détecteur, traînées, capture.
5. **Résultats mesurés** (1 min) — tableau et graphique, expliquer le rappel et la continuité.
6. **Limites et améliorations** (1 min) — petits visages, croisements, annotation manuelle.
7. **Conclusion** (30 s).

## 12. Questions probables du jury

**Le programme reconnaît-il les personnes ?** Non. Les identifiants sont temporaires, propres à la vidéo, et aucune comparaison avec une base de données n'est effectuée.

**Pourquoi Haar Cascade échoue-t-il autant ?** Les visages font pourtant 120 px, mais ils sont casqués, souvent ombrés et parfois porteurs de lunettes ; la cascade frontale, entraînée sur des visages dégagés et bien contrastés, rate quatre visages sur cinq. Relâcher ses seuils fait monter le rappel à 35 %, mais multiplie les fausses détections par cinq.

**Pourquoi l'identifiant change-t-il parfois ?** Si le visage n'est pas détecté pendant plus de 20 images, la piste est oubliée et un nouveau numéro est créé. Deux visages qui se croisent peuvent aussi être appariés au mauvais rectangle.

**Comment mesurez-vous la qualité ?** Par le rappel (visages retrouvés), la continuité (part des images où le visage garde son numéro majoritaire) et le nombre de fragments par visage. La précision absolue n'est pas mesurable avec notre vérité terrain, ce que nous assumons.

**Pourquoi ne pas utiliser un modèle plus gros ?** Le cahier des charges impose un traitement en temps réel sur processeur. YuNet offre le meilleur compromis vitesse/précision parmi les modèles légers disponibles dans OpenCV.

**Comment améliorer le suivi ?** Remplacer l'appariement glouton par l'algorithme hongrois avec un filtre de Kalman, et ajouter un descripteur d'apparence pour les croisements.

## 13. Annexes

### 13.1 Commandes essentielles

```powershell
# Installation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/fetch_models.py

# Démonstration
python main.py
python main.py --gui --source assets/demo_sequence.mp4

# Mesures
python tools/evaluate.py
python tools/capture_figures.py

# Tests et vérification des modèles
python -m unittest discover -s tests -v
python tools/fetch_models.py --check

# Exécutable autonome (Windows ; bash tools/build_exe.sh sous macOS/Linux)
powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1

# Essai sur sa propre vidéo
python main.py --source ma_video.mp4 --output output/resultat.mp4 `
               --csv output/pistes.csv --json output/synthese.json

# Vidéo 4K en pleine résolution (plus lent, visages plus petits conservés)
python main.py --source ma_video_4k.mp4 --max-side 0 --no-display
```

### 13.2 Répartition du travail

| Membre | Contribution principale | Passage à l'oral |
|---|---|---|
| 1 | Recherche, détection (Haar, YuNet) | Principe des deux détecteurs |
| 2 | Programmation, suivi, interface | Association et cycle de vie des pistes |
| 3 | Séquence de démonstration, mesures, figures | Résultats, limites, démonstration |

Tous les membres savent lancer le programme, expliquer le schéma général et interpréter le tableau de résultats.

### 13.3 Fichiers produits

| Fichier | Contenu |
|---|---|
| `figures/resultats.md` | Tableau comparatif généré automatiquement |
| `figures/benchmark.png` | Graphique rappel / continuité / temps |
| `figures/comparaison_detecteurs.png` | YuNet et Haar sur la même image |
| `figures/points_visage.png` | Les cinq points du visage |
| `figures/suivi_en_action.png` | Suivi sur la séquence de démonstration |
| `figures/interface.png` | Capture de l'interface graphique |
| `output/evaluation.json` | Résultats bruts de l'évaluation |
| `DEPLOIEMENT.md` | Installation, portabilité, fabrication de l'exécutable |
| `tests/` | 54 tests automatisés (`unittest`) |

# Résultats mesurés

Séquence : `demo_sequence.mp4` — 300 images, 1094 apparitions de visage de référence.

**Méthode.** Les visages de la séquence sont ceux de la photo source : leur identité est donc connue, ce qui permet de compter les changements de numéro. Les références ont été retenues à confiance élevée (≥ 0,85) avec un contrôle de la géométrie des points, puis vérifiées visuellement : la vérité terrain ne contient que des visages nets, mesurant ici 120 à 127 px. On ne mesure donc pas de « précision » (impossible de distinguer une fausse détection d'un vrai visage non annoté), mais trois indicateurs fiables :

- **Rappel** : part des visages de référence effectivement suivis.
- **Identifiant conservé** : part des apparitions où le visage garde le même numéro (1 − changements d'identifiant ÷ apparitions).
- **Continuité moyenne** : pour chaque visage, part des images où il porte son numéro majoritaire.


## Tableau comparatif

| Mesure | YuNet | Haar Cascade |
|---|---|---|
| Images évaluées | 300 | 300 |
| Visages de référence (cumul) | 1094 | 1094 |
| Visages retrouvés | 1091 | 221 |
| Visages non retrouvés | 3 | 873 |
| Changements d'identifiant | 0 | 0 |
| Rappel | 99,7 % | 20,2 % |
| Identifiant conservé | 100,0 % | 100,0 % |
| Continuité moyenne | 100,0 % | 100,0 % |
| Fragments par visage | 1,0 | 1,0 |
| Détections par image | 4,01 | 1,3 |
| Temps par image (ms) | 29,0 ms | 62,0 ms |

![Comparaison des détecteurs](benchmark.png)

_Figure produite automatiquement par `tools/evaluate.py`._


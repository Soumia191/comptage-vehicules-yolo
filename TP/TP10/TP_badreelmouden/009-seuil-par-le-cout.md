# ADR 009 : le seuil d'alerte choisi par le coût

Date : 30/12/2026 · Auteurs : (noms à compléter)

## Contexte
L'atelier a trop de pannes imprévues. Le modèle rend une probabilité ; il faut décider à partir de quelle valeur
on envoie une alerte. Jusqu'ici le seuil était 0,3, choisi à l'œil (ADR 004), sans tenir compte du prix des erreurs.
Coûts retenus : une panne ratée coûte 10 000 DH, une fausse alerte 1 500 DH.

## Options étudiées
Mesures sur les 1 000 relevés du jeu de test (136 pannes), avec `python -m maintai.evaluation`.

| Option | Seuil | Rappel | Précision | Fausses alertes | Pannes ratées | Coût (DH) |
|---|---|---|---|---|---|---|
| 1. Garder l'ancien seuil | 0,30 | 0,750 | 0,622 | 62 | 34 | 433 000 |
| 2. Le meilleur F1 (0,683) | 0,35 | 0,721 | 0,649 | 53 | 38 | 459 500 |
| 3. Le moins cher | 0,15 | 0,875 | 0,500 | 119 | 17 | 348 500 |

1. Seuil 0,30 : rien à changer et peu d'alertes, mais une panne sur quatre est ratée.
2. Seuil 0,35 : le meilleur équilibre rappel / précision, mais le F1 compte les deux erreurs comme si elles
   coûtaient pareil. Ici une panne ratée coûte presque 7 fois plus.
3. Seuil 0,15 : le coût le plus bas, mais une alerte sur deux est fausse.

## Décision
Seuil 0,15. C'est le moins cher des 19 seuils testés (de 0,05 à 0,95), et il est proche du seuil théorique :
1 500 / (1 500 + 10 000) = 0,13. Il devient la valeur par défaut de `MAINTAI_THRESHOLD` dans `maintai/config.py`.

## Conséquences
- Pour 1 000 relevés, l'atelier reçoit 238 alertes au lieu de 164.
- Les pannes ratées passent de 34 à 17, et le coût baisse de 84 500 DH.
- 119 alertes sur 238 sont fausses : il faut prévenir les équipes, sinon elles risquent de ne plus regarder les alertes.
- Le seuil dépend des deux coûts. Si l'atelier les change, relancer `python -m maintai.evaluation` avec
  `--cout-panne` et `--cout-alerte`, puis réentraîner.
- Le seuil 0,10 coûte seulement 6 000 DH de plus : l'écart est petit, donc à revérifier avec de nouvelles données.
- Le seuil est choisi et mesuré sur le même jeu de test. Vérification faite : en validation croisée sur les 4 000 relevés
  d'entraînement (5 découpages différents), le moins cher est encore 0,15, avec environ 340 000 DH pour 1 000 relevés.

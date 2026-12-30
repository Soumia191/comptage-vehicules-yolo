# Seuils choisis par le coût (jeu de test)

Pas : 1 image sur 2. Coût : 1 par véhicule manqué ou en trop, 5 par fausse alerte de feu rouge, 1 par infraction manquée.

| conf | manqués | en trop | fausses alertes | alertes manquées | coût | WAPE | F1 | img/s | run MLflow |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0 | 0 | 0 | 0 | 0 | 0.0% | 100.0% | 14.6 | 792d66d6 |
| 0.10 | 0 | 0 | 0 | 0 | 0 | 0.0% | 100.0% | 15.1 | b45e87c3 |
| 0.25 | 0 | 0 | 0 | 1 | 1 | 0.0% | 100.0% | 14.6 | fac56065 |
| 0.40 | 0 | 0 | 0 | 1 | 1 | 0.0% | 100.0% | 14.5 | 643d1675 |
| 0.55 | 0 | 0 | 0 | 1 | 1 | 0.0% | 100.0% | 17.1 | d7f818b1 |

Seuil de confiance retenu : **0.10**

Délai après le rouge (coût = 5 × fausse alerte + 1 × infraction manquée) :

| délai (s) | alertes | vraies | fausses | manquées | coût |
|---|---|---|---|---|---|
| 0.0 | 2 | 2 | 0 | 0 | 0 |
| 0.25 | 2 | 2 | 0 | 0 | 0 |
| 0.5 | 2 | 2 | 0 | 0 | 0 |
| 0.75 | 2 | 2 | 0 | 0 | 0 |
| 1.0 | 2 | 2 | 0 | 0 | 0 |
| 1.5 | 2 | 2 | 0 | 0 | 0 |

Délai retenu : **0.5 s** (tous les délais coûtent pareil sur ce jeu de test : valeur actuelle conservée)
Temps depuis le rouge des franchissements détectés : [2.24, 15.95]

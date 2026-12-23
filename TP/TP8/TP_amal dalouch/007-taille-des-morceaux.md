# ADR 007 — Choix de la taille des morceaux

## Contexte

Dans le cadre du TP8, nous avons intégré une recherche sémantique dans MaintAI afin de retrouver les passages pertinents des documents de maintenance. La taille des morceaux influence la qualité du contexte et les performances de la recherche.

## Options étudiées

- Option 1 : morceaux de 30 mots avec un chevauchement de 6 mots.
- Option 2 : morceaux de 150 mots avec un chevauchement de 30 mots.

## Résultats expérimentaux

| Configuration | Hit@1 | Hit@3 |
|---|---:|---:|
| 30 mots | 60 % | 66,67 % |
| 150 mots | 66,67 % | 86,67 % |

## Décision

Nous retenons une taille de 150 mots et un chevauchement de 30 mots.

Cette configuration permet de retrouver les passages attendus pour 13 questions sur 15 parmi les trois premiers résultats, contre 10 sur 15 pour les petits morceaux.

## Conséquences

Cette configuration conserve davantage de contexte et améliore les performances observées. Elle génère 22 morceaux représentés par des vecteurs de 1024 dimensions, avec un temps d'indexation de 46 secondes.

Cependant, deux questions restent sans résultat pertinent dans le Top 3. Des expérimentations supplémentaires pourraient améliorer la recherche.
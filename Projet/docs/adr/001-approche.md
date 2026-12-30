# ADR 001 : YOLO pré-entraîné + ByteTrack + règles géométriques

- **Statut** : acceptée
- **Date** : 2026-11

## Contexte
L'ingénieur trafic règle un plan de feux à partir de comptages par sens et par tranche de 15 minutes.
Il faut compter sans doublon, mesurer la vitesse et signaler les franchissements au feu rouge, sur
processeur, avec une vidéo de caméra fixe. Une erreur de comptage coûte autant dans les deux sens
(trop ou pas assez de vert) ; une fausse alerte de feu rouge accuse un conducteur innocent.

## Options étudiées
| Option | Gain | Perte |
|---|---|---|
| Soustraction de fond MOG2 + règles | rapide, sans données | véhicules proches fusionnés, véhicules arrêtés perdus, pas de classe |
| **YOLO pré-entraîné COCO + ByteTrack + règles** | 4 classes de véhicules sans annotation, identité stable, règles vérifiables | modèle de 5 Mo à livrer, débit limité sur CPU |
| Fine-tuning sur nos images | adapte aux véhicules locaux (triporteurs) | annotation coûteuse, risque de fuite de données |
| LLM ou modèle vision-langage | décrit une scène | trop lent pour 25 img/s, ne compte pas de façon fiable |

## Décision
YOLO pré-entraîné (YOLO26n par défaut) + ByteTrack + lignes virtuelles orientées. MOG2 reste la
baseline ; le fine-tuning est une extension retenue seulement s'il améliore le WAPE sur le même jeu
de test. Le LLM est réservé à l'assistant (ADR 007 et 008).

## Conséquences
Sur le jeu de test : 15 franchissements sur 15, WAPE 0 %, contre 33,3 % pour MOG2. Le débit (10,5 img/s
sur toutes les images) impose de traiter une image sur deux (26,7 img/s, sans perte). Le fine-tuning
préparé n'a pas été retenu (WAPE par classe 63,6 %, ADR 004).

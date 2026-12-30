# ADR 004 : choix du modèle de détection

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
Quatre systèmes comparés sur le même jeu de test (2 vidéos, 81,6 s, 15 franchissements, 2 infractions ;
`annotations/manifest.csv`), avec le même critère d'acceptation. Empreinte des annotations de test
(`data_md5` de `gt_counts_test.csv`, `gt_violations_test.csv`, `manifest.csv`) : `b6803d32`.

## Mesures (carrefour de test, toutes les images ; rapport, tableau 8.3)
| | MOG2 | YOLO26n | YOLO26s | YOLO26n fine-tuné |
|---|---|---|---|---|
| Franchissements prédits / réels | 16 / 11 | 11 / 11 | 11 / 11 | 12 / 11 |
| WAPE | 45,5 % | **0 %** | 0 % | 9,1 % |
| Infraction (réelle : 1) | 1 + 1 fausse | **1** | manquée | 1 + 1 fausse |
| Débit (img/s, CPU) | 55 | 14,1 | 6,0 | 14,0 |

Robustesse sur 10 conditions simulées : 17,3 % d'erreur globale pour YOLO26n, 58,2 % pour MOG2,
40,9 % pour le fine-tuné. Le fine-tuné a un bon mAP50 de validation (0,925) mais un WAPE par classe de
63,6 % : fuite de données entre images voisines, annotations non corrigées, peu de diversité.

## Décision
**YOLO26n pré-entraîné**, une image sur deux. YOLO26s reste conseillé par la scène du parking (vue de
haut, petits véhicules). Le modèle fine-tuné n'est pas retenu.

## Conséquences
On accepte de ne pas reconnaître les triporteurs (absents de COCO). Les runs MLflow de
`scripts/seuils.py` (un par seuil de confiance, ADR 009) gardent paramètres, métriques et `data_md5`
de chaque essai : `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

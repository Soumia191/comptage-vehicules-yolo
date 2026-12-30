# Rapport d'évaluation — comptage de véhicules

- Méthode : `yolo:yolo26n, yolo:yolo26s`
- Vidéos évaluées : 2 (demo_carrefour_feu, demo_parking)
- Franchissements : 15 prédits / 15 réels (tranches de 15 min, tolérance ±1.0 s)

## Critère d'acceptation

| Critère | Valeur | Condition | Résultat |
|---|---|---|---|
| WAPE comptage (jour) | 0.0% | <= 0.1 | ✅ |
| WAPE pire direction (jour) | 0.0% | <= 0.1 | ✅ |
| F1 des franchissements | 100.0% | >= 0.9 | ✅ |
| Gain vs baseline (WAPE baseline / WAPE système) | ∞ | >= 2.0 | ✅ |
| Images/s de traitement | 10.485 | >= 25.0 | ❌ |
| Précision alertes feu rouge | 100.0% | >= 0.9 | ✅ |
| Rappel alertes feu rouge | 100.0% | >= 0.7 | ✅ |

**Verdict : NON ACCEPTÉ**

## Système

- WAPE global : **0.0%**
- F1 franchissements : 100.0% (précision 100.0%, rappel 100.0%, VP=15, FP=0, FN=0)
- Images/s de traitement : 10.485 (vidéo : 21.235 img/s)

| Ligne | Sens | Prédit | Réel | WAPE |
|---|---|---|---|---|
| L1 | descendant | 2 | 2 | 0.0% |
| L1 | montant | 2 | 2 | 0.0% |
| L1_approche | approche | 7 | 7 | 0.0% |
| L2_depart | depart | 4 | 4 | 0.0% |

- Condition **jour** : WAPE 0.0%, F1 100.0%
- Alertes `feu_rouge` : précision 100.0%, rappel 100.0% (VP=2, FP=0, FN=0)

## Baseline

- WAPE global : **33.3%**
- F1 franchissements : 80.0% (précision 70.0%, rappel 93.3%, VP=14, FP=6, FN=1)
- Images/s de traitement : 59.148 (vidéo : 21.235 img/s)

| Ligne | Sens | Prédit | Réel | WAPE |
|---|---|---|---|---|
| L1 | descendant | 2 | 2 | 0.0% |
| L1 | montant | 2 | 2 | 0.0% |
| L1_approche | approche | 10 | 7 | 42.9% |
| L1_approche | depart | 1 | 0 | n/d |
| L2_depart | approche | 1 | 0 | n/d |
| L2_depart | depart | 4 | 4 | 0.0% |

- Condition **jour** : WAPE 33.3%, F1 80.0%
- Alertes `feu_rouge` : précision 66.7%, rappel 100.0% (VP=2, FP=1, FN=0)

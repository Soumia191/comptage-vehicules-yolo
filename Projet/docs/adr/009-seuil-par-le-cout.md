# ADR 009 : seuils choisis par le coût des erreurs

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
Deux réglages décident de ce que voit l'agent de circulation : le seuil de confiance du détecteur
(`model.conf`) et le délai toléré après le passage au rouge (`violations.red_light.grace_s`). Les deux
erreurs n'ont pas le même prix : une fausse alerte de feu rouge peut viser un conducteur innocent,
une infraction manquée est seulement une alerte en moins. Un véhicule compté en trop ou manqué fausse
un peu la statistique.

## Coûts retenus
| Erreur | Coût |
|---|---|
| Véhicule manqué ou en trop | 1 |
| Infraction manquée | 1 |
| Fausse alerte de feu rouge | 5 |

## Mesures
`python scripts/seuils.py` (jeu de test : 2 vidéos, 15 franchissements, 2 infractions, une image sur
deux ; `data_md5` = `88bf00c8`, annotations et vidéos). Un run MLflow par seuil ; résultats complets
dans `reports/seuils/seuils.md`.

| conf | erreurs de comptage | fausses alertes | infractions manquées | coût | img/s | run MLflow |
|---|---|---|---|---|---|---|
| 0,05 | 0 | 0 | 0 | 0 | 14,6 | 792d66d6 |
| **0,10** | 0 | 0 | 0 | **0** | 15,1 | b45e87c3 |
| 0,25 | 0 | 0 | 1 | 1 | 14,6 | fac56065 |
| 0,40 | 0 | 0 | 1 | 1 | 14,5 | 643d1675 |
| 0,55 | 0 | 0 | 1 | 1 | 17,1 | d7f818b1 |

À partir de 0,25, l'infraction du carrefour n'est plus détectée (aucune alerte sur cette vidéo).

Délai après le rouge (seuil 0,10) : de 0 à 1,5 s, les 2 alertes sont vraies et aucune n'est manquée
(coût 0 partout). Les franchissements réels arrivent 2,2 s et 16 s après le rouge.

## Décision
- **conf = 0,10** : coût nul, et à égalité avec 0,05 on prend le seuil le plus haut (moins de
  détections parasites hors du jeu de test).
- **grace_s = 0,5 s** conservé : le jeu de test ne départage pas les délais. Changer la valeur
  maintenant reviendrait à la régler sur le test. 0,5 s couvre le jaune très court et l'imprécision
  du suivi.

## Conséquences
Le jeu de test est petit (2 infractions) : ces seuils sont à revoir dès que de nouvelles vidéos
annotées arrivent. Il suffit de relancer `scripts/seuils.py`, qui écrit un nouveau run par essai.

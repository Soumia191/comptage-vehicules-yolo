# Compte rendu — TP10 : MaintAI 1.0, évaluation, interprétation et livraison

**Étudiante : Soumia Abbassi**  
**Établissement : EMSI — 5e année IA & Data Science, Groupe 1**  
**Date : 30 décembre 2026**  
**Sujet : Choix du seuil par le coût, explication des alertes, qualité et traçabilité**

> **Périmètre de validation :** les tableaux chiffrés ci-dessous sont des résultats de comparaison disponibles pour ce TP. Ils sont présentés à titre de référence et n'ont pas été reproduits dans cette livraison. Les scripts Python sont fournis, mais aucune validation CI ou exécution complète du projet n'est affirmée.

## 1. Mise en place

Le TP10 prolonge MaintAI, assistant de maintenance prédictive. Il vise à expliquer les décisions d'un modèle de classification binaire et à choisir un seuil d'alerte pertinent pour l'atelier.

**Fichiers préparés** : `evaluation.py`, `explain.py`, `009-seuil-par-le-cout.md` et ce compte rendu. Les scripts sont destinés à être intégrés respectivement à `maintai/evaluation.py` et `maintai/explain.py` dans le starter MaintAI.

**État des vérifications locales :** pas de sortie `pytest` mesurée pour Soumia ; valeur initiale **non vérifiée**. Le compte rendu de référence indique `27 failed, 106 passed` avant modifications, puis `133 passed`, sans preuve d'une exécution sur cette livraison.

## 2. Sprint 1 — Mesurer et choisir le seuil selon le coût

### Hypothèse avant exécution

Une panne ratée coûte **10 000 DH**, contre **1 500 DH** pour une fausse alerte. On prévoit donc un seuil **inférieur à 0,30** : il faut accepter davantage de fausses alertes pour réduire les pannes non détectées.

### Implémentation

Le module `evaluation.py` définit : `matrice_confusion`, `metriques`, `cout`, `balayer`, `meilleur_seuil` et `seuil_theorique`. Il compare 19 seuils de 0,05 à 0,95, calcule VP/FP/FN/VN, rappel, précision, F1 et coût, puis sauvegarde les résultats au format JSON.

**Formules** :

- Rappel = VP / (VP + FN).
- Précision = VP / (VP + FP).
- F1 = 2 × précision × rappel / (précision + rappel).
- Coût = 10 000 × FN + 1 500 × FP.
- Seuil théorique (probabilités calibrées) = 1 500 / 11 500 ≈ **0,1304**.

### Comparatif des seuils (résultats de référence non reproduits localement)

| Critère | Seuil historique | Meilleur F1 | Coût minimal de référence |
|---|---:|---:|---:|
| Seuil | 0,30 | 0,35 | 0,15 |
| VP | 102 | 98 | 119 |
| FP | 62 | 53 | 119 |
| FN | 34 | 38 | 17 |
| VN | 802 | 811 | 745 |
| Rappel | 0,750 | 0,721 | 0,875 |
| Précision | 0,622 | 0,649 | 0,500 |
| F1 | 0,680 | 0,683 | 0,636 |
| Coût (DH / 1 000) | 433 000 | 459 500 | 348 500 |

Dans cet exemple, passer de 0,30 à 0,15 réduit le coût théorique de **84 500 DH** et les FN de **34 à 17**, tout en augmentant les alertes de **164 à 238**. Le seuil maximisant le F1 n'est pas nécessairement celui qui minimise les coûts métiers.

**Reproductibilité :** exécuter `python -m maintai.evaluation` après entraînement du modèle ; joindre la sortie réelle avant d'affirmer que ces chiffres sont ceux de Soumia.

## 3. Sprint 2 — Expliquer le modèle

### Approche

MaintAI utilise, dans l'exemple, une régression logistique sur des variables standardisées. Chaque variable contribue au **logit** par `coefficient × valeur standardisée`. La somme des contributions et de l'interception fournit le logit ; la fonction sigmoïde fournit la probabilité de panne.

Le module `explain.py` calcule :

1. **Importance globale** à partir des coefficients standardisés.
2. **Importance par permutation** selon la baisse de l'average precision.
3. **Contributions locales** pour un relevé donné.

### Exemple d'explication (résultats de référence non reproduits localement)

| Variable | Coefficient | Importance par permutation | Contribution pour le relevé exemple |
|---|---:|---:|---:|
| Vibration | 2,164 | 0,519 | +3,125 |
| Température | 1,370 | 0,171 | +1,733 |
| Charge | 1,248 | 0,162 | +1,313 |
| Heures de fonctionnement | 0,718 | 0,055 | +0,619 |

Pour un relevé de 72,5 °C, 6,1 mm/s, 85 % de charge et 15 000 h, la référence annonce un logit de **3,062** et une probabilité de **0,9553**. La vibration serait la variable dominante. Le calcul exact dépend du modèle entraîné et ne doit pas être transposé tel quel à une forêt aléatoire.

### API `/v1/explain`

L'API visée reçoit les quatre valeurs du relevé et renvoie `base`, `contributions` et `probabilite`. La route doit vérifier que le modèle est chargé et retourner un HTTP 503 sinon. **La route d'API n'est pas incluse dans les quatre fichiers documentaires : intégration et test HTTP restent nécessaires** si le sujet impose une application fonctionnelle complète.

**Phrase proposée au chef d'équipe** : « La vibration influence fortement le score de risque de cette machine ; il faut vérifier ce paramètre avant toute décision de maintenance, avec validation humaine. »

## 4. Sprint 3 — Tests de comportement et qualité

Trois comportements métier essentiels à tester :

- À situation identique, une augmentation de température, vibration, charge ou heures ne doit pas faire **baisser** le score de panne.
- L'ordre des champs d'un relevé ne doit pas modifier la probabilité prédite.
- Une machine très usée doit dépasser le seuil d'alerte retenu.

La classification des tests comprend : données, modèle, API, client/UI, RAG/LLM et livraison. La fiche de modèle doit préciser objectif, métriques, données, limites, risques, décision humaine et suivi de dérive.

**Résultat des tests pour Soumia : non exécutés / non vérifiés.** Les quatre livrables reproduisent la structure de référence mais ne constituent pas, à eux seuls, une implémentation complète de l'API ni un projet validé à 133 tests.

## 5. ADR 009 — Seuil par le coût

L'ADR `009-seuil-par-le-cout.md` formalise l'hypothèse de coûts, le balayage des seuils et la décision proposée. Le seuil 0,15 apparaît dans les **résultats de référence**, pas comme une validation personnelle. L'adoption doit dépendre des résultats reproductibles et du coût réel de l'atelier.

## 6. Questions de compréhension

**1. Une exactitude égale à celle du classifieur « jamais de panne » rend-elle le modèle inutile ?**  
Non. Avec des classes déséquilibrées, l'exactitude masque les pannes manquées. Il faut comparer rappel, précision, faux négatifs et coûts.

**2. Pourquoi ne pas choisir automatiquement 0,50 ?**  
Car les erreurs n'ont pas le même prix. Dans la référence fournie, 0,50 conduit à 58 FN et 622 000 DH de coût, contre 17 FN et 348 500 DH au seuil 0,15.

**3. Pourquoi les contributions linéaires ne s'appliquent-elles pas directement à une forêt aléatoire ?**  
La forêt combine des arbres et des interactions non linéaires, sans coefficient linéaire unique par variable ; une méthode adaptée, comme TreeSHAP, est nécessaire.

**4. Que faire si un test de comportement échoue après réentraînement ?**  
Bloquer la promotion du modèle, vérifier les données, unités, labels, prétraitements et splits, puis reproduire l'anomalie avant livraison.

## 7. Rendu Git

- **Dossier étudiant :** `TP/TP10/TP10-Soumia-Abbassi/`.
- **Branche suggérée :** `tp10-soumia`.
- **Pull request :** à créer ; ne pas affirmer sa fusion avant confirmation.
- **CI :** non vérifiée.
- **Tag suggéré :** `tp10-soumia` après fusion ; ne pas remplacer le tag collectif `tp10` préexistant.
- **Image GHCR / version `v1.0.0` :** non publiée par cette livraison.

## 8. Limites et points restant à vérifier

La source ZIP fournie demande un mot de passe. Les versions exactes des packages, l'intégration de l'API, les tests, le seuil obtenu par le modèle de Soumia et l'état de GitHub Actions ne sont donc pas vérifiés. Une validation locale reste nécessaire avant de présenter le travail comme une livraison logicielle complète.

**Conclusion :** les quatre livrables rédigés fournissent la structure et les implémentations d'évaluation et d'explication du TP10 au nom de Soumia Abbassi ; l'exécution réelle et l'intégration à MaintAI sont explicitement distinguées des résultats de référence.

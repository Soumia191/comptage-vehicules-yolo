# ADR 009 — Choisir le seuil d'alerte selon le coût métier

**Auteur :** Soumia Abbassi  
**Projet :** MaintAI — TP10  
**Statut :** proposition documentée ; validation expérimentale locale requise  
**Date :** 30 décembre 2026

## Contexte

Le classifieur de maintenance prédit une probabilité de panne. Le seuil historique est de **0,30**. Les erreurs n'ont pas le même impact : une panne non signalée (FN) peut immobiliser l'atelier ; une fausse alerte (FP) mobilise inutilement un technicien.

## Hypothèses de coût

- Panne ratée (FN) : **10 000 DH**.
- Fausse alerte (FP) : **1 500 DH**.
- Coût d'une décision : `10 000 × FN + 1 500 × FP`.
- Les coûts sont des hypothèses pédagogiques du TP, à confirmer avec le métier avant utilisation réelle.

## Options

1. **Seuil 0,30** : réglage initial, aucun arbitrage économique explicite.
2. **Seuil maximisant le F1** : équilibrage mathématique, sans intégrer les coûts différents.
3. **Seuil minimisant le coût** sur une grille de 0,05 à 0,95, mesuré sur le jeu de test.

## Décision proposée

Privilégier l'option 3, sous réserve de reproduire l'évaluation dans l'environnement Soumia.

Le seuil théorique, **si les probabilités sont calibrées**, est :

`1500 / (10000 + 1500) = 0,1304`.

Dans **le compte rendu de référence de Badre**, le balayage donne **0,15**, avec 17 FN et 119 FP pour 1 000 relevés ; le coût est **348 500 DH**, contre 433 000 DH au seuil de 0,30. **Ces mesures ne sont pas revendiquées comme des exécutions personnelles de Soumia.**

## Conséquences attendues

Un seuil plus bas détecte davantage de pannes, mais augmente les alertes. Dans l'exemple de référence, le nombre d'alertes passe de 164 à 238 (+74), tandis que les pannes ratées passent de 34 à 17 (−17). La diminution estimée du coût est de **84 500 DH pour 1 000 relevés**.

## Risques et garde-fous

- **Calibration :** le seuil théorique n'est valable qu'avec des probabilités fiables.
- **Fuite de données / surajustement :** choisir un seuil sur le test final biaise son estimation ; préférer validation/cross-validation pour choisir puis jeu de test séparé pour confirmer.
- **Évolution des coûts :** réévaluer si le coût des pannes ou des alertes change.
- **Sécurité opérationnelle :** conserver une validation humaine avant intervention sur machine.
- **Traçabilité :** conserver les coûts, le modèle, le split, les métriques et les tests avec la version livrée.

## Vérification et adoption

Exécuter `python -m maintai.evaluation` dans l'environnement MaintAI, inspecter `models/evaluation.json` et vérifier les tests de comportement. N'activer un nouveau seuil qu'après validation des résultats et autorisation dans le projet.

# ADR 006 : intégration continue, déploiement, retour arrière, surveillance

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
Trois garanties demandées : le code de `main` passe toujours les tests ; la version en service est une
version testée qu'on peut remplacer par la précédente en une minute ; on voit quand les images reçues
ne ressemblent plus à celles du jeu de test.

## Décisions
1. **CI** (`.github/workflows/projet.yml`, à la racine du dépôt du groupe) : à chaque push sur `main` et
   à chaque pull request, une machine neuve installe le projet, lance `ruff check .` et `pytest`. On ne
   fusionne pas une pull request rouge.
2. **Publication** : un tag `v*` (par exemple `v1.0.0`) construit l'image et la publie sur
   `ghcr.io/<compte>/trafficvision:<tag>`, seulement si les tests sont verts (`needs: test`).
3. **Déploiement** : la machine de déploiement n'a ni Python ni le code, seulement `deploy/compose.yaml`,
   un `.env`, `models/` et `data/videos/`. La version en service est la ligne `TRAFFICVISION_IMAGE` du
   `.env`.
4. **Retour arrière** : remettre le tag précédent dans `TRAFFICVISION_IMAGE`, puis `docker compose up -d`.
5. **Surveillance** : `/health` (service et modèle chargés), `/stats` (requêtes par route et par code,
   durée moyenne), un journal par requête, et `trafficvision-drift`, qui compare luminosité et contraste
   des images reçues à ceux des vidéos de test (`config/drift_reference.json`, 84 images).

## Mesures de la dérive (écart en écarts-types de la référence ; seuil : 1)
| Images comparées | Luminosité | Verdict |
|---|---|---|
| carrefour de test, telles quelles | 0,62 | ok |
| carrefour, nuit simulée (sévérité 0,6) | 5,43 | DÉRIVE |
| carrefour, brouillard simulé | 3,65 | DÉRIVE |
| carrefour, pluie simulée | 0,27 | ok (non détectée) |
| autre caméra (`demo_autoroute`) | 2,66 | DÉRIVE |

## Conséquences
La pluie ne change presque pas la luminosité moyenne : elle n'est pas détectée par ces deux variables,
alors qu'elle dégrade le comptage (WAPE 27,3 %). La dérive signale un changement de caméra ou de
lumière, pas toutes les causes d'erreur ; elle ne remplace pas un recomptage manuel ponctuel.
L'image publiée doit être rendue publique sur ghcr.io (ou la machine de déploiement doit se connecter).

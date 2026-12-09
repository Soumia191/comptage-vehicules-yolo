
# ADR 005 : Gestion du modèle MaintAI dans Docker

Date : 09/12/2026 · Auteure : Soumia Abbassi

## Contexte

MaintAI utilise un modèle de Machine Learning pour prédire les pannes des machines.

Nous devons déployer l'API avec Docker tout en gardant la possibilité de mettre à jour le modèle sans reconstruire l'image. Il faut également protéger les données et la clé API.

## Options étudiées

1. Intégrer le modèle directement dans l'image Docker :
   - Avantages : déploiement simple, image autonome.
   - Inconvénients : image plus lourde et reconstruction nécessaire à chaque mise à jour du modèle.

2. Charger le modèle depuis un volume Docker :
   - Avantages : le modèle reste indépendant de l'image et peut être remplacé sans reconstruire celle-ci.
   - Inconvénients : le dossier du modèle doit être disponible sur la machine qui exécute Docker.

## Décision

Nous choisissons la deuxième option : charger le modèle depuis un volume Docker en lecture seule.

Dans Docker Compose, nous utilisons :

```yaml
volumes:
  - ./models:/app/models:ro
```

Le fichier `.dockerignore` exclut les éléments suivants :

- `models/` : modèle entraîné.
- `data/` : données des capteurs.
- `.env` : clé API et configuration locale.
- `mlflow.db` et `mlruns/` : résultats MLflow.
- `.dvc/` : métadonnées et cache DVC local.
- `.venv/` : environnement Python local.

L'image conserve uniquement le code et les bibliothèques nécessaires à l'exécution.

## Conséquences

Cette décision permet de réutiliser la même image avec différentes versions du modèle.

Pendant le TP6, nous avons vérifié que :

- Avec le volume du modèle, `/health` retourne `model_loaded: true` et l'API réalise des prédictions.
- Sans le volume, `/health` retourne `model_loaded: false` et une prédiction retourne HTTP 503.
- Le premier build a duré 292,2 secondes.
- Le deuxième build a duré 3,0 secondes grâce au cache Docker.
- L'image occupe 1,13 Go sur le disque.

Le principal avantage est la séparation entre le code applicatif et le modèle entraîné.

En contrepartie, le volume doit être correctement configuré et le modèle doit être présent avant de lancer les prédictions.

Il faut également conserver les secrets hors de l'image et vérifier les versions des modèles lors des futurs déploiements.

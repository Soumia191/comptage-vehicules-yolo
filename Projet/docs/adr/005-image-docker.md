# ADR 005 : contenu de l'image Docker

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
L'application doit tourner sur une machine où personne ne prépare de `.venv` (machine propre de la
soutenance, serveur). Une seule image sert les deux services : l'application web (port 5000) et l'API
(port 8000) ; `compose.yaml` choisit la commande.

## Décisions
1. **Le modèle n'est pas dans l'image**, il arrive par un volume (`./models:/app/models:ro`).
   - Gain : changer de poids (YOLO26n, YOLO26s, fine-tuné) sans reconstruire ; l'image reste partageable
     (les poids Ultralytics sont sous licence AGPL-3.0, le fine-tuné est un résultat du projet).
   - Perte : l'image seule ne suffit pas ; sans poids, Ultralytics les télécharge au premier lancement
     (réseau requis), sinon `/health` indique `model_loaded: false` (ADR 002).
2. **`.dockerignore`** laisse dehors : `.env` (secrets), `data/`, `models/`, `*.pt`, `instance/` (base,
   vidéos importées), `outputs/`, `mlflow.db`, le cache DVC, `.git/`, les tests et les scripts
   d'annotation. Gain : image plus petite, aucun secret ni donnée dans une image qu'on publie.
3. **PyTorch CPU** (`download.pytorch.org/whl/cpu`) en première couche : environ 5 fois plus léger que la
   version CUDA ; la couche est réutilisée tant que la version ne change pas.
4. **Ordre des couches** : bibliothèques avant le code. Modifier une ligne de code ne reconstruit que la
   dernière couche.
5. **Utilisateur sans privilèges** (`app`), écoute sur `0.0.0.0` (127.0.0.1 voudrait dire « ce conteneur
   seulement »).

## Conséquences
La webcam du PC n'est pas accessible depuis un conteneur sous Windows : en Docker, le comptage en direct
utilise une caméra IP ou une vidéo rejouée ; la webcam reste disponible en lancement local
(`python run_web.py`). Tests statiques : `tests/test_livraison.py`.

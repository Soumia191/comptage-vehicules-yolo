
# TP6 — Conteneurisation de MaintAI
# Image contenant le code et les bibliothèques,
# mais pas les données, les modèles ni les secrets.

# 1. Utiliser Python 3.11 dans une image légère.
FROM python:3.11-slim

# 2. Définir le dossier de travail dans le conteneur.
WORKDIR /app

# 3. Installer les dépendances avant de copier le code.
# Docker pourra réutiliser cette couche si seul le code change.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 4. Copier le code de MaintAI et l'interface.
COPY maintai/ ./maintai/
COPY ui/ ./ui/

# 5. Définir les chemins des données et du modèle.
# Ces fichiers seront montés au lancement du conteneur.
ENV MAINTAI_MODELS_DIR=/app/models
ENV MAINTAI_DATA_PATH=/app/data/sensors.csv

# 6. Documenter le port utilisé par l'API.
EXPOSE 8000

# 7. Démarrer l'API sur toutes les interfaces réseau.
CMD ["uvicorn", "maintai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

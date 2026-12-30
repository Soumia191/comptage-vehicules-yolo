# Image TrafficVision AI : application web (Flask, port 5000) et API (FastAPI, port 8000).
# Même image pour les deux services ; seule la commande change (compose.yaml).
# Le modèle, les vidéos, la base et les secrets n'y sont pas : ils arrivent au lancement (volumes, .env).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# bibliothèques système requises par OpenCV (libGL, glib). Dépôts Debian en HTTPS : certains réseaux
# (proxy, wifi d'école) refusent le HTTP du port 80 avec une erreur 403.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. PyTorch en version CPU : le plus lourd et le plus stable, donc la première couche (mise en cache)
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

# 2. les bibliothèques (changent rarement)
COPY requirements-docker.txt ./
RUN pip install -r requirements-docker.txt

# 3. le code (change souvent) : en dernier, pour ne reconstruire que cette couche
COPY pyproject.toml README.md run_web.py ./
COPY src ./src
COPY web ./web
COPY config ./config
COPY docs ./docs
COPY rag_eval ./rag_eval
RUN pip install --no-deps -e .

# un utilisateur sans privilèges ; dossiers montés en volumes
RUN useradd --create-home --uid 1000 app \
    && mkdir -p instance logs models data/videos \
    && chown -R app:app /app
USER app

EXPOSE 5000 8000
# écouter sur toutes les interfaces : 127.0.0.1 serait « ce conteneur seulement »
CMD ["python", "run_web.py", "--host", "0.0.0.0", "--port", "5000"]

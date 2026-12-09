# Compte rendu · TP6 : conteneuriser MaintAI (Docker, Docker Compose)

**Groupe :** G1 · **Membre :** Soumia Abbassi · **Date :** 09/12/2026

## 1. Mise en place (dans `TP/TP6`)

Sortie de `docker run hello-world` (première ligne) et de `docker version` (lignes Client et Server) :

```text
Hello from Docker!

Client:
 Version: 29.3.1
 OS/Arch: windows/amd64

Server:
 Engine:
  Version: 29.3.1
  OS/Arch: linux/amd64
```

Dernière ligne de `python -m pytest` après la mise en place :

```text
5 failed, 33 passed, 4 warnings in 17.80s
```

Les cinq échecs initiaux concernent les fichiers Docker et l'interface qui restaient à compléter.

## 2. Image et conteneur (pendant le premier build)

**1. Quelle différence entre une image et un conteneur ?**

Une image Docker est un modèle qui contient le code, Python et les bibliothèques nécessaires. Un conteneur est une instance de cette image en cours d'exécution.

**2. Pourquoi `COPY requirements-docker.txt` est-il placé avant `COPY maintai` ?**

Pour profiter du cache Docker. Si le code change, les bibliothèques déjà installées ne sont pas réinstallées, ce qui accélère la construction.

**3. Pourquoi `requirements-docker.txt` contient-il `scikit-learn==1.8.0` et pas `scikit-learn>=1.5` ?**

Pour utiliser une version précise de scikit-learn, compatible avec le modèle entraîné. Cela améliore la reproductibilité et limite les différences entre environnements.

**4. Pourquoi ni `mlflow`, ni `dvc`, ni `pytest` dans l'image ?**

Ces outils servent au développement, au suivi des expériences, à la gestion des données et aux tests. Ils ne sont pas nécessaires pour exécuter l'API en production. Les exclure évite d'alourdir davantage l'image.

## 3. Sprint 1 : le Dockerfile

Votre `Dockerfile` :

```dockerfile
# TP6 — Conteneurisation de MaintAI
FROM python:3.11-slim

WORKDIR /app

# Installer les bibliothèques avant le code
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copier le code de l'application
COPY maintai/ ./maintai/
COPY ui/ ./ui/

# Chemins utilisés par MaintAI
ENV MAINTAI_MODELS_DIR=/app/models
ENV MAINTAI_DATA_PATH=/app/data/sensors.csv

EXPOSE 8000

CMD ["uvicorn", "maintai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

| Build | Durée | Taille de l'image (`docker images`) |
|---|---|---|
| Premier build | 292,2 s | 1,13 Go (disque) |
| Après modification de `maintai/predict.py` | 3,0 s | 1,13 Go (disque) |

Le contenu de l'image était affiché à 260 Mo lors des deux mesures.

**Que signifie `CACHED` dans le journal du second build ?**

Cela signifie que Docker réutilise une couche construite précédemment. Pendant notre deuxième build, les étapes `WORKDIR`, `COPY requirements-docker.txt` et `RUN pip install` ont utilisé le cache. La durée est passée de 292,2 à 3,0 secondes.

## 4. Sprint 1 : lancer un conteneur

Votre commande `docker run` :

```powershell
docker run -d --name maintai-api -p 8001:8000 --env-file .env -v "${PWD}\models:/app/models:ro" maintai:0.4.0
```

Nous avons utilisé le port 8001 sur Windows, car le port 8000 était déjà utilisé par un autre projet.

| Essai | Réponse |
|---|---|
| `GET /health` | HTTP 200 — `{"status":"ok","model_loaded":true}` |
| `POST /v1/predict` sans clé | HTTP 401 — `{"detail":"Clé API absente ou invalide"}` |
| `POST /v1/predict` avec clé | HTTP 200 — probabilité `0.9553`, alerte `true`, seuil `0.3` |

La prédiction authentifiée a été réalisée avec les valeurs suivantes : température 72,5 °C, vibration 6,1 mm/s, charge 85 % et durée de fonctionnement 15 000 heures.

**Piège 1. Sans l'option `-v ...models...`, que répondent `/health` et `/v1/predict` ? Pourquoi ?**

Sans le volume, `/health` répond HTTP 200 avec `model_loaded: false`. La prédiction avec une clé valide répond HTTP 503 avec le message indiquant que le modèle n'est pas chargé.

Cela s'explique par le fait que le modèle est conservé sur le PC et n'est pas intégré dans l'image.

**Piège 2. Avec `--host 127.0.0.1`, que disent `docker logs test` et `http://localhost:8002/health` ? Pourquoi ?**

Les journaux montrent qu'Uvicorn démarre sur `http://127.0.0.1:8000`. Pourtant, la connexion depuis Windows sur `localhost:8002` échoue.

Dans le conteneur, `127.0.0.1` désigne uniquement son interface locale. Pour permettre l'accès depuis l'extérieur, il faut utiliser `--host 0.0.0.0`.

## 5. Sprint 2 : Docker Compose

Votre `compose.yaml` :

```yaml
# TP6 — MaintAI avec Docker Compose
services:
  api:
    build: .
    image: maintai:0.4.0
    env_file: .env
    ports:
      - "8001:8000"
    volumes:
      - ./models:/app/models:ro

  ui:
    image: maintai:0.4.0
    command:
      - python
      - -m
      - streamlit
      - run
      - ui/app.py
      - --server.address=0.0.0.0
      - --server.port=8501
      - --server.headless=true
    environment:
      MAINTAI_API_URL: http://api:8000
    ports:
      - "8502:8501"
    volumes:
      - ./data:/app/data:ro
    depends_on:
      - api
```

Sortie de `docker compose ps` :

```text
NAME        IMAGE           SERVICE   STATUS   PORTS
tp6-api-1   maintai:0.4.0   api       Up       0.0.0.0:8001->8000/tcp
tp6-ui-1    maintai:0.4.0   ui        Up       0.0.0.0:8502->8501/tcp
```

**Quelle URL affiche la barre latérale de l'interface ? D'où vient-elle ?**

L'interface affiche `http://api:8000`. Cette adresse provient de la variable d'environnement `MAINTAI_API_URL` définie dans `compose.yaml` et lue par `ui/app.py` avec `os.getenv()`.

Une prédiction a été réalisée dans Streamlit : probabilité de panne de 95 % avec une alerte au-dessus du seuil de 0,3.

**Résultat des deux commandes `docker compose exec ui ...` (avec `api` puis avec `localhost`). Pourquoi la seconde échoue-t-elle ?**

```text
GET http://api:8000/health
{"status":"ok","model_loaded":true}

GET http://localhost:8000/health
httpx.ConnectError: [Errno 111] Connection refused
```

La première fonctionne grâce au réseau interne Docker Compose, qui permet de joindre le service `api` par son nom.

La deuxième échoue car `localhost` désigne le conteneur Streamlit lui-même, et non le conteneur de l'API.

Dernière ligne de `python -m pytest` à la fin du sprint 2 :

```text
38 passed, 4 warnings in 25.75s
```

Après les tests, `docker compose down` a supprimé les deux conteneurs et le réseau du projet. L'image et les fichiers locaux ont été conservés.

## 6. Décision : l'ADR 005

Dans `docs/adr/005-image-docker.md`. Résumez ici votre décision en deux phrases :

Nous avons choisi de charger le modèle MaintAI depuis un volume Docker en lecture seule plutôt que de l'intégrer à l'image. Cette solution permet de mettre à jour le modèle indépendamment du code, tout en gardant les données et les secrets hors de l'image.

## 7. Questions de compréhension

**1. Qu'est-ce qui entre dans l'image, et qu'est-ce qui arrive au lancement ? Donnez le moyen pour chaque élément.**

L'image contient Python, les bibliothèques et le code de MaintAI, ajoutés grâce aux instructions `FROM`, `RUN` et `COPY` du Dockerfile. Le modèle et les données arrivent au lancement par des volumes Docker, et la clé API par le fichier `.env` avec `env_file`.

**2. Pourquoi la clé API n'est-elle jamais dans l'image ?**

Une image Docker peut être partagée. Pour éviter de divulguer les secrets, la clé API doit rester dans un fichier `.env` local et être transmise uniquement au démarrage du conteneur.

**3. Livrer un modèle (TP4, TP5) : qu'est-ce que Docker ajoute à la liste ?**

Docker ajoute un environnement d'exécution reproductible avec Python, les bibliothèques et le code applicatif. Il fournit également une méthode standard pour lancer l'API et l'interface, gérer leurs ports, leurs volumes et leur réseau.

## 8. Le rendu Git

- Branche personnelle : `tp6-soumia`.
- Commit initial : `cbabcaf`.
- Dossier du rendu : `TP/TP6/TP6-Soumia Abbassi/`.
- Fichiers rendus : Dockerfile, .dockerignore, requirements-docker.txt, compose.yaml, COMPTE_RENDU.md, ui/app.py et docs/adr/005-image-docker.md.
- Lien de la pull request : non encore créée.
- Le tag `tp6` existe sur GitHub : non vérifié à ce stade.
- `git status` avant le commit : les fichiers .env, models/ et data/*.csv n'apparaissaient pas dans les éléments non suivis affichés.
- Seuls les sept fichiers personnels ont été ajoutés au commit, sans données ni secrets.

## 9. Ce qui reste flou

Les principales notions ont été comprises. Il reste à approfondir la gestion des volumes Docker et les bonnes pratiques de déploiement sécurisé sur un serveur distant.

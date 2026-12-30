# Livrer, déployer, revenir en arrière

Décisions : ADR 005 (image), ADR 006 (CI, déploiement, surveillance).

## 1. Lancer avec Docker sur son PC

Docker Desktop doit être démarré. Dans le dossier du projet :

```cmd
copy .env.example .env
notepad .env
docker compose up -d --build
```

Dans `.env`, remplacer chaque « changez-moi » : une valeur laissée telle quelle compte comme absente
(l'API répond 500, le mot de passe administrateur est tiré au hasard).

| Adresse | Service |
|---|---|
| http://localhost:5000 | application web (comptes, analyses, caméra, assistant) |
| http://localhost:8000/docs | API : documentation interactive |
| http://localhost:8000/health | état du service et du modèle, sans clé |

Le mot de passe de l'administrateur est celui de `TRAFFICVISION_ADMIN_PASSWORD`. S'il n'est pas
défini, il est tiré au hasard et écrit une seule fois dans le journal (un mot de passe venu de `.env`
n'y est jamais écrit) :

```cmd
docker compose logs web
```

Essai de l'API (remplacer la clé par celle du `.env`) :

```cmd
curl -H "X-API-Key: votre-cle" http://localhost:8000/v1/scenes
curl -H "X-API-Key: votre-cle" -F "video=@data/videos/demo_parking.mp4" http://localhost:8000/v1/count
```

Arrêter :

```cmd
docker compose down
```

**La webcam** n'est pas visible depuis un conteneur sous Windows. En Docker, le direct utilise une
caméra IP ou une vidéo rejouée ; pour la webcam, lancer sans Docker : `python run_web.py`.

## 2. Publier une version

La CI (`.github/workflows/projet.yml`) lance `ruff` et `pytest` à chaque pull request et à chaque push
sur `main`. Pour un tag `v*`, elle construit l'image et la publie, seulement si les tests passent :

```cmd
git checkout main
git pull
git tag v1.0.0
git push origin v1.0.0
```

L'image arrive sur `ghcr.io/soumia191/trafficvision:v1.0.0` (le compte qui possède le dépôt, en
minuscules). Une seule fois, sur GitHub :

1. Settings → Actions → General → Workflow permissions : « Read and write permissions ».
2. Après la première publication : profil → Packages → trafficvision → Package settings → Change
   visibility → Public. Sinon la machine de déploiement doit d'abord faire `docker login ghcr.io`.

## 3. Déployer sur une autre machine

La machine n'a besoin ni de Python ni du code : seulement Docker et le dossier `deploy/`.

```cmd
copy deploy\compose.yaml C:\trafficvision\compose.yaml
copy deploy\.env.example C:\trafficvision\.env
cd C:\trafficvision
notepad .env
mkdir models data\videos
docker compose pull
docker compose up -d
```

Copier dans `C:\trafficvision\data\videos` les vidéos de démonstration, et dans `models` les poids
si la machine n'a pas internet. La version en service est la ligne `TRAFFICVISION_IMAGE` du `.env`.

## 4. Revenir à la version précédente

Dans `.env`, remettre l'ancien tag, par exemple
`TRAFFICVISION_IMAGE=ghcr.io/soumia191/trafficvision:v0.9.0`, puis :

```cmd
docker compose pull
docker compose up -d
```

Les données (`instance/`, `logs/`) sont dans des volumes : elles restent.

## 5. Surveiller

| Quoi | Comment |
|---|---|
| le service répond, le modèle est chargé | `GET /health` ; `docker compose ps` affiche `healthy` |
| volume et erreurs | `GET /stats` : requêtes par route et par code, durée moyenne |
| chaque requête | `docker compose logs api` (méthode, chemin, code, durée ; ni IP ni image) |
| dérive des images | `trafficvision-drift --log logs/predictions.jsonl` (ADR 006) |

Une dérive (code de sortie 1) veut dire que les images ne ressemblent plus à celles du jeu de test :
nouvelle caméra, nuit, brouillard. Avant de croire les comptages, recompter à la main quelques minutes.

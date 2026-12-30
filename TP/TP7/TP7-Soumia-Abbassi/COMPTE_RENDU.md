# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** G1 — 5IADATA
**Membre :** Soumia Abbassi
**Établissement :** EMSI Anfa
**Date :** 16 décembre 2026

> Ce compte rendu présente les résultats vérifiés localement et sur GitHub Actions le 16 décembre 2026. Les opérations GHCR et de déploiement distant non effectuées sont signalées explicitement.

---

## 1. Mise en place (dans `TP/TP7`)

**Où se trouve le fichier `ci.yml` dans le dépôt ?**

Le workflow est placé à la racine du dépôt, au chemin :

```text
.github/workflows/ci.yml
```

Le projet personnel est situé dans :

```text
TP/TP7/TP7-Soumia-Abbassi/
```

**Dernière ligne de `python -m pytest` après la mise en place :**

```text
50 passed, 4 warnings in 32.38s
```

La vérification de Ruff a également été exécutée localement :

```powershell
.\.venv\Scripts\python.exe -m ruff check maintai tests ui
```

```text
All checks passed!
```

Les quatre avertissements de pytest n'ont pas empêché la réussite des 50 tests. Ces résultats concernent le poste de développement Windows. Le workflow GitHub Actions a également réussi sur son runner Ubuntu (voir section 2).

## 2. Sprint 1 : le fichier `ci.yml`

**Contenu du workflow avec les deux jobs `test` et `image` :**

```yaml
name: ci

on:
  push:
    branches: [main]
    tags: ["v*"]
  pull_request:

defaults:
  run:
    working-directory: TP/TP7/TP7-Soumia-Abbassi

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5

      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: TP/TP7/TP7-Soumia-Abbassi/requirements.txt

      - run: python -m pip install -r requirements.txt
      - run: python -m pip install -e .
      - run: ruff check maintai tests ui
      - run: python -m maintai.dataset
      - run: python -m maintai.train
      - run: python -m pytest

      - uses: actions/upload-artifact@v6
        with:
          name: maintai-modele
          path: |
            TP/TP7/TP7-Soumia-Abbassi/models/
            TP/TP7/TP7-Soumia-Abbassi/data/sensors.csv

  image:
    needs: test
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v5

      - run: docker build -t maintai:ci .

      - name: Publier l'image (tags v* seulement)
        if: startsWith(github.ref, 'refs/tags/v')
        run: |
          IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/maintai:${GITHUB_REF_NAME}
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          docker tag maintai:ci "$IMAGE"
          docker push "$IMAGE"
          echo "Image publiée : $IMAGE"
```

Le workflow installe les dépendances Python, exécute Ruff, génère un jeu de données, entraîne le modèle, lance pytest et dépose les artefacts. Le job `image` dépend de la réussite du job `test`. La commande de publication GHCR n'est exécutée que pour un tag commençant par `v`.

**Premier run de la Pull Request #19 :**

| Question | Réponse constatée |
|---|---|
| Lien du run (onglet Actions) | [Workflow CI de la PR #19](https://github.com/Soumia191/comptage-vehicules-yolo/pull/19/checks) (l'URL individuelle du run n'a pas été relevée) |
| Durée | Job `test` : **1 min 35 s** ; job `image` : **49 s**. Durée totale exacte du workflow non relevée. |
| Étape en échec | **Aucune** dans le run observé : les deux jobs ont réussi. |
| Étapes et job « skipped » | Dans le job `image`, l'étape **« Publier l'image (tags v* seulement) »** est marquée « skipped » : il s'agit d'une Pull Request, pas d'un tag `v*`. Aucun job entier n'a été observé « skipped ». |
| Tests en échec (journal de l'étape rouge) | **Aucun** ; l'étape `python -m pytest` a réussi sur GitHub Actions. Localement : 50 tests réussis, 4 avertissements. |

**Résultats confirmés sur GitHub Actions :** le job `test` a réussi (installation des dépendances, Ruff, génération du dataset, entraînement et pytest). Le job `image` a réussi et `docker build -t maintai:ci .` s'est terminé avec succès en **46 secondes**. L'artefact **`maintai-modele` (45,5 Ko)** a été produit. Aucune image n'a été publiée sur GHCR lors de cette Pull Request.

**Piège : que se passe-t-il si `ci.yml` reste dans `TP/TP7/.github/workflows/` ? Pourquoi ?**

GitHub Actions recherche les workflows dans `.github/workflows/` **à la racine du dépôt**. S'il reste dans un sous-dossier de TP7, ce fichier n'est pas reconnu comme workflow de ce dépôt et son exécution ne se déclenche pas. Le fichier a donc été placé au chemin correct `.github/workflows/ci.yml`.

**Pourquoi ne faut-il pas fusionner une Pull Request rouge ?**

Une Pull Request rouge signifie qu'au moins un contrôle requis a échoué. La fusion pourrait introduire des erreurs, des régressions ou un projet qui ne se construit plus. Il faut analyser les journaux, corriger les problèmes et relancer les vérifications avant de fusionner.

**Statut du Sprint 1 :** workflow placé au bon endroit, dépendance Ruff vérifiée dans `requirements.txt` (`ruff==0.17.4`), tests locaux réussis et **jobs GitHub Actions `test` et `image` tous deux verts sur la Pull Request #19**.

## 3. Sprint 2 : surveiller

**Trois lignes de `docker compose logs api` :**

```text
2026-12-16 16:46:42,882 INFO POST /v1/predict 200 50.0 ms
2026-12-16 16:46:42,936 INFO POST /v1/predict 200 52.3 ms
2026-12-16 16:46:42,991 INFO POST /v1/predict 200 52.2 ms
```

**Réponse de `GET /stats` :**

```json
{
  "requests": 202,
  "errors": 0,
  "mean_latency_ms": 53.7,
  "by_status": {
    "200": 202
  }
}
```

La statistique observée montre 202 requêtes traitées, aucune erreur HTTP et une latence moyenne d'environ 53,7 ms au moment de la mesure.

**Simulations et détection de dérive :**

| Relevés envoyés | Commande utilisée | Résultats observés | Code de sortie attendu |
|---|---|---|---|
| 100 normaux | `python -m maintai.simulate --url http://localhost:8001 --key [clé locale] --n 100 --seed 1` | 9 alertes ; température 0,05, vibration 0,06, charge 0,08, heures 0,05 ; aucune dérive | 0 |
| 100 plus chauds (+15 °C) | `python -m maintai.simulate --url http://localhost:8001 --key [clé locale] --n 100 --hotter 15 --seed 2` | 37 alertes ; analyse sur 200 relevés cumulés : température 0,73 (**DÉRIVE**), vibration 0,04, charge 0,02, heures 0,06 | 1 |

La détection de dérive a été exécutée dans le conteneur API :

```powershell
docker compose exec api python -m maintai.drift
```

Les valeurs 0 et 1 sont des **codes de sortie attendus** selon les conditions de la commande ; ils n'ont pas été relevés explicitement dans PowerShell. La conclusion « dérive » provient du résultat affiché par le programme.

**Environnement local :** API `http://localhost:8001` ; interface Streamlit `http://localhost:8502` afin de ne pas entrer en conflit avec les autres conteneurs Docker du poste.

**Run GitHub Actions après le Sprint 2 :** déclenché par la Pull Request #19 ; jobs `test` et `image` réussis. L'étape de publication GHCR a été ignorée conformément à la condition `v*`.

## 4. Sprint 3 : publier et déployer

**Image GHCR :** non publiée. Le workflow prévoit une image versionnée de la forme :

```text
ghcr.io/soumia191/maintai:v0.5.0
```

Ce nom est une cible prévue, et non la preuve qu'une image existe déjà sur le registre.

**PC de déploiement :** aucun autre PC n'a encore été utilisé. Le fichier `deploy/compose.yaml` est préparé pour utiliser `MAINTAI_IMAGE` depuis `.env` et démarrer deux services, l'API et l'interface Streamlit.

**Tests depuis un autre PC :** non réalisés ; aucun résultat distant pour `/health`, `/docs`, l'interface Streamlit ou les simulations.

**Détection de dérive sur le PC de déploiement :** non réalisée. La dérive de température de 0,73 a été observée **sur le poste de développement**, après 200 relevés cumulés.

**Pourquoi l'écart peut-il être différent sur un autre PC ?**

Sur le poste de développement, les 100 relevés normaux et les 100 relevés plus chauds restent dans le même journal. Une installation propre ne recevant que des données plus chaudes aurait une distribution différente ; la moyenne de température pourrait donc être davantage décalée par rapport aux données de référence. Le résultat exact doit être mesuré et ne peut pas être déduit sans exécution.

**Mise à jour et retour arrière :**

| Étape | `MAINTAI_IMAGE` | Version vérifiée via `/docs` | Durée |
|---|---|---|---|
| Déploiement initial prévu | `ghcr.io/soumia191/maintai:v0.5.0` | Non testée sur autre PC | Non mesurée |
| Mise à jour envisagée | `ghcr.io/soumia191/maintai:v0.5.1` (exemple) | Non testée | Non mesurée |
| Retour arrière envisagé | `ghcr.io/soumia191/maintai:v0.5.0` | Non testé | Non mesurée |

**Procédure prévue :** renseigner `MAINTAI_IMAGE` dans le `.env` du PC de déploiement, préparer les répertoires `models/` et `data/` avec les artefacts correspondants, puis utiliser `docker compose pull` et `docker compose up -d`. Pour revenir en arrière, rétablir le tag précédent et les artefacts du modèle compatibles, puis relancer Docker Compose.

**Prérequis du PC cible :** Docker et Docker Compose, `deploy/compose.yaml`, un `.env` local non versionné, les artefacts du modèle et les données de référence, ainsi que l'accès à l'image GHCR. L'installation de Python sur l'hôte et le code source complet ne sont pas nécessaires au fonctionnement des conteneurs.

**État :** déploiement Docker local réussi ; publication GHCR, déploiement sur un autre PC et rollback réel à valider.

## 5. Comparaison : MLflow + DVC + Docker + GitHub Actions, Kubeflow, Azure ML

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | Poste local, GitHub Actions et hôte Docker | Infrastructure Kubernetes | Infrastructure cloud Azure |
| Ce qu'il faut installer ou payer | Outils principalement open source ; infrastructure, maintenance et éventuels runners à gérer | Cluster Kubernetes et composants à administrer | Ressources et services Azure facturés |
| Suivi des expériences | MLflow ; DVC pour versionner des données/artefacts lorsque configuré | Outils de suivi à intégrer, selon la plateforme | Capacités de suivi et d'enregistrement d'expériences |
| Pipeline d'entraînement planifié | Scripts et workflows GitHub Actions | Kubeflow Pipelines | Azure ML Pipelines |
| Mise en service du modèle | Image Docker et Docker Compose | Services déployés sur Kubernetes | Endpoints de déploiement Azure ML |
| Surveillance | Journaux HTTP, `/stats`, détection de dérive ; métriques à suivre | Outils de monitoring et de dérive à intégrer | Services de monitoring Azure et capacités ML associées |
| Quand ça vaut la complexité | TP, démonstration et déploiement modeste | Plusieurs pipelines/équipes sur Kubernetes | Besoin de services ML managés dans l'écosystème Azure |

**Recommandation pour MaintAI aujourd'hui :** garder la chaîne légère MLflow, DVC, Docker et GitHub Actions. Elle convient à un TP et permet de comprendre séparément expérimentation, données, CI, livraison et surveillance. Une migration vers Kubeflow ou Azure ML serait pertinente en cas d'augmentation du volume de modèles, d'utilisateurs, de déploiements, de besoins de planification ou d'exploitation à grande échelle. La présence de DVC dans la chaîne étudiée ne prouve pas à elle seule qu'un dépôt DVC distant a été configuré.

## 6. Décision : ADR 006

La décision est documentée dans :

```text
TP/TP7/TP7-Soumia-Abbassi/docs/adr/006-deploiement.md
```

**Résumé en deux phrases :** l'application doit être livrée sous forme d'image Docker versionnée sur GHCR, tandis que le modèle entraîné et les données de référence sont transférés séparément à partir des artefacts de la CI. En cas de problème, le retour arrière consiste à restaurer le tag précédent de `MAINTAI_IMAGE` ainsi que les artefacts compatibles, puis à relancer les services avec Docker Compose.

## 7. Questions de compréhension

**1. Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?**

Elle vérifie automatiquement l'installation des dépendances, la qualité du code avec Ruff, l'exécution des scripts de génération et d'entraînement, les tests pytest et la construction de l'image Docker lorsque les jobs s'exécutent. Elle ne garantit ni la performance du modèle sur de nouvelles données réelles, ni l'absence totale de défauts, ni le bon fonctionnement du déploiement sur un autre PC.

**2. Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?**

Les tags `v*` identifient les versions choisies pour publication. Chaque push ou Pull Request peut déclencher les contrôles sans créer automatiquement une nouvelle version publiée sur GHCR ; cela permet de mieux maîtriser les livraisons.

**3. Le mot de passe de `ghcr.io` n'apparaît nulle part en clair dans `ci.yml`. D'où vient-il ?**

Le workflow utilise `secrets.GITHUB_TOKEN`, un jeton fourni automatiquement à l'exécution par GitHub Actions, avec une autorisation `packages: write` pour publier sur GHCR. Aucun mot de passe personnel n'est écrit dans le fichier YAML.

**4. `/health` répond `ok`, mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?**

Le niveau **surveillance des données et du modèle** est le plus pertinent. La détection de dérive peut signaler que les données reçues ont changé, mais elle ne prouve pas à elle seule que les prédictions sont fausses : pour mesurer la qualité réelle, il faut comparer les prédictions à des résultats de référence et suivre des indicateurs tels que précision et rappel. `/health` contrôle surtout la disponibilité, tandis que les journaux et `/stats` surveillent les requêtes, erreurs et latences.

## 8. Le rendu Git

- **Branche :** `tp7-soumia` (publiée sur GitHub).
- **Commit :** `05a96b1` — `TP7 Soumia Abbassi - CI monitoring et deploiement`.
- **Lien de la Pull Request :** https://github.com/Soumia191/comptage-vehicules-yolo/pull/19
- **La CI est-elle verte sur la Pull Request ?** **Oui** : les deux jobs `test` (1 min 35 s) et `image` (49 s) sont verts d'après les captures GitHub Actions.
- **Le tag `tp7` existe-t-il sur GitHub ?** Non vérifié ; aucun tag `tp7` n'a été créé dans cette procédure. Ne pas confondre ce tag éventuel avec les tags de publication `v*`.
- **`git status` avant le commit :** les éléments `.env`, `models/`, `logs/`, `data/sensors.csv`, `.venv/` et `mlruns/` sont apparus comme **ignorés** (`!!`) dans `git status --short --ignored -- .` ; ils n'ont pas été ajoutés au commit.
- **Contenu du rendu :** 49 fichiers, dont `maintai/`, `tests/`, `ui/`, `web/`, Dockerfile et fichiers Compose, dépendances, `COMPTE_RENDU.md`, `docs/adr/006-deploiement.md` et le workflow racine `.github/workflows/ci.yml`.
- **Autres TP :** TP5 et TP6 n'ont pas été inclus dans les 49 fichiers du commit.
- **État Git :** commit créé sur `tp7-soumia` et branche publiée ; Pull Request #19 créée mais **non fusionnée** dans `main`.

## 9. Ce qui reste flou / ce qui reste à valider

Les outils de surveillance fonctionnent sur le poste de développement et le code a passé 50 tests ainsi que Ruff. La Pull Request #19 a déclenché GitHub Actions : les jobs `test` et `image` ont réussi, et l’artefact du modèle a été créé. Il reste à relever l’URL individuelle du run si elle est exigée, à publier une image versionnée sur GHCR avec un tag `v*`, à transférer les artefacts sur un autre PC, à vérifier les services et les simulations sur ce PC, puis à mesurer une mise à jour et un retour arrière réels. La Pull Request n’a pas été fusionnée. Ces opérations restantes ne sont pas déclarées comme réalisées.

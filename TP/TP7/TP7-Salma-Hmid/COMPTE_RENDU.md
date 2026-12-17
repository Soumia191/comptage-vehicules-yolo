# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** G1 · **Membres :** Salma Hmid · **Date :** 16 décembre 2026

## 1. Mise en place

Le fichier du workflow se trouve dans `.github/workflows/ci.yml` depuis la racine du dépôt. Le code de mon TP est dans `TP/TP7/TP7-Salma-Hmid`.

Dernière ligne de `python -m pytest` après l’installation de MaintAI en mode éditable, avant la mise en place du workflow et les corrections de surveillance :

```text
================= 10 failed, 40 passed, 4 warnings in 9.42s ==================
```

## 2. Sprint 1 : le fichier ci.yml

```yaml
name: ci

on:
  push:
    branches: [main]
    tags: ["v*"]
  pull_request:

defaults:
  run:
    working-directory: TP/TP7/TP7-Salma-Hmid

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: TP/TP7/TP7-Salma-Hmid/requirements.txt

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
            TP/TP7/TP7-Salma-Hmid/models/
            TP/TP7/TP7-Salma-Hmid/data/sensors.csv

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

Le premier run de la pull request :

| Question | Réponse |
|---|---|
| Lien du run (onglet Actions) | [Run ci #1 — PR #18](https://github.com/Soumia191/comptage-vehicules-yolo/actions/runs/49849167447) |
| Durée | 1 min 7 s pour le run complet, dont 1 min 3 s pour le job `test`. |
| Étape en échec | `Run python -m pytest` dans le job `test`, code de sortie `1`. Résultat : `5 failed, 45 passed, 4 warnings in 9.56s`. |
| Étapes et job « skipped » | `actions/upload-artifact@v6`, `Post Run actions/setup-python@v6` et le job `image`, qui dépend du job `test`. |
| Tests en échec | Dans `tests/test_monitoring.py` : `test_each_request_is_logged_with_its_status_and_duration`, `test_stats_count_requests_and_server_errors`, `test_each_prediction_is_written_to_the_log`, `test_hotter_machines_drift_on_temperature_only` et `test_drift_command_exit_code`. |

**Piège.** Si `ci.yml` reste dans `TP/TP7/.github/workflows/`, aucun run de ce workflow n’apparaît dans Actions. GitHub cherche les workflows dans `.github/workflows/` à la racine du dépôt.

**Pourquoi laisser la PR ouverte quand la CI est rouge ?** Une vérification en échec peut signaler qu’une fonctionnalité est incomplète ou qu’une modification a introduit une régression. Ici, les cinq échecs concernent la surveillance à implémenter au Sprint 2.

## 3. Sprint 2 : surveiller

J’ai ajouté la journalisation des requêtes, l’enregistrement des prédictions et le calcul de la dérive des entrées. Les six tests de surveillance passent en local :

```text
6 passed, 3 warnings in 7.29s
```

L’API du Sprint 2 est accessible en local sur `http://localhost:8001` et Streamlit sur `http://localhost:8502`. La requête `/health` confirme que le modèle est chargé :

```json
{"status":"ok","model_loaded":true}
```

Trois lignes de `docker compose logs api` :

```text
api-1  | 2026-12-16 18:08:59,733 INFO POST /v1/predict 200 1.0 ms
api-1  | 2026-12-16 18:08:59,735 INFO POST /v1/predict 200 1.0 ms
api-1  | 2026-12-16 18:09:01,104 INFO GET /stats 200 2.9 ms
```

Réponse de `GET /stats` après les deux essais :

```text
{"requests":201,"errors":0,"mean_latency_ms":2.2,"by_status":{"200":201}}
```

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` | Code de sortie |
|---|---|---|---|
| Normaux | `simulate --url http://localhost:8001 --key ... --n 100 --seed 1` | 100 relevés comparés à 5 000 relevés d’entraînement. Pas de dérive. Écarts : `temperature_c` 0,05, `vibration_mm_s` 0,06, `load_pct` 0,08 et `runtime_hours` 0,05. | `0` |
| Puis plus chauds (+15 °C) | `simulate --url http://localhost:8001 --key ... --n 100 --hotter 15 --seed 2` | 200 relevés cumulés comparés à 5 000 relevés d’entraînement. Dérive détectée sur `temperature_c` (0,73 écart-type). Les autres variables restent sous le seuil : `vibration_mm_s` 0,04, `load_pct` 0,02 et `runtime_hours` 0,06. | `1` |
**Run de la PR après le Sprint 2** : lien, durée et résultat à relever après le push des corrections.

## 4. Sprint 3 : publier et déployer

Nom complet de l’image publiée, à copier depuis l’étape « Publier l’image » :

```text
À relever dans GitHub Actions.
```

Prénom du membre et sortie de `docker compose ps` sur la machine de déploiement :

```text
À relever sur la machine de déploiement.
```

| Essai depuis un autre PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | À relever | À relever |
| Interface Streamlit | À relever | À relever |
| `simulate --url ... --hotter 15` | À relever | À relever |

Sortie de `docker compose exec api python -m maintai.drift` sur la machine de déploiement :

```text
À relever après l’envoi des relevés chauds depuis l’autre PC.
```

**Pourquoi l’écart de `temperature_c` peut-il être plus grand au déploiement ?** Au Sprint 2, le journal cumule les relevés normaux et les relevés chauds. Les relevés normaux rapprochent la moyenne globale de celle de l’entraînement. Sur un déploiement avec un journal neuf et uniquement des relevés chauds, la moyenne reflète davantage la hausse de température. Cette explication sera à vérifier avec les résultats du déploiement.

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| Version 1 | À relever | À relever | À mesurer |
| Version 2 | À relever | À relever | À mesurer |
| Retour arrière | À relever | À relever | À mesurer |

**Prérequis du PC de déploiement.** Il faut Docker avec Compose, le fichier `compose.yaml` de déploiement, un `.env` avec la référence de l’image et la clé API, l’accès au registre GHCR et les dossiers `models/` et `data/` de l’artefact CI. Le code source, Python installé sur le PC et les outils d’entraînement sont inutiles sur cette machine.

## 5. Comparaison des chaînes MLOps

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | En local et sur les runners GitHub Actions. Déploiement sur une machine Docker. | Sur un cluster Kubernetes. | Dans un espace de travail Azure Machine Learning. |
| Ce qu’il faut installer ou payer | Outils Python et Docker. Coûts éventuels de calcul, stockage et CI selon l’usage. | Cluster, stockage et administration des composants. | Calcul, stockage et services Azure utilisés. |
| Suivi des expériences | MLflow suit paramètres, métriques et artefacts. DVC versionne les données. | Suivi des exécutions et des artefacts dans Pipelines. Intégration MLflow possible. | Suivi des expériences avec MLflow dans l’espace de travail Azure. |
| Pipeline d’entraînement planifié | GitHub Actions peut planifier un workflow. Dans ce TP, l’entraînement se lance dans la CI. | Exécutions récurrentes dans Kubeflow Pipelines. | Tâches et pipelines planifiables dans Azure ML. |
| Mise en service du modèle | FastAPI dans une image Docker versionnée sur GHCR. | Service de prédiction sur Kubernetes, par exemple avec KServe. | Points de terminaison en ligne gérés. |
| Surveillance | Logs, `/stats` et script de dérive. | Surveillance à configurer selon les composants déployés. | Surveillance des métriques, des journaux et de la dérive avec les services Azure. |
| Quand ça vaut la complexité | Projet de taille modeste et équipe qui souhaite maîtriser la chaîne de bout en bout. | Plusieurs équipes et pipelines, avec un cluster Kubernetes déjà exploité. | Besoin d’un service géré et d’intégration avec les ressources Azure. |

Pour MaintAI, je garderais MLflow, DVC, Docker et GitHub Actions. Je réévaluerais ce choix si plusieurs modèles devaient être entraînés et déployés régulièrement, ou si l’équipe avait besoin d’une infrastructure de prédiction gérée.

Sources : [Kubeflow — Exécutions récurrentes](https://www.kubeflow.org/docs/components/pipelines/concepts/run/) · [Kubeflow — Intégration MLflow](https://www.kubeflow.org/docs/components/pipelines/user-guides/integrations/mlflow/overview/) · [Microsoft Learn — Déploiement Azure ML](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-mlflow-models-online-progressive) · [Microsoft Learn — Surveillance Azure ML](https://learn.microsoft.com/en-us/azure/machine-learning/concept-model-monitoring)

## 6. Décision : l’ADR 006

GitHub Actions publie l’image versionnée dans GHCR et fournit le modèle ainsi que les données de référence dans l’artefact `maintai-modele`, à récupérer sur la machine de déploiement. Pour revenir en arrière, on rétablit le tag précédent dans `MAINTAI_IMAGE`, on restaure l’artefact correspondant si le modèle a changé, puis on relance `docker compose up -d`.

Le fichier `docs/adr/006-deploiement.md` reste à ajouter au dépôt.

## 7. Questions de compréhension

1. **Que vérifie l’intégration continue ?** Elle vérifie le lint, l’exécution de l’entraînement, les tests automatisés et la construction de l’image Docker. Les performances sur de nouvelles données réelles et le fonctionnement sur la machine cible exigent des vérifications complémentaires.
2. **Pourquoi publier uniquement sur un tag `v*` ?** Un tag `v*` identifie une version destinée à être publiée. Il permet de retrouver une image précise pour déployer ou revenir à une version antérieure.
3. **D’où vient le mot de passe GHCR ?** GitHub Actions fournit un jeton temporaire `GITHUB_TOKEN` au workflow. Le job `image` le lit via `secrets.GITHUB_TOKEN` et dispose de la permission `packages: write`.
4. **Comment détecter un problème de prédictions alors que `/health` répond `ok` ?** La surveillance du modèle et de ses données peut signaler une dérive des entrées. Pour établir que les prédictions sont réellement mauvaises, il faut les comparer à des résultats réels et suivre des métriques de performance.

## 8. Le rendu Git

- Lien de la pull request : [PR #18 — TP7 Salma Hmid](https://github.com/Soumia191/comptage-vehicules-yolo/pull/18)
- La CI est verte sur la pull request : non au premier run. À mettre à jour après le push du Sprint 2.
- Le tag `tp7` existe sur GitHub : à vérifier au moment du rendu.
- `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils dans la liste des fichiers préparés pour le premier commit ? Non. Les fichiers `.env.example` ont été inclus comme modèles de configuration.

## 9. Ce qui reste flou

Le lien entre dérive des entrées et baisse de la qualité des prédictions reste à vérifier sur des données avec des résultats réels. Les essais de déploiement et de retour arrière restent à réaliser.
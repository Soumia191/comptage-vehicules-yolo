"""Suivi des expériences avec MLflow : chaque évaluation ou entraînement devient un run.

Un run garde les paramètres (modèle, seuil, pas, scène), l'empreinte des données (data_md5), les métriques
(WAPE, F1, images/s…) et les fichiers produits (rapport d'évaluation, poids fine-tunés). On peut ainsi
prouver quel réglage a donné quel résultat, sur quelles données.

    pip install -e ".[mlops]"
    python scripts/evaluate.py ... --mlflow          # un run par évaluation
    python scripts/seuils.py                         # un run par seuil de confiance testé
    mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://localhost:5000

Sans MLflow installé, log_run ne fait rien et renvoie "" : le projet fonctionne sans.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from .config import ROOT

EXPERIMENT = "trafficvision"


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def data_md5(paths: Iterable[str | Path]) -> str:
    """Empreinte d'un ensemble de fichiers (ordre indifférent) : la « version » des données d'un run."""
    h = hashlib.md5()
    for p in sorted(str(Path(x)) for x in paths if x and Path(x).exists()):
        h.update(Path(p).name.encode())
        h.update(file_md5(p).encode())
    return h.hexdigest()


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")


def log_run(params: dict, metrics: dict, data_files: Iterable[str | Path] = (), artifacts: Iterable[str | Path] = (),
            run_name: str | None = None, tags: dict | None = None, uri: str | None = None) -> str:
    """Enregistre un run et renvoie son identifiant ("" si MLflow n'est pas installé)."""
    try:
        import mlflow
    except ImportError:
        return ""
    mlflow.set_tracking_uri(uri or tracking_uri())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        # fichiers joints dans mlruns/ à côté du projet, quel que soit le dossier de lancement
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    clean_metrics = {k: float(v) for k, v in metrics.items()
                     if v is not None and isinstance(v, (int, float)) and v == v and abs(v) != float("inf")}
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_param("data_md5", data_md5(data_files))
        mlflow.log_metrics(clean_metrics)
        if tags:
            mlflow.set_tags(tags)
        for a in artifacts:
            if a and Path(a).exists():
                mlflow.log_artifact(str(a))
        return run.info.run_id


def evaluation_metrics(system: dict, crits: list[dict]) -> dict:
    """Les métriques d'un rapport d'évaluation (sortie de evaluation.full_report) à suivre dans MLflow."""
    c = system["counts"]
    m = {"wape": c.get("wape"), "wape_pire_direction": c.get("worst_direction_wape"),
         "f1_franchissements": c["crossing"].get("f1"), "precision_franchissements": c["crossing"].get("precision"),
         "rappel_franchissements": c["crossing"].get("recall"), "images_par_s": system.get("fps")}
    rl = (system.get("violations") or {}).get("feu_rouge")
    if rl:
        m.update({"precision_feu_rouge": rl.get("precision"), "rappel_feu_rouge": rl.get("recall")})
    decided = [x for x in crits if x["ok"] is not None]
    m["criteres_valides"] = sum(1 for x in decided if x["ok"])
    m["criteres_total"] = len(decided)
    return m

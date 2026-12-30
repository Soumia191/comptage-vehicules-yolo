"""TP10 — Soumia Abbassi : explication d'une régression logistique standardisée.

À intégrer dans ``maintai/explain.py`` du projet MaintAI.
Usage : python -m maintai.explain --temperature 72.5 --vibration 6.1 --charge 85 --heures 15000
"""
from __future__ import annotations

import argparse
import math

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from maintai.config import FEATURES, SEED, get_settings
from maintai.data import load_data, split


def importance_globale(model) -> dict:
    """Coefficients de la régression sur variables standardisées (échelle du logit)."""
    coefs = model.named_steps["clf"].coef_[0]
    return {f: round(float(c), 3) for f, c in zip(FEATURES, coefs)}


def importance_permutation(model, X, y, n_repeats: int = 10) -> dict:
    """Baisse de l'average precision après permutation de chaque variable."""
    resultat = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats,
        random_state=SEED,
    )
    return {f: round(float(v), 3) for f, v in zip(FEATURES, resultat.importances_mean)}


def contributions(model, releve: dict) -> dict:
    """Décomposition exacte du logit d'un pipeline StandardScaler + LogisticRegression.

    base + somme(contributions) = logit et sigmoid(logit) = P(panne).
    Il ne s'agit pas d'un calcul SHAP générique pour tous les modèles.
    """
    manque = [f for f in FEATURES if f not in releve]
    if manque:
        raise ValueError(f"Variables manquantes : {manque}")
    clf = model.named_steps["clf"]
    valeurs = pd.DataFrame([{f: releve[f] for f in FEATURES}])[FEATURES]
    z = model.named_steps["scale"].transform(valeurs)[0]
    valeurs_contrib = {f: float(coef * valeur) for f, coef, valeur in zip(FEATURES, clf.coef_[0], z)}
    base = float(clf.intercept_[0])
    logit = base + sum(valeurs_contrib.values())
    ordonnees = dict(sorted(valeurs_contrib.items(), key=lambda item: abs(item[1]), reverse=True))
    # Stabilité numérique de la sigmoïde : évite overflow sur les très grands logits.
    proba = (1.0 / (1.0 + math.exp(-logit))) if logit >= 0 else (math.exp(logit) / (1.0 + math.exp(logit)))
    return {"base": round(base, 3), "contributions": {f: round(v, 3) for f, v in ordonnees.items()},
            "logit": round(logit, 3), "probabilite": round(proba, 4)}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="TP10 — Soumia Abbassi : expliquer une alerte")
    parser.add_argument("--temperature", type=float, default=72.5)
    parser.add_argument("--vibration", type=float, default=6.1)
    parser.add_argument("--charge", type=float, default=85.0)
    parser.add_argument("--heures", type=float, default=15000.0)
    args = parser.parse_args(argv)
    settings = get_settings()
    model = joblib.load(settings.model_path)  # Uniquement depuis un modèle local de confiance.
    _, X_test, _, y_test = split(load_data(settings.data_path))
    coefficients = importance_globale(model)
    permutations = importance_permutation(model, X_test, y_test)
    releve = {"temperature_c": args.temperature, "vibration_mm_s": args.vibration,
              "load_pct": args.charge, "runtime_hours": args.heures}
    resultat = contributions(model, releve)
    print("Coefficients :", coefficients)
    print("Importance par permutation :", permutations)
    print("Relevé :", releve)
    print(f"Base : {resultat['base']:+.3f}")
    for f, v in resultat["contributions"].items():
        print(f"  {f:16s} {v:+.3f}")
    print(f"Logit : {resultat['logit']:+.3f} ; probabilité : {resultat['probabilite']:.4f}")
    print(f"Probabilité du modèle : {model.predict_proba(pd.DataFrame([releve])[FEATURES])[0, 1]:.4f}")
    return resultat


if __name__ == "__main__":
    main()

"""TP10 — Soumia Abbassi : évaluation d'un classifieur de maintenance.

À intégrer dans ``maintai/evaluation.py`` du projet MaintAI pour lancer :
    python -m maintai.evaluation
    python -m maintai.evaluation --cout-panne 10000 --cout-alerte 1500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from maintai.config import get_settings
from maintai.data import load_data, split

SEUILS = [round(i * 0.05, 2) for i in range(1, 20)]


def matrice_confusion(y_vrai, proba, seuil: float) -> dict:
    """Calcule VP, FP, FN, VN ; les scores >= au seuil produisent une alerte."""
    if not 0 <= seuil <= 1:
        raise ValueError("Le seuil doit appartenir à [0, 1]")
    if len(y_vrai) != len(proba):
        raise ValueError("y_vrai et proba doivent avoir la même longueur")
    m = {"vp": 0, "fp": 0, "fn": 0, "vn": 0}
    for y, p in zip(y_vrai, proba):
        if y not in (0, 1):
            raise ValueError("Les étiquettes doivent être 0 ou 1")
        if not 0 <= float(p) <= 1:
            raise ValueError("Les probabilités doivent appartenir à [0, 1]")
        if p >= seuil:
            m["vp" if y == 1 else "fp"] += 1
        else:
            m["fn" if y == 1 else "vn"] += 1
    return m


def metriques(m: dict) -> dict:
    """Calcule rappel, précision, F1 ; 0 quand un dénominateur est nul."""
    nb_pannes = m["vp"] + m["fn"]
    nb_alertes = m["vp"] + m["fp"]
    rappel = m["vp"] / nb_pannes if nb_pannes else 0.0
    precision = m["vp"] / nb_alertes if nb_alertes else 0.0
    f1 = (2 * precision * rappel / (precision + rappel)) if precision + rappel else 0.0
    return {"rappel": round(rappel, 3), "precision": round(precision, 3), "f1": round(f1, 3)}


def cout(m: dict, cout_panne: float, cout_alerte: float) -> float:
    """Coût total : FN * coût d'une panne ratée + FP * coût d'une fausse alerte."""
    if cout_panne < 0 or cout_alerte < 0:
        raise ValueError("Les coûts doivent être positifs ou nuls")
    return m["fn"] * cout_panne + m["fp"] * cout_alerte


def balayer(y_vrai, proba, cout_panne: float, cout_alerte: float, seuils=SEUILS) -> list[dict]:
    """Retourne les performances et le coût pour chaque seuil testé."""
    return [
        {"seuil": s, **(m := matrice_confusion(y_vrai, proba, s)),
         **metriques(m), "cout": cout(m, cout_panne, cout_alerte)}
        for s in seuils
    ]


def meilleur_seuil(lignes: list[dict]) -> dict:
    """Minimise le coût ; à égalité retient le seuil le plus élevé."""
    if not lignes:
        raise ValueError("Aucun seuil évalué")
    return min(lignes, key=lambda ligne: (ligne["cout"], -ligne["seuil"]))


def seuil_theorique(cout_panne: float, cout_alerte: float) -> float:
    """Coût Bayésien sous hypothèse de probabilités correctement calibrées."""
    if cout_panne < 0 or cout_alerte < 0 or cout_panne + cout_alerte == 0:
        raise ValueError("Coûts non négatifs et somme strictement positive requis")
    return cout_alerte / (cout_panne + cout_alerte)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="TP10 — Soumia Abbassi : évaluation par coût")
    parser.add_argument("--cout-panne", type=float, default=10000.0)
    parser.add_argument("--cout-alerte", type=float, default=1500.0)
    args = parser.parse_args(argv)
    settings = get_settings()
    model = joblib.load(settings.model_path)  # Charger uniquement un modèle de confiance.
    _, X_test, _, y_test = split(load_data(settings.data_path))
    probabilites = model.predict_proba(X_test)[:, 1]
    lignes = balayer(list(y_test), list(probabilites), args.cout_panne, args.cout_alerte)
    optimum = meilleur_seuil(lignes)
    print(f"{'seuil':>6} {'VP':>4} {'FP':>4} {'FN':>4} {'VN':>4} {'rappel':>7} {'precision':>9} {'F1':>6} {'cout (DH)':>11}")
    for ligne in lignes:
        marque = "  <- coût minimal" if ligne is optimum else ""
        print(f"{ligne['seuil']:6.2f} {ligne['vp']:4d} {ligne['fp']:4d} {ligne['fn']:4d} {ligne['vn']:4d} "
              f"{ligne['rappel']:7.3f} {ligne['precision']:9.3f} {ligne['f1']:6.3f} {ligne['cout']:11,.0f}{marque}")
    theorie = seuil_theorique(args.cout_panne, args.cout_alerte)
    print(f"Seuil théorique : {theorie:.3f} ; seuil mesuré le moins cher : {optimum['seuil']:.2f}")
    print(f"Pour l'adopter : python -m maintai.train --threshold {optimum['seuil']}")
    resultats = {"cout_panne": args.cout_panne, "cout_alerte": args.cout_alerte,
                "seuil_theorique": round(theorie, 3), "meilleur": optimum, "lignes": lignes}
    dossier = Path(settings.models_dir)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "evaluation.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultats


if __name__ == "__main__":
    main()

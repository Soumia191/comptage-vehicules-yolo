"""Détection de dérive des relevés reçus par l'API MaintAI.

L'écart entre les moyennes est mesuré en écarts-types des données d'entraînement.
Usage : python -m maintai.drift
        python -m maintai.drift --limit 0.3
Code de sortie : 1 si une variable dérive, 0 sinon.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from maintai.config import FEATURES, get_settings
from maintai.data import load_data

LIMIT = 0.5
MIN_ROWS = 30


def mean_shift(reference: pd.Series, current: pd.Series) -> float:
    """Mesure l'écart des moyennes en écarts-types de la référence."""
    difference = abs(current.mean() - reference.mean())
    reference_std = reference.std()

    if reference_std == 0:
        return 0.0 if difference == 0 else float("inf")

    return float(difference / reference_std)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, limit: float = LIMIT) -> dict:
    report = {}
    for feature in FEATURES:
        shift = mean_shift(reference[feature], current[feature])
        report[feature] = {"shift": round(shift, 2), "drift": shift > limit}
    return report


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=FEATURES)
    return pd.read_json(path, lines=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m maintai.drift")
    parser.add_argument("--limit", type=float, default=LIMIT, help="écart toléré, en écarts-types")
    args = parser.parse_args(argv or [])
    settings = get_settings()

    reference = load_data(settings.data_path)
    current = load_predictions(settings.predictions_log)
    if len(current) < MIN_ROWS:
        print(f"{len(current)} relevés reçus : il en faut au moins {MIN_ROWS} pour juger.")
        return 0

    report = drift_report(reference, current, args.limit)
    print(f"{len(current)} relevés reçus, comparés à {len(reference)} relevés d'entraînement")
    for feature, result in report.items():
        status = "DÉRIVE" if result["drift"] else "ok"
        print(f"  {feature:<16} écart {result['shift']:>5.2f}   {status}")

    drifting = [feature for feature, result in report.items() if result["drift"]]
    if drifting:
        print(f"Dérive sur : {', '.join(drifting)}. Vérifiez les capteurs, puis réentraînez si besoin.")
        return 1

    print("Pas de dérive.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
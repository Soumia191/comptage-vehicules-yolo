"""Crée une vidéo synthétique + scène + vérité terrain exacte (pour tester la chaîne sans données réelles).

    python scripts/make_synthetic_video.py --out data/synthetic
    python scripts/run.py --video data/synthetic/synthetic.mp4 --scene data/synthetic/synthetic_scene.json --method baseline
    python scripts/evaluate.py --gt data/synthetic/synthetic_gt_counts.csv --pred outputs/baseline/synthetic \
        --gt-violations data/synthetic/synthetic_gt_violations.csv --gt-speeds data/synthetic/synthetic_gt_speeds.csv
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from vehicle_counter.config import ROOT
from vehicle_counter.synthetic import generate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--name", default="synthetic")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args()
    paths = generate(args.out, name=args.name, duration_s=args.duration, fps=args.fps)
    for k, p in paths.items():
        print(f"{k:14s} {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

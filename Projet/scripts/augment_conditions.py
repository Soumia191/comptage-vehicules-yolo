"""Ajoute à un jeu YOLO des copies « conditions difficiles » d'une partie des images d'ENTRAÎNEMENT
(nuit avec phares, pluie, brouillard, poussière, éblouissement, flou, caméra bas de gamme).

Les étiquettes sont recopiées telles quelles (la dégradation ne déplace pas les véhicules). La
validation n'est pas touchée : elle mesure le modèle sur des images réelles.

    python scripts/augment_conditions.py --data data/finetune/dataset_visdrone --fraction 0.35

Écrit aussi ``data_sans_conditions.yaml`` (mêmes images SANS les copies dégradées) pour entraîner les deux
variantes et mesurer ce que l'augmentation apporte :

    python scripts/train_finetune.py --data <jeu>/data_sans_conditions.yaml --name ft_sans_conditions ...
    python scripts/train_finetune.py --data <jeu>/data.yaml                 --name ft_avec_conditions ...

Reprenable : les copies déjà écrites sont sautées, et ``--budget-s`` arrête proprement au bout d'un
certain temps (relancer la même commande pour continuer). Les copies se reconnaissent à « __cd_ »
dans leur nom ; pour revenir au jeu d'origine, supprimez ces fichiers dans images/train et labels/train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from vehicle_counter.conditions import DEFAULT_WEIGHTS, ConditionSimulator, random_condition

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def _seed(name: str, seed: int) -> int:
    return int(hashlib.md5(f"{seed}:{name}".encode()).hexdigest()[:8], 16)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Dossier du jeu (contient images/train et labels/train)")
    ap.add_argument("--fraction", type=float, default=0.35, help="Part des images d'entraînement copiées")
    ap.add_argument("--conditions", help="Poids, ex. nuit=0.4,pluie=0.3,brouillard=0.3 (défaut : répartition standard)")
    ap.add_argument("--severity", default="0.35,0.9", help="Intervalle de sévérité tiré au hasard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-s", type=float, help="Arrêter après N secondes (relancer pour continuer)")
    args = ap.parse_args()

    root = Path(args.data)
    img_dir, lab_dir = root / "images" / "train", root / "labels" / "train"
    if not img_dir.is_dir() or not lab_dir.is_dir():
        print(f"{root} : images/train ou labels/train introuvable", file=sys.stderr)
        return 1
    weights = DEFAULT_WEIGHTS
    if args.conditions:
        weights = {k.strip(): float(v) for k, v in (x.split("=") for x in args.conditions.split(","))}
    lo, hi = (float(x) for x in args.severity.split(","))

    sources = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXT and "__cd_" not in p.stem)
    chosen = [p for p in sources if (_seed(p.stem, args.seed) % 10_000) / 10_000 < args.fraction]
    t0, done, skipped, stats = time.time(), 0, 0, Counter()
    for p in chosen:
        rng = np.random.default_rng(_seed(p.stem, args.seed))
        cond, sev = random_condition(rng, weights, (lo, hi))
        stem = f"{p.stem}__cd_{cond}"
        out_img, out_lab = img_dir / f"{stem}.jpg", lab_dir / f"{stem}.txt"
        stats[cond] += 1
        if out_img.exists() and out_lab.exists():
            skipped += 1
            continue
        if args.budget_s and time.time() - t0 > args.budget_s:
            print(f"PAUSE : {done} copies écrites, {skipped} déjà présentes — relancez la commande pour continuer")
            return 2
        lab = lab_dir / f"{p.stem}.txt"
        text = lab.read_text(encoding="utf-8") if lab.exists() else ""
        boxes = [tuple(float(v) for v in line.split()[:5]) for line in text.splitlines() if len(line.split()) >= 5]
        img = cv2.imread(str(p))
        if img is None:
            continue
        out = ConditionSimulator(cond, sev, seed=_seed(p.stem, args.seed + 1))(img, boxes)
        cv2.imwrite(str(out_img) + ".tmp.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        Path(str(out_img) + ".tmp.jpg").replace(out_img)
        out_lab.write_text(text, encoding="utf-8")
        done += 1
    # variante sans augmentation : liste des images d'origine (chemins relatifs au dossier du jeu)
    (root / "train_sans_conditions.txt").write_text(
        "".join(f"./images/train/{p.name}\n" for p in sources), encoding="utf-8")
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8")) if (root / "data.yaml").exists() else {}
    if data:
        variant = dict(data, train="train_sans_conditions.txt")
        (root / "data_sans_conditions.yaml").write_text(
            "# Mêmes images que data.yaml, SANS les copies « conditions difficiles » (__cd_)\n"
            + yaml.safe_dump(variant, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {"images_sources": len(sources), "copies": len(chosen), "par_condition": dict(stats),
               "fraction": args.fraction, "severite": [lo, hi], "seed": args.seed}
    (root / "conditions_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TERMINÉ : {done} copies écrites, {skipped} déjà présentes ({len(chosen)} au total)")
    print("Répartition :", dict(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())

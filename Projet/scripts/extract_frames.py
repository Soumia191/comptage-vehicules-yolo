"""Étape 1 du fine-tuning : extraire des images de vos vidéos (1 image par seconde par défaut).

Les vidéos marquées « test » dans annotations/manifest.csv sont IGNORÉES : elles servent à l'évaluation
finale et ne doivent jamais être vues pendant l'entraînement.

Exemples :
    python scripts/extract_frames.py --videos data/videos --out data/finetune/frames
    python scripts/extract_frames.py --videos data/videos/casa_carrefour_01.mp4 --every-s 0.5 --max-per-video 400
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from vehicle_counter.config import ROOT
from vehicle_counter.finetune import extract_frames, load_finetune_config, read_manifest_test_groups, slug

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}


def main() -> int:
    fcfg = load_finetune_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True, help="Vidéos ou dossiers de vidéos")
    ap.add_argument("--out", default=str(ROOT / "data" / "finetune" / "frames"))
    ap.add_argument("--every-s", type=float, default=fcfg["dataset"]["every_s"],
                    help="Une image toutes les N secondes (1 s évite les images quasi identiques)")
    ap.add_argument("--max-per-video", type=int, help="Plafond d'images par vidéo")
    ap.add_argument("--manifest", default=str(ROOT / fcfg["dataset"]["manifest"]))
    ap.add_argument("--include-test", action="store_true",
                    help="Inclure quand même les vidéos de test (déconseillé : fuite de données)")
    args = ap.parse_args()

    videos: list[Path] = []
    for v in args.videos:
        p = Path(v)
        videos += sorted(x for x in p.rglob("*") if x.suffix.lower() in VIDEO_EXT) if p.is_dir() else [p]
    test = set() if args.include_test else read_manifest_test_groups(args.manifest)

    out = Path(args.out)
    total = 0
    for v in videos:
        if slug(v.stem) in test:
            print(f"  ⏭  {v.name} : vidéo de TEST dans le manifeste, ignorée")
            continue
        imgs = extract_frames(v, out, every_s=args.every_s, max_frames=args.max_per_video)
        total += len(imgs)
        print(f"  ✔ {v.name} → {len(imgs)} images  (préfixe {slug(v.stem)}__f…)")
    print(f"\n{total} images dans {out}")
    print("Étape suivante : python scripts/autolabel.py --images", out)
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())

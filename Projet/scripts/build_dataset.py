"""Étape 3 du fine-tuning : fusionner vos images annotées et des jeux publics en un jeu YOLO
(images/{train,val}, labels/{train,val}, data.yaml), avec les classes du projet.

- découpage entraînement / validation PAR VIDÉO (ou séquence), jamais par image ;
- les vidéos « test » du manifeste sont exclues ;
- les classes de chaque source sont converties via config/finetune.yaml (section mapping).

Sources acceptées (combinables, chacune répétable) :
    --yolo DOSSIER        export YOLO : CVAT « YOLO 1.1 », Roboflow « YOLOv8/YOLO11 », pré-annotations
    --ua-detrac XML IMG   UA-DETRAC : DETRAC-Train-Annotations-XML  Insight-MVI_Data (ou DETRAC-train-data)
    --mio-tcd CSV IMG     MIO-TCD localisation : gt_train.csv  train/
    --visdrone DOSSIER    VisDrone2019-DET-train / -val (images/ + annotations/), découpage officiel conservé

Exemples :
    python scripts/build_dataset.py --yolo data/finetune/cvat_export
    python scripts/build_dataset.py --visdrone data/public/VisDrone2019-DET-train --visdrone data/public/VisDrone2019-DET-val
    python scripts/build_dataset.py --yolo data/finetune/cvat_export --yolo data/public/dhaka_ai \\
        --ua-detrac data/public/DETRAC-Train-Annotations-XML data/public/Insight-MVI_Data --max-per-source 3000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from vehicle_counter.config import ROOT
from vehicle_counter.finetune import (ClassMapper, build_dataset, load_finetune_config, read_manifest_test_groups,
                                      read_mio_tcd, read_ua_detrac, read_visdrone, read_yolo_dir)


def main() -> int:
    fcfg = load_finetune_config()
    d = fcfg["dataset"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", action="append", default=[], help="Dossier au format YOLO (répétable)")
    ap.add_argument("--ua-detrac", nargs=2, action="append", default=[], metavar=("XML_DIR", "IMAGES_DIR"))
    ap.add_argument("--mio-tcd", nargs=2, action="append", default=[], metavar=("CSV", "IMAGES_DIR"))
    ap.add_argument("--visdrone", action="append", default=[], help="Dossier VisDrone2019-DET-train / -val (répétable)")
    ap.add_argument("--out", default=str(ROOT / "data" / "finetune" / "dataset"))
    ap.add_argument("--val-ratio", type=float, default=d["val_ratio"])
    ap.add_argument("--seed", type=int, default=d["seed"])
    ap.add_argument("--ua-detrac-stride", type=int, default=d["ua_detrac_stride"],
                    help="1 image sur N dans UA-DETRAC (25 img/s : images voisines quasi identiques)")
    ap.add_argument("--max-per-source", type=int, help="Plafond d'images par source (équilibre local / public)")
    ap.add_argument("--manifest", default=str(ROOT / d["manifest"]))
    ap.add_argument("--drop-empty", action="store_true", help="Ignorer les images sans aucune boîte")
    ap.add_argument("--min-box-px", type=float, default=2.0, help="Boîtes plus petites ignorées (pixels)")
    ap.add_argument("--max-side", type=int, help="Réduire les images plus grandes (ex. 1280 pour VisDrone)")
    args = ap.parse_args()

    if not (args.yolo or args.ua_detrac or args.mio_tcd or args.visdrone):
        ap.error("indiquez au moins une source : --yolo, --ua-detrac, --mio-tcd ou --visdrone")

    mapper = ClassMapper(fcfg["classes"], fcfg["mapping"])
    samples = []
    for folder in args.yolo:
        s = read_yolo_dir(folder, mapper)
        print(f"  YOLO      {folder} : {len(s)} images")
        samples += s
    for xml_dir, img_dir in args.ua_detrac:
        s = read_ua_detrac(xml_dir, img_dir, mapper, stride=args.ua_detrac_stride)
        print(f"  UA-DETRAC {xml_dir} : {len(s)} images (1 sur {args.ua_detrac_stride})")
        samples += s
    for folder in args.visdrone:
        s = read_visdrone(folder, mapper)
        split = s[0].split if s else None
        print(f"  VisDrone  {folder} : {len(s)} images" + (f" (découpage officiel : {split})" if split else ""))
        samples += s
    for csv, img_dir in args.mio_tcd:
        s = read_mio_tcd(csv, img_dir, mapper, limit=args.max_per_source)
        print(f"  MIO-TCD   {csv} : {len(s)} images")
        samples += s

    if mapper.unknown:
        print("\n⚠ Classes sources sans correspondance (ignorées) — ajoutez-les à config/finetune.yaml > mapping :")
        for name, n in mapper.unknown.most_common():
            print(f"    {name!r} : {n} boîtes")
    if mapper.dropped:
        print("  Classes volontairement ignorées :", dict(mapper.dropped))

    test = read_manifest_test_groups(args.manifest)
    stats = build_dataset(samples, args.out, fcfg["classes"], val_ratio=args.val_ratio, seed=args.seed,
                          test_groups=test, max_per_source=args.max_per_source, keep_empty=not args.drop_empty,
                          min_box_px=args.min_box_px, max_side=args.max_side)
    print(f"\nJeu de données : {args.out}")
    print(f"  images  train {stats['images'].get('train', 0)} | val {stats['images'].get('val', 0)}"
          f"  (exclues car vidéos de test : {stats['excluded_test_images']})")
    for split in ("train", "val"):
        print(f"  boîtes {split:5s}", json.dumps(stats["boxes"][split], ensure_ascii=False))
    for name in fcfg["classes"]:
        if not stats["boxes"]["train"].get(name):
            print(f"  ⚠ aucune boîte « {name} » en entraînement : le modèle ne pourra pas l'apprendre.")
    if stats.get("warning"):
        print("  ⚠", stats["warning"])
    for note in stats.get("notes", []):
        print("  ℹ", note)
    print("Étape suivante : python scripts/train_finetune.py --data", Path(args.out) / "data.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())

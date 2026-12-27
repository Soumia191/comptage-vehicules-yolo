"""Étape 2 du fine-tuning : pré-annoter les images avec un grand modèle, puis CORRIGER à la main.

Le modèle « professeur » (yolo26x.pt ou yolo11x.pt de préférence, sur GPU) écrit un .txt YOLO à côté
de chaque image, avec les classes du projet (voiture, moto, bus, camion, triporteur). Il produit aussi
une archive « YOLO 1.1 » à importer dans CVAT pour corriger :
  - boîtes manquantes (petits véhicules, motos, nuit), boîtes en trop, mauvaise classe ;
  - les TRIPORTEURS (et autres classes absentes de COCO) sont à ajouter entièrement à la main.

Exemples :
    python scripts/autolabel.py --images data/finetune/frames --weights yolo26x.pt --device 0
    python scripts/autolabel.py --images data/finetune/frames --weights yolo26s.pt --conf 0.3   # CPU
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from vehicle_counter.config import ROOT
from vehicle_counter.finetune import (IMAGE_EXT, ClassMapper, autolabel, export_cvat_yolo_zip,
                                      load_finetune_config)


def main() -> int:
    fcfg = load_finetune_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "data" / "finetune" / "frames"))
    ap.add_argument("--weights", default="yolo26x.pt", help="Modèle professeur (le plus gros possible)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="auto", help="auto, cpu, 0…")
    ap.add_argument("--overwrite", action="store_true", help="Réécrire les .txt existants (déjà corrigés ?)")
    ap.add_argument("--cvat-zip", default=None, help="Archive CVAT à produire (défaut : <images>/../cvat_preannotations.zip)")
    args = ap.parse_args()

    folder = Path(args.images)
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        print(f"Aucune image dans {folder}", file=sys.stderr)
        return 1
    todo = images if args.overwrite else [p for p in images if not p.with_suffix(".txt").exists()]
    if len(todo) < len(images):
        print(f"{len(images) - len(todo)} images ont déjà un .txt (corrigé ?) : conservées. --overwrite pour tout refaire.")

    mapper = ClassMapper(fcfg["classes"], fcfg["mapping"])
    if todo:
        print(f"Pré-annotation de {len(todo)} images avec {args.weights}…")
        stats = autolabel(todo, args.weights, mapper, conf=args.conf, imgsz=args.imgsz, device=args.device)
        print("Boîtes proposées :", stats or "aucune")
    (folder / "classes.txt").write_text("\n".join(fcfg["classes"]) + "\n", encoding="utf-8")

    zip_path = Path(args.cvat_zip) if args.cvat_zip else folder.parent / "cvat_preannotations.zip"
    export_cvat_yolo_zip(folder, fcfg["classes"], zip_path)
    print(f"\nArchive CVAT : {zip_path}")
    print("""
Correction dans CVAT (gratuit, app.cvat.ai ou Docker) :
  1. Créer un projet avec les étiquettes, DANS CET ORDRE : """ + ", ".join(fcfg["classes"]) + """
  2. Créer une tâche et y déposer les images du dossier ci-dessus.
  3. Actions > Upload annotations > format « YOLO 1.1 » > l'archive ci-dessus.
  4. Corriger image par image (raccourcis : N nouvelle boîte, Suppr effacer, F suivante).
  5. Actions > Export task dataset > « YOLO 1.1 », décompresser dans data/finetune/cvat_export/.
Puis : python scripts/build_dataset.py --yolo data/finetune/cvat_export
(Sans correction, utilisez --yolo """ + str(folder) + """ : c'est de l'auto-apprentissage, gain limité.)""")
    return 0


if __name__ == "__main__":
    sys.exit(main())

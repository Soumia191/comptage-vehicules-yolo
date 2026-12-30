"""Étape 4 du fine-tuning : entraîner YOLO sur le jeu construit par build_dataset.py.

Produit :
    models/<nom>.pt                    les meilleurs poids (copie de runs/finetune/<nom>/weights/best.pt)
    models/<nom>_metrics.json          mAP50, mAP50-95, précision, rappel (validation)
    config/finetuned_<nom>.yaml        config prête pour scripts/run.py (poids + classes du modèle)
    runs/finetune/<nom>/               courbes, matrice de confusion, exemples de prédictions

Vérifiez d'abord que PyTorch voit le GPU :
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

Exemples :
    python scripts/train_finetune.py --data data/finetune/dataset/data.yaml --name ft_yolo26n --device 0
    python scripts/train_finetune.py --data data/finetune/dataset/data.yaml --model yolo26s.pt --epochs 80 --batch -1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from vehicle_counter.config import ROOT
from vehicle_counter.finetune import load_finetune_config, resolve_device, train


def main() -> int:
    fcfg = load_finetune_config()
    t = dict(fcfg["train"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "finetune" / "dataset" / "data.yaml"))
    ap.add_argument("--name", help="Nom du modèle produit (défaut : ft_<modèle de départ>)")
    ap.add_argument("--model", default=t["model"], help="Poids de départ (yolo26n.pt, yolo26s.pt, yolo11s.pt…)")
    ap.add_argument("--epochs", type=int, default=t["epochs"])
    ap.add_argument("--imgsz", type=int, default=t["imgsz"])
    ap.add_argument("--batch", type=int, default=t["batch"], help="-1 = taille auto selon la mémoire GPU")
    ap.add_argument("--patience", type=int, default=t["patience"], help="Arrêt si pas de progrès pendant N époques")
    ap.add_argument("--device", default=t["device"], help="auto, cpu, 0…")
    ap.add_argument("--workers", type=int, default=t["workers"], help="Sous Windows, baissez à 0-2 en cas d'erreur")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        print(f"{data} introuvable : lancez d'abord scripts/build_dataset.py", file=sys.stderr)
        return 1
    names = yaml.safe_load(data.read_text(encoding="utf-8"))["names"]
    classes = [names[k] for k in sorted(names, key=int)] if isinstance(names, dict) else list(names)

    device = resolve_device(args.device)
    if device == "cpu":
        print("⚠ Entraînement sur CPU : très lent. Si vous avez une carte NVIDIA, installez PyTorch CUDA :\n"
              "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n")
    name = args.name or f"ft_{Path(args.model).stem}"
    t.update(model=args.model, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
             patience=args.patience, device=device, workers=args.workers)
    print(f"Entraînement {args.model} → {name} | classes {classes} | device {device}")
    m = train(data, name, t, classes)
    print("\nRésultats en validation :")
    print(json.dumps({k: m[k] for k in ("map50", "map50_95", "precision", "recall", "map50_95_par_classe",
                                     "classes_absentes_en_validation")},
                     indent=2, ensure_ascii=False))
    print(f"\nPoids : {m['weights']}\nConfig : {m['config']}")
    from vehicle_counter.tracking import log_run

    images = list(data.parent.rglob("*.jpg")) + list(data.parent.rglob("*.txt"))   # images et étiquettes
    run_id = log_run({**{k: v for k, v in t.items() if k != "device"}, "device": device, "nom": name,
                      "classes": ",".join(classes)},
                     {k: m[k] for k in ("map50", "map50_95", "precision", "recall") if k in m},
                     data_files=images, artifacts=[m["weights"], m["config"]], run_name=name,
                     tags={"type": "fine-tuning"})
    if run_id:
        print(f"Run MLflow : {run_id}")
    print("Étape suivante (sur les vidéos de TEST) :\n"
          f"    python scripts/run.py --video data/videos/<test>.mp4 --scene config/scenes/<test>.json "
          f"--config {m['config']} --name yolo_finetune\n"
          "    python scripts/compare.py --gt annotations/<test>_gt_counts.csv "
          "--run pre-entraine=outputs/yolo --run fine-tune=outputs/yolo_finetune --baseline outputs/baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())

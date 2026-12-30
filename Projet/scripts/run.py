"""Analyse une vidéo (ou un dossier de vidéos) : comptage, vitesse, alertes.

Exemples :
    python scripts/run.py --video data/videos/demo_parking.mp4            # scène retrouvée automatiquement
    python scripts/run.py --video data/videos/ --weights yolo26s.pt          # chaque vidéo avec SA scène
    python scripts/run.py --video data/videos/demo_parking.mp4 --scene config/scenes/demo_parking.json
    python scripts/run.py --video data/videos/demo_parking.mp4 --scene config/scenes/demo_parking.json --method baseline
    python scripts/run.py --video data/videos/ --scene config/scenes/carrefour.json --weights yolo26s.pt --stride 2
    python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json \
        --config config/finetuned_ft_yolo26n.yaml --name yolo_finetune
"""
import sys

import _bootstrap  # noqa: F401

from vehicle_counter.cli import count_main

if __name__ == "__main__":
    sys.exit(count_main())

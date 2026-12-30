"""Commande trafficvision-count : analyse une vidéo (ou un dossier) — comptage, vitesse, alertes.

Après « pip install -e . », la commande est disponible partout ; scripts/run.py l'appelle aussi.

Exemples :
    python scripts/run.py --video data/videos/demo_parking.mp4            # scène retrouvée automatiquement
    python scripts/run.py --video data/videos/ --weights yolo26s.pt          # chaque vidéo avec SA scène
    python scripts/run.py --video data/videos/demo_parking.mp4 --scene config/scenes/demo_parking.json
    python scripts/run.py --video data/videos/demo_parking.mp4 --scene config/scenes/demo_parking.json --method baseline
    python scripts/run.py --video data/videos/ --scene config/scenes/carrefour.json --weights yolo26s.pt --stride 2
    python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json \
        --config config/finetuned_ft_yolo26n.yaml --name yolo_finetune
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd

from .config import (
    ROOT,
    SceneConfig,
    find_scene_for_video,
    generic_scene_path,
    load_config,
    scene_matches_video,
)
from .pipeline import run_video

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}


def progress_printer(prefix: str):
    state = {"last": -1}

    def cb(done: int, total: int):
        pct = int(100 * done / total) if total else 0
        if pct != state["last"] and pct % 5 == 0:
            state["last"] = pct
            print(f"\r{prefix} {pct:3d}% ({done}/{total} images)", end="", flush=True)

    return cb


def count_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Fichier vidéo ou dossier de vidéos")
    ap.add_argument("--scene", default="auto",
                    help="Fichier JSON de la scène (lignes, feu, homographie). « auto » (défaut) : la scène "
                         "de chaque vidéo est retrouvée dans config/scenes/ (champ « videos » ou nom identique)")
    ap.add_argument("--force-scene", action="store_true",
                    help="Accepter une scène qui ne correspond pas à la vidéo (déconseillé : comptages et vitesses faux)")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--method", choices=["yolo", "baseline"], default="yolo")
    ap.add_argument("--out", default=str(ROOT / "outputs"), help="Dossier racine des résultats")
    ap.add_argument("--name", help="Sous-dossier des résultats (défaut : la méthode). "
                                   "Ex. yolo_pretrained, yolo_finetune, pour les comparer ensuite")
    ap.add_argument("--weights", help="Remplace model.weights (ex. yolo26s.pt, yolo11n.pt)")
    ap.add_argument("--device", help="cpu, 0, 1… (remplace model.device)")
    ap.add_argument("--imgsz", type=int, help="Taille d'entrée YOLO (remplace model.imgsz)")
    ap.add_argument("--stride", type=int, default=1, help="Analyser 1 image sur N (accélère sur CPU)")
    ap.add_argument("--max-frames", type=int, help="Limiter le nombre d'images (tests rapides)")
    ap.add_argument("--start-time", help="Heure réelle du début de la vidéo, ex. 2026-11-20T08:00:00")
    ap.add_argument("--no-video", action="store_true", help="Ne pas écrire la vidéo annotée")
    ap.add_argument("--show", action="store_true", help="Afficher la vidéo pendant le traitement (q pour quitter)")
    ap.add_argument("--sans-ligne", action="store_true",
                    help="Compter sans ligne : chaque véhicule suivi et en mouvement, sur toute l'image "
                         "(utilisé aussi pour une vidéo sans scène connue)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.weights:
        cfg["model"]["weights"] = args.weights
    if args.device:
        cfg["model"]["device"] = args.device
    if args.imgsz:
        cfg["model"]["imgsz"] = args.imgsz
    if args.sans_ligne:
        cfg["counting"]["mode"] = "tracks"
    src = Path(args.video)
    videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT) if src.is_dir() else [src]
    if not videos:
        print(f"Aucune vidéo trouvée dans {src}", file=sys.stderr)
        return 1

    root_out = Path(args.out) / (args.name or args.method)
    all_events, all_viol = [], []
    for v in videos:
        if args.scene == "auto":
            scene_path = find_scene_for_video(v)
            if scene_path is None and args.sans_ligne:
                scene_path = generic_scene_path()
                print(f"\n  {v.name} : aucune scène connue, comptage sans ligne sur toute l'image.")
            elif scene_path is None:
                print(f"\n✖ {v.name} : aucune scène dans config/scenes/ pour cette vidéo. Créez-la avec "
                      f"scripts/calibrate_scene.py (et ajoutez \"videos\": [\"{v.stem}\"] au JSON), "
                      "ou relancez avec --sans-ligne. Vidéo ignorée.", file=sys.stderr)
                continue
        else:
            scene_path = Path(args.scene)
        scene = SceneConfig.load(scene_path)
        generic = bool(json.loads(Path(scene_path).read_text(encoding="utf-8")).get("generique"))
        if not generic and scene_matches_video(scene.name, v) is False and not args.force_scene:
            print(f"\n✖ {v.name} : la scène « {scene.name} » est celle d'une autre caméra "
                  f"(attendue : {find_scene_for_video(v).name}). Lignes et calibration seraient fausses. "
                  "Utilisez --scene auto, ou --force-scene si c'est voulu. Vidéo ignorée.", file=sys.stderr)
            continue
        vcfg = cfg
        scene_weights = json.loads(Path(scene_path).read_text(encoding="utf-8")).get("weights")
        default_cfg = Path(args.config).resolve() == (ROOT / "config" / "default.yaml").resolve()
        # le modèle conseillé par la scène ne remplace jamais un choix explicite (--weights ou --config fine-tuné)
        if scene_weights and not args.weights and default_cfg and args.method == "yolo":
            vcfg = copy.deepcopy(cfg)
            vcfg["model"]["weights"] = scene_weights
            print(f"  modèle conseillé par la scène : {scene_weights}")
        out_dir = root_out / v.stem
        print(f"\n▶ {v.name}  [scène {scene_path.name}]  →  {out_dir}")
        res = run_video(v, scene, vcfg, out_dir, method=args.method, max_frames=args.max_frames,
                        show=args.show, save_video=not args.no_video, start_datetime=args.start_time,
                        stride=args.stride, progress_cb=progress_printer(f"  {args.method}"))
        m = res.meta
        unit = "véhicules (sans ligne)" if m.get("counting_mode") == "tracks" else "franchissements"
        print(f"\n  {m['n_events']} {unit}, {m['n_violations']} alertes, "
              f"{m['processing_fps']} img/s ({m['realtime_factor']}× temps réel)")
        if not res.events.empty:
            summary = res.events.groupby(["line_id", "direction", "class_name"]).size()
            print("  " + summary.to_string().replace("\n", "\n  "))
        all_events.append(res.events)
        all_viol.append(res.violations)

    if not all_events:
        return 1
    if len(videos) > 1:
        pd.concat(all_events, ignore_index=True).to_csv(root_out / "events_all.csv", index=False)
        pd.concat(all_viol, ignore_index=True).to_csv(root_out / "violations_all.csv", index=False)
        print(f"\nFichiers combinés : {root_out / 'events_all.csv'}")
    print(f"\nRésultats : {root_out}")
    return 0


if __name__ == "__main__":
    sys.exit(count_main())

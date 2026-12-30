"""Banc d'essai temps réel : vitesse de traitement ET qualité du comptage pour plusieurs réglages.

Le critère d'acceptation demande ≥ 25 img/s. Ce script mesure, sur VOTRE machine, le débit
effectif (images de vidéo couvertes par seconde de calcul) de plusieurs réglages — modèle,
taille d'entrée, 1 image sur N, CPU / GPU, export OpenVINO — et, si la vérité terrain de la
vidéo existe (annotations/<vidéo>_gt_counts.csv), le F1 des franchissements et le WAPE pour
vérifier que l'accélération ne dégrade pas le comptage.

    python scripts/benchmark.py --video data/videos/demo_carrefour_feu.mp4
    python scripts/benchmark.py --video data/videos/demo_carrefour_feu.mp4 --device 0      # GPU NVIDIA
    python scripts/benchmark.py --video data/videos/demo_carrefour_feu.mp4 --openvino      # CPU Intel
    python scripts/benchmark.py --video ... --configs yolo26n.pt:640:1 yolo26n.pt:480:2

Produit reports/benchmark/benchmark_<vidéo>.md et .csv.
"""
from __future__ import annotations

import argparse
import copy
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from vehicle_counter.config import ROOT, SceneConfig, find_scene_for_video, load_config
from vehicle_counter.evaluation import evaluate_counts, load_csv
from vehicle_counter.pipeline import run_video

DEFAULT_CONFIGS = ["yolo26n.pt:640:1", "yolo26n.pt:640:2", "yolo26n.pt:640:3", "yolo26n.pt:480:2",
                   "yolo26s.pt:640:1", "yolo26s.pt:640:2"]


def machine_label(device: str | None) -> str:
    cpu = platform.processor() or platform.machine()
    try:
        import os
        cpu += f", {os.cpu_count()} cœurs logiques"
    except Exception:  # noqa: BLE001
        pass
    if device not in (None, "cpu"):
        try:
            import torch
            if torch.cuda.is_available():
                return f"GPU {torch.cuda.get_device_name(0)} ({cpu})"
        except Exception:  # noqa: BLE001
            pass
    return f"CPU {cpu}"


def export_openvino(weights: str) -> str | None:
    try:
        from ultralytics import YOLO

        from vehicle_counter.detector import resolve_weights
        out = YOLO(resolve_weights(weights)).export(format="openvino", imgsz=640, verbose=False)
        return str(out)
    except Exception as exc:  # noqa: BLE001
        print(f"  export OpenVINO impossible ({exc}) — `pip install openvino` (CPU Intel)")
        return None


def md_table(df: pd.DataFrame) -> str:
    """Tableau Markdown sans dépendance (pandas.to_markdown exige « tabulate »)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--scene", help="JSON de la scène (défaut : retrouvée automatiquement)")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="poids:imgsz:stride (défaut : 6 réglages représentatifs)")
    ap.add_argument("--device", help="cpu, 0 (premier GPU)… ")
    ap.add_argument("--openvino", action="store_true", help="ajoute yolo26n exporté en OpenVINO (CPU Intel)")
    ap.add_argument("--max-frames", type=int, help="limiter la durée testée (images)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "benchmark"))
    args = ap.parse_args()

    video = Path(args.video)
    scene_path = Path(args.scene) if args.scene else find_scene_for_video(video)
    if scene_path is None:
        print("Aucune scène pour cette vidéo : utilisez --scene.", file=sys.stderr)
        return 1
    scene = SceneConfig.load(scene_path)
    base = load_config()
    gt_path = ROOT / "annotations" / f"{video.stem}_gt_counts.csv"
    gt = load_csv(gt_path, ["video", "line_id", "direction", "timestamp_s"]) if gt_path.exists() else None
    if gt is not None and args.max_frames:
        print("  --max-frames : la qualité n'est pas évaluée (vérité terrain sur toute la vidéo).")
        gt = None

    configs = list(args.configs)
    if args.openvino:
        ov = export_openvino("yolo26n.pt")
        if ov:
            configs += [f"{ov}:640:1", f"{ov}:640:2"]

    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="bench_"))
    try:
        for i, c in enumerate(configs):
            weights, imgsz, stride = c.rsplit(":", 2)
            cfg = copy.deepcopy(base)
            cfg["model"].update(weights=weights, imgsz=int(imgsz))
            if args.device:
                cfg["model"]["device"] = args.device
            print(f"▶ {Path(weights).name}  imgsz={imgsz}  1 image sur {stride} …", flush=True)
            res = run_video(video, scene, cfg, tmp / str(i), stride=int(stride), save_video=False,
                            max_frames=args.max_frames)
            m = res.meta
            row = {"modèle": Path(weights).name, "imgsz": int(imgsz), "1 image sur": int(stride),
                   "img/s effectifs": m["processing_fps"], "× temps réel": m["realtime_factor"],
                   "≥ 25 img/s": "✅" if (m["processing_fps"] or 0) >= 25 else "❌",
                   "franchissements": m["n_events"]}
            if gt is not None:
                ev = evaluate_counts(res.events, gt, base["aggregation"]["interval_s"],
                                     base["acceptance"]["tolerance_s"])
                row["F1"] = round(ev["crossing"]["f1"], 3)
                row["WAPE"] = round(ev["wape"], 3)
            rows.append(row)
            print(f"   {row}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"benchmark_{video.stem}.csv", index=False)
    lines = [f"# Banc d'essai temps réel — {video.stem}", "",
             f"- Machine : {machine_label(args.device)}",
             f"- Vidéo : {video.name} ({res.meta['video_info']['fps']:.1f} img/s, "
             f"{res.meta['video_info']['width']}×{res.meta['video_info']['height']})",
             "- Débit **effectif** = images de la vidéo couvertes par seconde de calcul "
             "(avec « 1 image sur 2 », chaque image analysée couvre 2 images de la vidéo).",
             f"- Qualité : {'F1 des franchissements et WAPE contre ' + gt_path.name if gt is not None else 'pas de vérité terrain pour cette vidéo'}.",
             "", md_table(df), ""]
    best = df[df["≥ 25 img/s"] == "✅"]
    if gt is not None and len(best):
        # le réglage le MOINS agressif qui tient le temps réel sans perdre de F1 : sauter des images ou
        # réduire la résolution peut faire manquer motos, véhicules lointains et alertes, que le F1
        # d'une seule vidéo ne mesure pas
        top = best[best["F1"] >= best["F1"].max() - 1e-9]
        b = top.sort_values(["1 image sur", "imgsz"], ascending=[True, False]).iloc[0]
        lines.append(f"**Réglage conseillé** : {b['modèle']}, imgsz {b['imgsz']}, 1 image sur {b['1 image sur']} "
                     f"→ {b['img/s effectifs']} img/s, F1 {b['F1']} (le moins agressif qui tient 25 img/s "
                     "sans perte de F1). À confirmer sur les vidéos de réglage, pas sur celles de test.")
    elif len(best):
        b = best.sort_values("img/s effectifs", ascending=False).iloc[0]
        lines.append(f"**Réglages ≥ 25 img/s** : par ex. {b['modèle']}, imgsz {b['imgsz']}, 1 image sur "
                     f"{b['1 image sur']} ({b['img/s effectifs']} img/s).")
    else:
        lines.append("**Aucun réglage n'atteint 25 img/s sur cette machine** : essayez `--device 0` (GPU) "
                     "ou `--openvino` (CPU Intel), ou un « 1 image sur N » plus grand.")
    (out / f"benchmark_{video.stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

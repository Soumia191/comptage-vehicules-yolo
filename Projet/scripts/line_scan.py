"""Image de « balayage de ligne » : aide rapide à l'annotation et au contrôle des comptages.

Pour chaque ligne de comptage de la scène, on prélève à chaque image les pixels situés sur la
ligne et on les empile dans le temps : l'axe horizontal est le temps, l'axe vertical la position
le long de la ligne. Chaque véhicule qui franchit la ligne laisse une « trace » ; il suffit de
compter les traces (et de lire leur instant sur la graduation) au lieu de regarder toute la vidéo.

Les franchissements détectés par le système (events.csv) peuvent être superposés : un repère
sous chaque trace = véhicule compté ; une trace sans repère = oubli ; un repère sans trace =
fausse détection. Très utile pour vérifier une vidéo de nuit ou un trafic dense.

    python scripts/line_scan.py --video data/videos/demo_carrefour_feu.mp4
    python scripts/line_scan.py --video data/videos/ma_video.mp4 --events outputs/yolo/ma_video/events.csv

Produit reports/line_scan/<vidéo>_<ligne>.png (scène retrouvée automatiquement, ou --scene).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from vehicle_counter.config import ROOT, SceneConfig, find_scene_for_video

BAND = 9           # épaisseur (pixels) de la bande prélevée de part et d'autre de la ligne
PX_PER_S = 40      # largeur de l'image : 40 colonnes par seconde de vidéo


def sample_line(frame: np.ndarray, a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Moyenne d'une bande de BAND pixels perpendiculaire à la ligne, n points le long de la ligne."""
    d = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    nrm = np.array([-d[1], d[0]])
    s = np.linspace(0, 1, n)[:, None]
    pts = a + s * (b - a)
    acc = np.zeros((n, 3), np.float32)
    for k in np.linspace(-(BAND // 2), BAND // 2, BAND):
        q = pts + k * nrm
        mx = q[:, 0].astype(np.float32).reshape(1, -1)
        my = q[:, 1].astype(np.float32).reshape(1, -1)
        acc += cv2.remap(frame, mx, my, cv2.INTER_LINEAR)[0].astype(np.float32)
    return (acc / BAND).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--scene", help="JSON de la scène (défaut : retrouvée automatiquement)")
    ap.add_argument("--events", help="events.csv à superposer (franchissements détectés)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "line_scan"))
    args = ap.parse_args()

    video = Path(args.video)
    scene_path = Path(args.scene) if args.scene else find_scene_for_video(video)
    if scene_path is None:
        print("Aucune scène pour cette vidéo : utilisez --scene.", file=sys.stderr)
        return 1
    scene = SceneConfig.load(scene_path)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / PX_PER_S)))
    lines = {ln.id: ln.to_pixels(w, h) for ln in scene.counting_lines}
    lens = {k: int(max(60, min(400, np.linalg.norm(b - a)))) for k, (a, b) in lines.items()}
    cols: dict[str, list[np.ndarray]] = {k: [] for k in lines}
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            _, frame = cap.retrieve()
            for k, (a, b) in lines.items():
                cols[k].append(sample_line(frame, a.astype(float), b.astype(float), lens[k]))
        i += 1
    duration = i / fps
    ev = pd.read_csv(args.events) if args.events and Path(args.events).exists() else pd.DataFrame()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, c in cols.items():
        img = np.stack(c, axis=1)                                     # (n, T, 3)
        n, tw = img.shape[:2]
        canvas = np.full((n + 70, tw + 20, 3), 255, np.uint8)
        canvas[10:10 + n, 10:10 + tw] = img
        sec_px = tw / max(duration, 1e-6)
        for s in range(0, int(duration) + 1):
            x = int(10 + s * sec_px)
            big = s % 5 == 0
            cv2.line(canvas, (x, 10 + n), (x, 10 + n + (10 if big else 5)), (60, 60, 60), 1)
            if big:
                cv2.putText(canvas, f"{s}s", (x - 8, 10 + n + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1)
        if len(ev):
            for _, r in ev[ev["line_id"] == k].iterrows():
                x = int(10 + r["timestamp_s"] * sec_px)
                col = (0, 160, 0) if r["direction_sign"] > 0 else (200, 90, 0)
                cv2.drawMarker(canvas, (x, 10 + n + 40), col, cv2.MARKER_TRIANGLE_UP, 10, 2)
        legend = f"{video.stem} - ligne {k} - temps de gauche a droite"
        if len(ev):
            legend += " - triangles : vehicules comptes (vert = sens pos, orange = sens neg)"
        cv2.putText(canvas, legend, (10, n + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1)
        path = out_dir / f"{video.stem}_{k}.png"
        cv2.imwrite(str(path), canvas)
        n_ev = int((ev["line_id"] == k).sum()) if len(ev) else 0
        print(f"{path}  ({duration:.0f} s, {n_ev} franchissements superposés)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

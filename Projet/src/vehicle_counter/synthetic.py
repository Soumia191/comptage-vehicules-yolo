"""Génération d'une vidéo synthétique avec vérité terrain exacte (tests et démonstration).

Deux voies (descendante à gauche, montante à droite), des véhicules rectangulaires de couleur,
un feu tricolore dessiné en haut à droite (rouge pendant ``red_intervals``). La vérité terrain
(franchissements, infractions, vitesses) est calculée analytiquement.

Remarque : YOLO ne reconnaît pas ces rectangles comme des voitures ; cette vidéo sert à tester
la chaîne complète avec la baseline MOG2, la lecture HSV du feu et l'évaluation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .video_io import open_writer

ROAD_WIDTH_M = 7.0  # deux voies de 3,5 m


@dataclass
class _Vehicle:
    lane: str          # "down" | "up"
    spawn_s: float
    speed_px_s: float
    color: tuple[int, int, int]


def default_vehicles() -> list[_Vehicle]:
    colors = [(60, 60, 230), (230, 200, 60), (60, 220, 230), (240, 240, 240), (200, 80, 200), (80, 200, 80)]
    down = [(0.6, 180), (3.5, 220), (6.5, 160), (10.5, 250), (14.5, 200)]
    up = [(1.8, 200), (5.2, 170), (8.6, 230), (12.4, 190), (15.6, 210)]
    vs = [_Vehicle("down", s, v, colors[i % 6]) for i, (s, v) in enumerate(down)]
    vs += [_Vehicle("up", s, v, colors[(i + 3) % 6]) for i, (s, v) in enumerate(up)]
    return vs


def generate(out_dir: str | Path, name: str = "synthetic", duration_s: float = 20.0, fps: float = 25.0,
             size: tuple[int, int] = (640, 360), red_intervals: list[tuple[float, float]] | None = None,
             grace_s: float = 0.5, seed: int = 0) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = size
    red_intervals = red_intervals or [(8.0, 13.0)]
    rng = np.random.default_rng(seed)
    road_x1, road_x2 = int(0.2 * W), int(0.8 * W)
    m_per_px = ROAD_WIDTH_M / (road_x2 - road_x1)
    vw, vh = int(0.08 * W), int(0.14 * H)
    lane_x = {"down": 0.35 * W, "up": 0.65 * W}
    count_y, stop_y = 0.5 * H, 0.6 * H
    vehicles = default_vehicles()

    # Image de fond
    bg = np.full((H, W, 3), (60, 120, 60), np.uint8)
    bg[:, road_x1:road_x2] = (85, 85, 85)
    for y in range(0, H, 40):
        cv2.line(bg, (W // 2, y), (W // 2, y + 20), (230, 230, 230), 2)
    light_box = (int(0.88 * W), int(0.05 * H), int(0.96 * W), int(0.38 * H))

    def is_red(t: float) -> bool:
        return any(a <= t < b for a, b in red_intervals)

    def center_y(v: _Vehicle, t: float) -> float:
        dt = t - v.spawn_s
        if v.lane == "down":
            return -vh / 2 + v.speed_px_s * dt
        return H + vh / 2 - v.speed_px_s * dt

    video_path = out_dir / f"{name}.mp4"
    writer = open_writer(video_path, fps, (W, H))
    n = int(duration_s * fps)
    for i in range(n):
        t = i / fps
        img = bg.copy()
        for v in vehicles:
            if t < v.spawn_s:
                continue
            cy = center_y(v, t)
            if cy < -vh or cy > H + vh:
                continue
            x1, y1 = int(lane_x[v.lane] - vw / 2), int(cy - vh / 2)
            cv2.rectangle(img, (x1, y1), (x1 + vw, y1 + vh), v.color, -1)
            cv2.rectangle(img, (x1 + 6, y1 + vh // 4), (x1 + vw - 6, y1 + vh // 2), (40, 40, 40), -1)
        bx1, by1, bx2, by2 = light_box
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        r = (bx2 - bx1) // 3
        cx = (bx1 + bx2) // 2
        red, green = is_red(t), not is_red(t)
        cv2.circle(img, (cx, by1 + (by2 - by1) // 6), r, (0, 0, 255) if red else (40, 40, 60), -1)
        cv2.circle(img, (cx, by1 + (by2 - by1) // 2), r, (40, 50, 60), -1)
        cv2.circle(img, (cx, by1 + 5 * (by2 - by1) // 6), r, (0, 255, 0) if green else (40, 60, 40), -1)
        noise = rng.normal(0, 2.0, img.shape).astype(np.int16)
        writer.write(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    writer.release()

    # Vérité terrain analytique
    rows_c, rows_v, rows_s = [], [], []
    for v in vehicles:
        dist_count = (count_y + vh / 2) if v.lane == "down" else (H + vh / 2 - count_y)
        t_count = v.spawn_s + dist_count / v.speed_px_s
        if t_count < duration_s:
            direction = "descendant" if v.lane == "down" else "montant"
            rows_c.append([name, "L1", direction, "vehicule", round(t_count, 3)])
            rows_s.append([name, "L1", round(t_count, 3), round(v.speed_px_s * m_per_px * 3.6, 2)])
        if v.lane == "up":
            t_stop = v.spawn_s + (H + vh / 2 - stop_y) / v.speed_px_s
            red_since = next((t_stop - a for a, b in red_intervals if a <= t_stop < b), None)
            if t_stop < duration_s and red_since is not None and red_since >= grace_s:
                rows_v.append([name, "feu_rouge", round(t_stop, 3)])

    paths = {"video": video_path}
    paths["gt_counts"] = out_dir / f"{name}_gt_counts.csv"
    pd.DataFrame(rows_c, columns=["video", "line_id", "direction", "class_name", "timestamp_s"]).to_csv(
        paths["gt_counts"], index=False)
    paths["gt_violations"] = out_dir / f"{name}_gt_violations.csv"
    pd.DataFrame(rows_v, columns=["video", "type", "timestamp_s"]).to_csv(paths["gt_violations"], index=False)
    paths["gt_speeds"] = out_dir / f"{name}_gt_speeds.csv"
    pd.DataFrame(rows_s, columns=["video", "line_id", "timestamp_s", "speed_kmh"]).to_csv(
        paths["gt_speeds"], index=False)

    scene = {
        "name": name,
        "description": "Scène synthétique générée par scripts/make_synthetic_video.py",
        "anchor": "center",
        "counting_lines": [{"id": "L1", "p1": [0.2, 0.5], "p2": [0.8, 0.5],
                            "pos_name": "descendant", "neg_name": "montant"}],
        "stop_line": {"id": "arret", "p1": [0.5, 0.6], "p2": [0.8, 0.6], "pos_name": "descendant",
                      "neg_name": "montant", "violation_direction": "neg"},
        "traffic_light": {"mode": "hsv", "roi": [light_box[0] / W, light_box[1] / H, light_box[2] / W, light_box[3] / H]},
        "homography": {"image_points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                       "world_points": [[0, 0], [W * m_per_px, 0], [W * m_per_px, H * m_per_px], [0, H * m_per_px]]},
        "speed_limit_kmh": None,
    }
    paths["scene"] = out_dir / f"{name}_scene.json"
    paths["scene"].write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths

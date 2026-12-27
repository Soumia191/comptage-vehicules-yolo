"""Calibration de la vitesse en 4 clics.

L'utilisateur clique les 4 coins d'un rectangle **au sol** (dans l'ordre, en faisant le tour) et donne
ses deux dimensions en mètres : côté 1→2 (largeur) et côté 2→3 (longueur). On en déduit l'homographie
image → sol utilisée par :class:`vehicle_counter.speed.SpeedEstimator` (vitesse calibrée).

* page caméra : la calibration accompagne la session en direct ;
* page d'une analyse : elle est enregistrée pour la vidéo (``instance/calibrations/video_<id>.json``) et
  toute nouvelle analyse de cette vidéo l'utilise.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from flask import current_app

from vehicle_counter.config import HomographySpec

MIN_SIDE_M, MAX_SIDE_M = 0.5, 500.0


def parse_calibration(form, prefix: str = "c") -> dict | None:
    """Lit 4 points normalisés (``c_x1``…``c_y4``) et deux longueurs (``c_largeur``, ``c_longueur``).

    Renvoie ``None`` si aucune calibration n'est envoyée, lève ``ValueError`` (message pour l'utilisateur)
    si elle est incomplète ou incohérente.
    """
    if not form.get(f"{prefix}_largeur"):
        return None
    try:
        pts = [(float(form[f"{prefix}_x{i}"]), float(form[f"{prefix}_y{i}"])) for i in range(1, 5)]
        width_m = float(str(form[f"{prefix}_largeur"]).replace(",", "."))
        length_m = float(str(form[f"{prefix}_longueur"]).replace(",", "."))
    except (KeyError, TypeError, ValueError):
        raise ValueError("Calibration incomplète : cliquez les 4 coins et donnez les deux longueurs.") from None
    if not all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pts):
        raise ValueError("Calibration : les 4 points doivent être dans l'image.")
    if not (MIN_SIDE_M <= width_m <= MAX_SIDE_M and MIN_SIDE_M <= length_m <= MAX_SIDE_M):
        raise ValueError(f"Calibration : les longueurs doivent être entre {MIN_SIDE_M:g} et {MAX_SIDE_M:g} m.")
    check_quadrilateral(pts)
    return {"image_points": [[round(x, 5), round(y, 5)] for x, y in pts],
            "world_points": [[0.0, 0.0], [width_m, 0.0], [width_m, length_m], [0.0, length_m]],
            "largeur_m": width_m, "longueur_m": length_m}


def check_quadrilateral(pts) -> None:
    """Quadrilatère convexe, non aplati, points cliqués en faisant le tour."""
    p = np.asarray(pts, dtype=float)
    cross = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        u, v = b - a, c - b
        cross.append(float(u[0] * v[1] - u[1] * v[0]))
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        raise ValueError("Calibration : cliquez les 4 coins dans l'ordre, en faisant le tour du rectangle "
                         "(sans croiser les côtés).")
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 0.002:
        raise ValueError("Calibration : le rectangle est trop petit dans l'image, choisissez une zone plus grande.")


def homography_spec(data: dict | None) -> HomographySpec | None:
    if not data:
        return None
    return HomographySpec.from_dict({"image_points": data["image_points"], "world_points": data["world_points"]})


# ----------------------------------------------------------------------------- calibration d'une vidéo
def _calib_dir() -> Path:
    d = Path(current_app.config.get("CALIBRATION_DIR") or Path(current_app.instance_path) / "calibrations")
    d.mkdir(parents=True, exist_ok=True)
    return d


def video_calibration_path(video_id: int) -> Path:
    return _calib_dir() / f"video_{int(video_id)}.json"


def load_video_calibration(video_id: int) -> dict | None:
    p = video_calibration_path(video_id)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_video_calibration(video_id: int, data: dict) -> None:
    video_calibration_path(video_id).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def delete_video_calibration(video_id: int) -> bool:
    p = video_calibration_path(video_id)
    if p.exists():
        p.unlink()
        return True
    return False


def calibration_frame(video_path: str | Path, at_s: float = 1.0, max_width: int = 1280) -> bytes | None:
    """Image JPEG de la vidéo (vers ``at_s`` secondes) sur laquelle on clique les 4 coins."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target = int(at_s * fps)
        if n:
            target = min(target, max(0, n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            return None
    finally:
        cap.release()
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None

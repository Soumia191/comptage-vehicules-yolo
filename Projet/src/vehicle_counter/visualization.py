"""Dessin des lignes, boîtes, vitesses, état du feu et compteurs sur la vidéo annotée."""
from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from .config import LineSpec, SceneConfig
from .geometry import positive_normal
from .objects import TrackedObject
from .traffic_light import LightState

CLASS_COLORS = {
    "voiture": (255, 170, 0),
    "moto": (0, 200, 255),
    "bus": (180, 80, 255),
    "camion": (60, 200, 60),
    "triporteur": (0, 140, 255),
    "vehicule": (255, 255, 255),
}
LIGHT_COLORS = {
    LightState.RED: (0, 0, 255),
    LightState.YELLOW: (0, 200, 255),
    LightState.GREEN: (0, 220, 0),
    LightState.UNKNOWN: (160, 160, 160),
}


def _color(cls: str) -> tuple[int, int, int]:
    return CLASS_COLORS.get(cls, (200, 200, 200))


def ascii_text(txt: str) -> str:
    """OpenCV ne sait pas dessiner les accents : « entrée » devient « entree »."""
    return unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode("ascii")


def _text(img, txt, org, scale=0.5, color=(255, 255, 255), thick=1, bg=(0, 0, 0)):
    txt = ascii_text(txt)
    (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + base), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_line(img: np.ndarray, line: LineSpec, color=(0, 255, 255), counts: dict | None = None,
              thickness: int = 2) -> None:
    """Ligne + flèche indiquant le sens « pos » + compteurs par sens."""
    h, w = img.shape[:2]
    a, b = line.to_pixels(w, h)
    cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, thickness, cv2.LINE_AA)
    mid = (a + b) / 2
    n = positive_normal(a, b)
    tip = mid + n * max(25, 0.04 * w)
    cv2.arrowedLine(img, tuple(mid.astype(int)), tuple(tip.astype(int)), color, 2, cv2.LINE_AA, tipLength=0.3)
    label = line.id
    if counts is not None:
        label += f"  {line.pos_name}: {counts.get((line.id, line.pos_name), 0)}" \
                 f"  |  {line.neg_name}: {counts.get((line.id, line.neg_name), 0)}"
    _text(img, label, (a[0] + 5, a[1] - 8), 0.5, color)


def blur_boxes(img: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> None:
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        roi = img[y1:y2, x1:x2]
        k = max(5, (min(x2 - x1, y2 - y1) // 3) | 1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def draw_frame(frame: np.ndarray, scene: SceneConfig, objects: list[TrackedObject],
               class_of, speed_of, counts_by_line: dict, totals_by_class: dict,
               light_state: LightState | None = None, light_roi_px=None,
               flagged_ids: set[int] | None = None, persons: list | None = None,
               blur_persons: bool = False, t: float = 0.0, method: str = "",
               approx_speed: bool = False) -> np.ndarray:
    img = frame.copy()
    if blur_persons and persons:
        blur_boxes(img, persons)
    flagged_ids = flagged_ids or set()

    for line in scene.counting_lines:
        draw_line(img, line, (0, 255, 255), counts_by_line)
    if scene.stop_line is not None:
        col = LIGHT_COLORS.get(light_state or LightState.UNKNOWN)
        draw_line(img, scene.stop_line, col, None, thickness=3)

    for obj in objects:
        x1, y1, x2, y2 = map(int, obj.bbox)
        cls = class_of(obj.track_id) if class_of else obj.class_name
        col = (0, 0, 255) if obj.track_id in flagged_ids else _color(cls)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if obj.track_id in flagged_ids else 2)
        label = f"#{obj.track_id} {cls}"
        v = speed_of(obj.track_id) if speed_of else None
        if v is not None:
            label += f" {'~' if approx_speed else ''}{v:.0f} km/h"   # ~ : vitesse approximative (sans calibration)
        _text(img, label, (x1, max(15, y1 - 5)), 0.45, (255, 255, 255), 1, col)

    if light_roi_px is not None:
        x1, y1, x2, y2 = light_roi_px
        cv2.rectangle(img, (x1, y1), (x2, y2), LIGHT_COLORS.get(light_state, (160, 160, 160)), 2)

    # Panneau récapitulatif
    lines_txt = [f"{method}  t={t:6.1f}s"]
    if light_state is not None and scene.traffic_light.mode != "none":
        lines_txt.append(f"Feu : {light_state.value}")
    total = sum(totals_by_class.values())
    lines_txt.append(f"Total compte : {total}")
    for cls, n in sorted(totals_by_class.items()):
        lines_txt.append(f"  {cls} : {n}")
    y = 22
    for txt in lines_txt:
        _text(img, txt, (10, y), 0.55, (255, 255, 255), 1, (40, 40, 40))
        y += 22
    if flagged_ids:
        _text(img, "ALERTE INFRACTION", (10, y + 6), 0.7, (255, 255, 255), 2, (0, 0, 200))
    return img

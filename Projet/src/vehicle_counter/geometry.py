"""Fonctions géométriques : côté d'une ligne, franchissement de segment, homographie."""
from __future__ import annotations

import cv2
import numpy as np


def cross2d(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def side_of_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """> 0 : côté « pos » (gauche→droite du vecteur a→b en repère image), < 0 : côté « neg »."""
    return cross2d(b - a, p - a)


def sign(x: float, eps: float = 1e-9) -> int:
    if x > eps:
        return 1
    if x < -eps:
        return -1
    return 0


def path_crosses_segment(p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray) -> int:
    """Le déplacement p → q traverse-t-il le segment [a, b] ?

    Retourne +1 (passage neg → pos), -1 (pos → neg) ou 0 (pas de franchissement).
    Le segment est traversé si p et q sont de part et d'autre de la droite (a, b) **et**
    si a et b sont de part et d'autre (ou sur) la droite (p, q).
    """
    s_p, s_q = sign(side_of_line(p, a, b)), sign(side_of_line(q, a, b))
    if s_p == 0 or s_q == 0 or s_p == s_q:
        return 0
    d_a, d_b = side_of_line(a, p, q), side_of_line(b, p, q)
    if d_a * d_b > 0:
        return 0  # on passe à côté du segment (au-delà d'une extrémité)
    return s_q


def positive_normal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vecteur unitaire pointant vers le côté « pos » de la ligne (pour dessiner la flèche)."""
    d = b - a
    n = np.array([-d[1], d[0]], dtype=float)
    norm = np.linalg.norm(n)
    return n / norm if norm > 0 else n


def anchor_point(bbox: tuple[float, float, float, float], anchor: str = "bottom_center") -> np.ndarray:
    """Point représentatif d'un véhicule. ``bottom_center`` = point de contact avec le sol
    (adapté aux vues en perspective), ``center`` = centre de la boîte (vue de dessus)."""
    x1, y1, x2, y2 = bbox
    if anchor == "center":
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
    return np.array([(x1 + x2) / 2.0, float(y2)])


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_containment(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    """Part de la boîte ``inner`` recouverte par ``outer`` (1 = entièrement à l'intérieur)."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return ix * iy / area if area > 0 else 0.0


class Homography:
    """Passage pixels → mètres au sol à partir de 4 correspondances."""

    def __init__(self, image_points_px: np.ndarray, world_points_m: np.ndarray):
        src = np.asarray(image_points_px, dtype=np.float32).reshape(4, 2)
        dst = np.asarray(world_points_m, dtype=np.float32).reshape(4, 2)
        self.matrix = cv2.getPerspectiveTransform(src, dst)

    def to_world(self, points_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.matrix).reshape(-1, 2)

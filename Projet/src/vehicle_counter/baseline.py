"""Baseline : soustraction de fond MOG2 + contours + suivi par plus proche centroïde.

C'est la méthode la plus simple (aucun apprentissage, pas de classe). Elle utilise exactement
les mêmes lignes, le même compteur et les mêmes sorties que le système YOLO, ce qui rend la
comparaison équitable. Ses faiblesses attendues : véhicules arrêtés absorbés par le fond,
véhicules proches fusionnés en un seul blob, ombres et changements de lumière.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .objects import TrackedObject


class CentroidTracker:
    """Association image à image par distance entre centroïdes (algorithme hongrois)."""

    def __init__(self, max_distance: float, max_missed: int = 8):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, dict] = {}  # id -> {"centroid", "bbox", "missed"}

    def update(self, bboxes: list[tuple[float, float, float, float]]) -> list[tuple[int, tuple]]:
        cents = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in bboxes], dtype=float).reshape(-1, 2)
        ids = list(self._tracks)
        assigned: dict[int, int] = {}  # index détection -> id
        if ids and len(bboxes):
            prev = np.array([self._tracks[i]["centroid"] for i in ids])
            cost = np.linalg.norm(prev[:, None, :] - cents[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] <= self.max_distance:
                    assigned[c] = ids[r]
        matched_ids = set(assigned.values())
        for tid in ids:
            if tid not in matched_ids:
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.max_missed:
                    del self._tracks[tid]
        out = []
        for j, bbox in enumerate(bboxes):
            tid = assigned.get(j)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
            self._tracks[tid] = {"centroid": cents[j], "bbox": bbox, "missed": 0}
            out.append((tid, bbox))
        return out


class BackgroundSubtractionTracker:
    name = "baseline:mog2"

    def __init__(self, frame_width: int, frame_height: int, history: int = 500, var_threshold: float = 16,
                 min_area_ratio: float = 0.002, max_match_distance_ratio: float = 0.08,
                 max_missed_frames: int = 8, warmup_frames: int = 25, **_):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=int(history),
                                                             varThreshold=float(var_threshold),
                                                             detectShadows=True)
        diag = float(np.hypot(frame_width, frame_height))
        self.min_area = min_area_ratio * frame_width * frame_height
        self.tracker = CentroidTracker(max_distance=max_match_distance_ratio * diag,
                                       max_missed=max_missed_frames)
        k = max(3, int(round(diag / 300)) | 1)  # noyaux proportionnels à la résolution
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k))
        self.warmup_frames = warmup_frames
        self._frame_idx = 0
        self.last_mask: np.ndarray | None = None

    def update(self, frame: np.ndarray):
        self._frame_idx += 1
        fg = self.subtractor.apply(frame)
        # 255 = avant-plan, 127 = ombre (ignorée)
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)
        mask = cv2.dilate(mask, self._k_open, iterations=1)
        self.last_mask = mask
        if self._frame_idx <= self.warmup_frames:
            return [], []  # le modèle de fond n'est pas encore stable
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            bboxes.append((float(x), float(y), float(x + w), float(y + h)))
        tracked = self.tracker.update(bboxes)
        vehicles = [TrackedObject(track_id=tid, bbox=b, class_name="vehicule", confidence=1.0)
                    for tid, b in tracked]
        return vehicles, []

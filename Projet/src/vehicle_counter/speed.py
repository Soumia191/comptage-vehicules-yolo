"""Estimation de la vitesse des véhicules (km/h) grâce à une homographie image → sol.

Principe : le point d'ancrage de chaque piste est projeté en mètres au sol ; la vitesse est
la distance parcourue sur une fenêtre de ``window_s`` secondes divisée par la durée, puis
lissée par une médiane glissante (robuste aux sauts de boîte englobante).
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .config import HomographySpec
from .geometry import Homography


class SpeedEstimator:
    def __init__(self, homography: HomographySpec | None, frame_width: int, frame_height: int,
                 window_s: float = 0.6, smoothing: int = 7, min_dt_s: float = 0.2,
                 max_speed_kmh: float = 250.0):
        self.enabled = homography is not None
        self.window_s = window_s
        self.min_dt_s = min_dt_s
        self.max_speed_kmh = max_speed_kmh
        self._hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=512))
        self._speeds: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, smoothing)))
        self._h: Homography | None = None
        if homography is not None:
            img = np.array(homography.image_points, dtype=float) * np.array([frame_width, frame_height])
            self._h = Homography(img, np.array(homography.world_points, dtype=float))

    def update(self, track_id: int, point_px: np.ndarray, t: float) -> float | None:
        if not self.enabled:
            return None
        world = self._h.to_world(point_px)[0]
        hist = self._hist[track_id]
        hist.append((t, world))
        while len(hist) > 2 and t - hist[1][0] >= self.window_s:
            hist.popleft()
        t0, w0 = hist[0]
        dt = t - t0
        if dt < self.min_dt_s:
            return self.get(track_id)
        v_kmh = float(np.linalg.norm(world - w0) / dt * 3.6)
        if v_kmh <= self.max_speed_kmh:  # rejette les aberrations (changement d'ID, saut de boîte)
            self._speeds[track_id].append(v_kmh)
        return self.get(track_id)

    def get(self, track_id: int) -> float | None:
        s = self._speeds.get(track_id)
        if not s:
            return None
        return float(np.median(s))

    def samples(self, track_id: int) -> int:
        s = self._speeds.get(track_id)
        return len(s) if s else 0

    def forget(self, active_ids: set[int]) -> None:
        for tid in [k for k in self._hist if k not in active_ids]:
            self._hist.pop(tid, None)
            self._speeds.pop(tid, None)

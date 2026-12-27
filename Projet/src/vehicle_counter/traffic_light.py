"""État du feu tricolore : lu dans l'image (HSV), donné par un cycle fixe ou par des intervalles annotés."""
from __future__ import annotations

from collections import Counter, deque
from enum import Enum

import cv2
import numpy as np

from .config import TrafficLightSpec


class LightState(str, Enum):
    RED = "rouge"
    YELLOW = "orange"
    GREEN = "vert"
    UNKNOWN = "inconnu"


# Plages HSV (OpenCV : H dans [0, 179]) d'une lampe allumée : saturée et lumineuse.
_SAT_MIN, _VAL_MIN = 90, 140
_HUE_RANGES = {
    LightState.RED: [(0, 10), (165, 179)],
    LightState.YELLOW: [(15, 35)],
    LightState.GREEN: [(40, 95)],
}


def classify_light_roi(roi_bgr: np.ndarray, lit_ratio_min: float = 0.04) -> tuple[LightState, dict[str, float]]:
    """Classe la couleur dominante d'une zone contenant le feu. Retourne (état, ratios)."""
    if roi_bgr is None or roi_bgr.size == 0:
        return LightState.UNKNOWN, {}
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s >= _SAT_MIN) & (v >= _VAL_MIN)
    area = float(h.size)
    ratios: dict[str, float] = {}
    for state, ranges in _HUE_RANGES.items():
        m = np.zeros_like(lit)
        for lo, hi in ranges:
            m |= (h >= lo) & (h <= hi)
        ratios[state.value] = float(np.count_nonzero(m & lit)) / area
    best = max(ratios, key=ratios.get)
    if ratios[best] < lit_ratio_min:
        return LightState.UNKNOWN, ratios
    return LightState(best), ratios


class TrafficLightMonitor:
    def __init__(self, spec: TrafficLightSpec, frame_width: int, frame_height: int):
        self.spec = spec
        self.mode = spec.mode
        self._roi_px = None
        if spec.roi is not None:
            x1, y1, x2, y2 = spec.roi
            self._roi_px = (int(min(x1, x2) * frame_width), int(min(y1, y2) * frame_height),
                            int(max(x1, x2) * frame_width), int(max(y1, y2) * frame_height))
        self._history: deque = deque(maxlen=max(1, spec.smoothing_frames))
        self.state = LightState.UNKNOWN
        self._state_since = 0.0
        self.ratios: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    @property
    def roi_px(self):
        return self._roi_px

    def update(self, frame: np.ndarray | None, t: float) -> LightState:
        new_state = self._raw_state(frame, t)
        if new_state != self.state:
            self.state = new_state
            self._state_since = t
        return self.state

    def elapsed_in_state(self, t: float) -> float:
        return t - self._state_since

    # ----------------------------------------------------------------- interne
    def _raw_state(self, frame: np.ndarray | None, t: float) -> LightState:
        if self.mode == "hsv":
            if frame is None or self._roi_px is None:
                return LightState.UNKNOWN
            x1, y1, x2, y2 = self._roi_px
            raw, self.ratios = classify_light_roi(frame[y1:y2, x1:x2], self.spec.lit_ratio_min)
            self._history.append(raw)
            return Counter(self._history).most_common(1)[0][0]
        if self.mode == "cycle":
            return self.state_from_cycle(t)
        if self.mode == "intervals":
            return self.state_from_intervals(t)
        return LightState.UNKNOWN

    def state_from_cycle(self, t: float) -> LightState:
        sp = self.spec
        if sp.cycle_s <= 0:
            return LightState.UNKNOWN
        phase = (t + sp.offset_s) % sp.cycle_s
        since_red = (phase - sp.red_start_s) % sp.cycle_s
        if since_red < sp.red_duration_s:
            return LightState.RED
        until_red = (sp.red_start_s - phase) % sp.cycle_s
        if sp.yellow_duration_s > 0 and 0 < until_red <= sp.yellow_duration_s:
            return LightState.YELLOW
        return LightState.GREEN

    def state_from_intervals(self, t: float) -> LightState:
        for start, end in self.spec.red_intervals:
            if start <= t < end:
                return LightState.RED
        return LightState.GREEN

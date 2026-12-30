"""Estimation de la vitesse des véhicules (km/h).

* :class:`SpeedEstimator` — **vitesse calibrée** : le point d'ancrage de chaque piste est projeté en
  mètres au sol par l'homographie de la scène ; la vitesse est la distance parcourue sur une fenêtre de
  ``window_s`` secondes divisée par la durée, puis lissée par une médiane glissante.
* :class:`AutoSpeedEstimator` — **vitesse approximative, sans calibration** : la longueur typique du
  véhicule sert de règle (nombre de « longueurs de véhicule » parcourues par seconde, échelle prise sur
  le véhicule lui-même). Fiable seulement quand l'angle s'y prête : vue de dessus, ou véhicule qui
  traverse l'image de côté sans changer de taille. Vu de face ou de dos (caméra sur un pont qui regarde
  la route), la boîte mesure surtout la hauteur du véhicule et non sa longueur : mesuré 10 fois trop
  faible sur l'autoroute de test, donc aucune vitesse n'est donnée dans ce cas. Jamais utilisée pour
  les excès de vitesse.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .config import HomographySpec
from .geometry import Homography


class SpeedEstimator:
    approximate = False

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

    def update(self, track_id: int, point_px: np.ndarray, t: float, box=None,
               class_name: str | None = None) -> float | None:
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


# ============================================================================ vitesse sans calibration
# longueurs typiques (m) ; la classe « personne » (mode d'essai en direct) n'a pas de vitesse
VEHICLE_LENGTH_M = {"voiture": 4.5, "moto": 2.1, "bus": 12.0, "camion": 8.0, "triporteur": 3.0}


class AutoSpeedEstimator:
    """Vitesse approximative sans calibration : la longueur du véhicule sert de règle.

    Sur une fenêtre de ``window_s`` secondes, le point d'ancrage se déplace de ``d`` pixels dans la
    direction ``u``. L'étendue de la boîte dans cette direction, ``|u_x|·largeur + |u_y|·hauteur``
    (médiane sur la fenêtre), correspond à la longueur typique ``L`` du véhicule : la vitesse vaut
    ``d / étendue × L / durée``, lissée par une médiane glissante.

    Un échantillon n'est retenu que si la géométrie s'y prête :

    * ``top_view`` (vue de dessus, ancrage au centre) : toujours ;
    * sinon, depuis son apparition, le véhicule doit avoir parcouru au moins une fois sa propre
      longueur, surtout horizontalement (``|Dx| ≥ horizontal_ratio × |Dy|`` sur toute la trajectoire), et
      sa boîte ne doit presque pas changer de taille sur la fenêtre (``≤ max_size_change``) : il traverse
      l'image de côté, à distance à peu près constante ;
    * et la boîte doit faire au moins ``min_box_frac`` de la largeur de l'image : un véhicule lointain
      (souvent dans un virage, à l'horizon) a une échelle trop incertaine.

    Un véhicule n'a de vitesse que si au moins 3 mesures, et plus de la moitié de ses mesures, ont été
    prises dans ces conditions.

    Dans les autres cas (véhicule vu de face ou de dos qui s'approche ou s'éloigne), aucune vitesse.
    """
    approximate = True

    def __init__(self, frame_width: int, frame_height: int, window_s: float = 0.8, smoothing: int = 9,
                 min_dt_s: float = 0.3, max_speed_kmh: float = 200.0, lengths: dict | None = None,
                 vertical_factor: float = 1.0, top_view: bool = False, horizontal_ratio: float = 2.0,
                 max_size_change: float = 0.25, min_box_frac: float = 0.07):
        self.enabled = True
        self.window_s = window_s
        self.min_dt_s = min_dt_s
        self.max_speed_kmh = max_speed_kmh
        self.lengths = dict(VEHICLE_LENGTH_M, **(lengths or {}))
        self.vertical_factor = vertical_factor
        self.top_view = top_view
        self.horizontal_ratio = horizontal_ratio
        self.max_size_change = max_size_change
        self.min_box_px = min_box_frac * frame_width
        self.rejected = 0           # échantillons écartés (angle défavorable)
        self._hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=512))
        self._speeds: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(1, smoothing)))
        self._start: dict[int, np.ndarray] = {}
        self._ok: dict[int, list] = defaultdict(lambda: [0, 0])     # [mesures retenues, mesures écartées]

    def update(self, track_id: int, point_px: np.ndarray, t: float, box=None,
               class_name: str | None = None) -> float | None:
        length = self.lengths.get(class_name or "voiture")
        if box is None or length is None:
            return self.get(track_id)
        w, h = float(box[2] - box[0]), float(box[3] - box[1])
        hist = self._hist[track_id]
        self._start.setdefault(track_id, np.asarray(point_px, dtype=float))
        hist.append((t, np.asarray(point_px, dtype=float), w, h))
        while len(hist) > 2 and t - hist[1][0] >= self.window_s:
            hist.popleft()
        t0, p0 = hist[0][0], hist[0][1]
        dt = t - t0
        if dt < self.min_dt_s:
            return self.get(track_id)
        d = hist[-1][1] - p0
        dist = float(np.hypot(*d))
        ws = np.median([e[2] for e in hist])
        hs = np.median([e[3] for e in hist]) * self.vertical_factor
        if not self._geometry_ok(track_id, hist):
            self.rejected += 1
            self._ok[track_id][1] += 1
            return self.get(track_id)
        if dist < 1e-6:
            v_kmh = 0.0
        else:
            ux, uy = abs(d[0]) / dist, abs(d[1]) / dist
            extent = ux * ws + uy * hs
            if extent < 4:          # boîte minuscule : échelle trop imprécise
                return self.get(track_id)
            v_kmh = dist / extent * length / dt * 3.6
        if v_kmh <= self.max_speed_kmh:
            self._speeds[track_id].append(v_kmh)
            self._ok[track_id][0] += 1
        return self.get(track_id)

    def _geometry_ok(self, track_id: int, hist) -> bool:
        if self.top_view:
            return True
        total = hist[-1][1] - self._start[track_id]          # trajectoire depuis l'apparition
        w_now = hist[-1][2]
        if w_now < self.min_box_px:
            return False      # véhicule lointain : échelle trop incertaine
        if abs(total[0]) < self.horizontal_ratio * abs(total[1]) or abs(total[0]) < w_now:
            return False      # s'approche, s'éloigne ou n'a pas encore assez roulé : la boîte ne mesure pas la longueur
        w0 = hist[0][2]
        return abs(w_now - w0) <= self.max_size_change * max(w0, w_now, 1.0)

    def get(self, track_id: int) -> float | None:
        s = self._speeds.get(track_id)
        if not s:
            return None
        ok, bad = self._ok.get(track_id, (0, 0))
        if ok < 3 or ok <= bad:
            return None               # angle défavorable la plupart du temps : pas de vitesse
        return float(np.median(s))

    def samples(self, track_id: int) -> int:
        return len(self._speeds.get(track_id) or ()) if self.get(track_id) is not None else 0

    def forget(self, active_ids: set[int]) -> None:
        for tid in [k for k in self._hist if k not in active_ids]:
            self._hist.pop(tid, None)
            self._speeds.pop(tid, None)
            self._start.pop(tid, None)
            self._ok.pop(tid, None)


def make_speed_estimator(scene, cfg: dict, width: int, height: int):
    """Vitesse calibrée si la scène a une homographie, sinon approximative (si ``speed.auto``)."""
    scfg = cfg["speed"]
    if getattr(scene, "homography", None) is not None:
        return SpeedEstimator(scene.homography, width, height, window_s=scfg["window_s"],
                              smoothing=scfg["smoothing"])
    auto = scfg.get("auto", {}) or {}
    if auto.get("enabled", True):
        return AutoSpeedEstimator(width, height, window_s=auto.get("window_s", 0.8),
                                  smoothing=auto.get("smoothing", 9), lengths=auto.get("lengths_m"),
                                  top_view=getattr(scene, "anchor", "") == "center",
                                  horizontal_ratio=auto.get("horizontal_ratio", 2.0),
                                  max_size_change=auto.get("max_size_change", 0.25),
                                  min_box_frac=auto.get("min_box_frac", 0.07))
    return SpeedEstimator(None, width, height)


def speed_mode(estimator) -> str:
    if not estimator.enabled:
        return "aucune"
    return "approximative" if estimator.approximate else "calibree"

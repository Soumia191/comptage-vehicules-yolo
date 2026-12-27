"""Détection d'infractions (alertes à valider par un opérateur) et enregistrement de clips.

* Feu rouge : un véhicule franchit la ligne d'arrêt, dans le sens interdit, alors que le feu
  est rouge depuis plus de ``grace_s`` secondes, et son déplacement récent va bien dans ce sens
  (filtre de cap : écarte la circulation transversale et les sauts de boîte englobante).
* Feu rouge **sous occultation** : quand un véhicule est masqué (bus, pick-up, piéton) au moment
  où il passe la ligne, le suivi perd souvent son identifiant et le recrée de l'autre côté : aucune
  piste ne « traverse » la ligne. Le détecteur raccorde alors la piste perdue juste avant la ligne
  et la piste née juste après (même zone, délai court, déplacement dans le sens interdit) :
  franchissement reconstitué, signalé comme tel dans la colonne ``note`` de l'alerte.
* Excès de vitesse (optionnel) : vitesse lissée supérieure à la limite de la scène.

Le système ne sanctionne rien : il produit une alerte + un clip vidéo que l'humain valide.
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Callable

import numpy as np

from .config import StopLineSpec
from .counter import LineCounter
from .geometry import anchor_point, positive_normal
from .objects import TrackedObject, ViolationEvent
from .traffic_light import LightState
from .video_io import open_writer, resize_max_width


class RedLightDetector:
    def __init__(self, stop_line: StopLineSpec, frame_width: int, frame_height: int,
                 anchor: str = "bottom_center", grace_s: float = 0.5, min_track_hits: int = 3,
                 video_name: str = "", heading_window_s: float = 0.6, min_normal_ratio: float = 0.35,
                 stitch_max_gap_s: float = 1.5, stitch_max_dist: float = 0.10, stitch_near_line: float = 0.04,
                 stitch_size_ratio: float = 1.6):
        self.stop_line = stop_line
        self.grace_s = grace_s
        self.video_name = video_name
        self.anchor = anchor
        self.heading_window_s = heading_window_s
        self.min_normal_ratio = min_normal_ratio
        self.rejected_heading = 0
        a, b = stop_line.to_pixels(frame_width, frame_height)
        self._normal = positive_normal(a, b)
        self._min_disp_px = 0.01 * float(np.hypot(frame_width, frame_height))
        self._hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=256))
        self._counter = LineCounter([stop_line], frame_width, frame_height, anchor=anchor,
                                    min_track_hits=min_track_hits, video_name=video_name)
        self.violations: list[ViolationEvent] = []
        # raccordement de pistes coupées par une occultation
        self.stitch_max_gap_s = stitch_max_gap_s
        diag = float(np.hypot(frame_width, frame_height))
        self._stitch_max_dist_px = stitch_max_dist * diag
        self._near_line_px = stitch_near_line * diag
        self._a, self._b = a, b
        self.stitch_size_ratio = stitch_size_ratio
        self._last: dict[int, tuple] = {}   # tid -> (t, point, côté, largeur de boîte)
        self._first_side: dict[int, int] = {}
        self._lost: dict[int, tuple] = {}
        self._crossed: set[int] = set()
        self.stitched = 0

    def update(self, objects: list[TrackedObject], frame_idx: int, t: float, light: LightState,
               red_elapsed_s: float, class_of: Callable[[int], str],
               speed_of: Callable[[int], float | None]) -> list[ViolationEvent]:
        out = []
        for obj in objects:
            h = self._hist[obj.track_id]
            h.append((t, anchor_point(obj.bbox, self.anchor)))
            while len(h) > 2 and t - h[1][0] >= self.heading_window_s:
                h.popleft()
        for ev in self._counter.update(objects, frame_idx, t, speed_of=speed_of):
            self._crossed.add(ev.track_id)
            if not self.stop_line.is_violation_sign(ev.direction_sign):
                continue
            if light != LightState.RED or red_elapsed_s < self.grace_s:
                continue
            if not self._heading_ok(ev.track_id, ev.direction_sign):
                self.rejected_heading += 1
                continue
            v = ViolationEvent(video=self.video_name, type="feu_rouge", frame=frame_idx, timestamp_s=t,
                               track_id=ev.track_id, class_name=class_of(ev.track_id),
                               speed_kmh=speed_of(ev.track_id), light_state=light.value,
                               red_elapsed_s=red_elapsed_s)
            self.violations.append(v)
            out.append(v)
        out += self._stitch(objects, frame_idx, t, light, red_elapsed_s, class_of, speed_of)
        return out

    # ------------------------------------------------------------ occultation
    def _side(self, p: np.ndarray) -> int:
        from .geometry import side_of_line, sign
        return sign(side_of_line(p, self._a, self._b))

    def _dist_to_segment(self, p: np.ndarray) -> float:
        """Distance à la ligne d'arrêt ; infinie si le point n'est pas en face du segment
        (un véhicule de la voie voisine ne doit pas être raccordé)."""
        a, b = self._a.astype(float), self._b.astype(float)
        ab = b - a
        u = float(np.dot(p - a, ab) / (np.dot(ab, ab) or 1.0))
        if not 0.0 <= u <= 1.0:
            return float("inf")
        return float(np.linalg.norm(p - (a + u * ab)))

    def _stitch(self, objects, frame_idx, t, light, red_elapsed_s, class_of, speed_of) -> list[ViolationEvent]:
        """Raccorde une piste perdue juste AVANT la ligne et une piste née juste APRÈS (sens interdit)."""
        out = []
        current = {o.track_id for o in objects}
        # pistes disparues depuis l'image précédente
        for tid in [k for k in self._last if k not in current]:
            tl, p, side, wid = self._last.pop(tid)
            if tid not in self._crossed and side != 0 and self._dist_to_segment(p) <= 1.5 * self._near_line_px:
                self._lost[tid] = (tl, p, side, wid)
        self._lost = {k: v for k, v in self._lost.items() if t - v[0] <= self.stitch_max_gap_s}
        for obj in objects:
            p = anchor_point(obj.bbox, self.anchor)
            side = self._side(p)
            if obj.track_id not in self._first_side:
                self._first_side[obj.track_id] = side
                new_track = True
            else:
                new_track = False
            wid = float(obj.bbox[2] - obj.bbox[0])
            self._last[obj.track_id] = (t, p, side, wid)
            if not new_track or side == 0 or self._dist_to_segment(p) > self._near_line_px:
                continue
            # côté d'arrivée après un franchissement dans le sens interdit
            if side != self._arrival_side():
                continue
            if light != LightState.RED or red_elapsed_s < self.grace_s:
                continue
            best, best_d = None, None
            for lid, (tl, lp, lside, lwid) in self._lost.items():
                if lside != -side:
                    continue
                if not (1 / self.stitch_size_ratio <= wid / max(lwid, 1.0) <= self.stitch_size_ratio):
                    continue            # gabarit incompatible (voiture lointaine ≠ véhicule masqué)
                d = lp - p
                dist = float(np.linalg.norm(d))
                move = p - lp
                along = float(np.dot(move, self._normal)) * self._violation_sign()
                if dist > self._stitch_max_dist_px or along < self.min_normal_ratio * max(dist, 1e-6):
                    continue
                if best_d is None or dist < best_d:
                    best, best_d = lid, dist
            if best is None:
                continue
            # simple changement d'identifiant d'un véhicule DÉJÀ au-delà de la ligne (même gabarit,
            # plus proche que le candidat) : pas un franchissement
            if any(lside == side and float(np.linalg.norm(lp - p)) < best_d
                   and 1 / self.stitch_size_ratio <= wid / max(lwid, 1.0) <= self.stitch_size_ratio
                   for _, lp, lside, lwid in self._lost.values()):
                continue
            tl, lp, _, _ = self._lost.pop(best)
            self.stitched += 1
            self._crossed.add(obj.track_id)
            v = ViolationEvent(video=self.video_name, type="feu_rouge", frame=frame_idx,
                               timestamp_s=(tl + t) / 2, track_id=obj.track_id, class_name=class_of(best),
                               speed_kmh=speed_of(best), light_state=light.value, red_elapsed_s=red_elapsed_s,
                               note=f"franchissement reconstitué (occultation, pistes {best}→{obj.track_id}, "
                                    f"{t - tl:.1f} s masqué)")
            self.violations.append(v)
            out.append(v)
        return out

    def _violation_sign(self) -> int:
        return 1 if self.stop_line.is_violation_sign(1) else -1

    def _arrival_side(self) -> int:
        """Côté de la ligne où se trouve un véhicule APRÈS un franchissement dans le sens interdit."""
        return self._violation_sign()


    def _heading_ok(self, track_id: int, direction_sign: int) -> bool:
        """Le déplacement des ``heading_window_s`` dernières secondes traverse-t-il vraiment la ligne ?"""
        h = self._hist.get(track_id)
        if not h or len(h) < 2:
            return False
        d = h[-1][1] - h[0][1]
        norm = float(np.linalg.norm(d))
        if norm < self._min_disp_px:
            return False
        along_normal = float(np.dot(d, self._normal)) * direction_sign
        return along_normal >= self.min_normal_ratio * norm


class SpeedingDetector:
    def __init__(self, limit_kmh: float, min_samples: int = 5, video_name: str = ""):
        self.limit_kmh = float(limit_kmh)
        self.min_samples = min_samples
        self.video_name = video_name
        self._flagged: set[int] = set()
        self.violations: list[ViolationEvent] = []
        # raccordement de pistes coupées par une occultation
        self.stitch_max_gap_s = stitch_max_gap_s
        diag = float(np.hypot(frame_width, frame_height))
        self._stitch_max_dist_px = stitch_max_dist * diag
        self._near_line_px = stitch_near_line * diag
        self._a, self._b = a, b
        self.stitch_size_ratio = stitch_size_ratio
        self._last: dict[int, tuple] = {}   # tid -> (t, point, côté, largeur de boîte)
        self._first_side: dict[int, int] = {}
        self._lost: dict[int, tuple] = {}
        self._crossed: set[int] = set()
        self.stitched = 0

    def update(self, objects: list[TrackedObject], frame_idx: int, t: float,
               class_of: Callable[[int], str], speed_of: Callable[[int], float | None],
               samples_of: Callable[[int], int]) -> list[ViolationEvent]:
        out = []
        for obj in objects:
            tid = obj.track_id
            if tid in self._flagged or samples_of(tid) < self.min_samples:
                continue
            v_kmh = speed_of(tid)
            if v_kmh is not None and v_kmh > self.limit_kmh:
                self._flagged.add(tid)
                v = ViolationEvent(video=self.video_name, type="exces_vitesse", frame=frame_idx,
                                   timestamp_s=t, track_id=tid, class_name=class_of(tid), speed_kmh=v_kmh)
                self.violations.append(v)
                out.append(v)
        return out


class ClipRecorder:
    """Garde les dernières images en mémoire et écrit un clip (avant + après) à chaque alerte."""

    def __init__(self, out_dir: str | Path, fps: float, pre_s: float = 2.0, post_s: float = 2.0,
                 max_width: int = 960):
        self.out_dir = Path(out_dir)
        self.fps = fps
        self.max_width = max_width
        self._buffer: deque = deque(maxlen=max(1, int(round(pre_s * fps))))
        self._post_frames = max(1, int(round(post_s * fps)))
        self._active: list[dict] = []

    def trigger(self, name: str) -> str:
        """Démarre un clip contenant les images tamponnées ; retourne son chemin."""
        path = self.out_dir / f"{name}.mp4"
        if not self._buffer:
            return str(path)  # sera ouvert à la première image reçue
        h, w = self._buffer[-1].shape[:2]
        writer = open_writer(path, self.fps, (w, h))
        for fr in self._buffer:
            writer.write(fr)
        self._active.append({"writer": writer, "remaining": self._post_frames, "path": path})
        return str(path)

    def push(self, frame: np.ndarray) -> None:
        small = resize_max_width(frame, self.max_width)
        for clip in self._active:
            clip["writer"].write(small)
            clip["remaining"] -= 1
        for clip in [c for c in self._active if c["remaining"] <= 0]:
            clip["writer"].release()
            self._active.remove(clip)
        self._buffer.append(small)

    def close(self) -> None:
        for clip in self._active:
            clip["writer"].release()
        self._active.clear()

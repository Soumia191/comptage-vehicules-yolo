"""Comptage des véhicules au franchissement de lignes virtuelles.

Règles :
* un véhicule (identifiant de piste) est compté **au plus une fois par ligne** ;
* il doit avoir été vu au moins ``min_track_hits`` images (filtre les fausses détections) —
  un franchissement survenu avant est mis en attente puis validé ;
* sa classe est le vote majoritaire (pondéré par la confiance) sur toute la piste, ce qui
  corrige les hésitations voiture/camion d'une image à l'autre ;
* anti-doublon : si le tracker crée une seconde piste sur un véhicule déjà compté (boîte
  quasi superposée, IoU >= ``duplicate_iou``, ou boîte plus petite contenue à
  ``duplicate_containment`` dans la sienne — typiquement un morceau de véhicule coupé par le
  bord de l'image), ce second franchissement est ignoré.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import LineSpec
from .geometry import anchor_point, box_containment, box_iou, path_crosses_segment, sign, side_of_line
from .objects import CrossingEvent, TrackedObject


@dataclass
class _TrackState:
    hits: int = 0
    last_seen_t: float = 0.0
    class_votes: Counter = field(default_factory=Counter)
    max_conf: float = 0.0
    # par ligne : dernier point vu du côté non nul + signe de ce côté
    last_point: dict[str, np.ndarray] = field(default_factory=dict)
    last_side: dict[str, int] = field(default_factory=dict)
    counted_lines: set[str] = field(default_factory=set)
    pending: dict[str, CrossingEvent] = field(default_factory=dict)

    def majority_class(self) -> str:
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "inconnu"


class LineCounter:
    def __init__(self, lines: list[LineSpec], frame_width: int, frame_height: int,
                 anchor: str = "bottom_center", min_track_hits: int = 3,
                 forget_after_s: float = 10.0, video_name: str = "", duplicate_iou: float = 0.7,
                 duplicate_containment: float = 0.8):
        self.lines = lines
        self.duplicate_iou = duplicate_iou
        self.duplicate_containment = duplicate_containment
        self.suppressed_duplicates = 0
        self.anchor = anchor
        self.min_track_hits = max(1, int(min_track_hits))
        self.forget_after_s = forget_after_s
        self.video_name = video_name
        self._px = {l.id: l.to_pixels(frame_width, frame_height) for l in lines}
        self._tracks: dict[int, _TrackState] = defaultdict(_TrackState)
        self._counted_ids: dict[str, set[int]] = {l.id: set() for l in lines}
        self.events: list[CrossingEvent] = []
        # compteurs (line_id, direction, classe) -> nombre
        self.counts: Counter = Counter()

    # ------------------------------------------------------------------ API
    def track_class(self, track_id: int) -> str:
        st = self._tracks.get(track_id)
        return st.majority_class() if st else "inconnu"

    def update(self, objects: list[TrackedObject], frame_idx: int, t: float,
               speed_of: Callable[[int], float | None] | None = None) -> list[CrossingEvent]:
        new_events: list[CrossingEvent] = []
        boxes = {o.track_id: o.bbox for o in objects}
        for obj in objects:
            st = self._tracks[obj.track_id]
            st.hits += 1
            st.last_seen_t = t
            st.class_votes[obj.class_name] += max(obj.confidence, 1e-3)
            st.max_conf = max(st.max_conf, obj.confidence)
            p = anchor_point(obj.bbox, self.anchor)

            for line in self.lines:
                if line.id in st.counted_lines or line.id in st.pending:
                    continue
                a, b = self._px[line.id]
                s = sign(side_of_line(p, a, b))
                if s == 0:
                    continue  # exactement sur la ligne : on attend l'image suivante
                prev_side = st.last_side.get(line.id)
                prev_point = st.last_point.get(line.id)
                st.last_side[line.id], st.last_point[line.id] = s, p
                if prev_side is None or prev_side == s:
                    continue
                direction = path_crosses_segment(prev_point, p, a, b)
                if direction == 0:
                    continue  # changement de côté en dehors du segment
                ev = CrossingEvent(
                    video=self.video_name, frame=frame_idx, timestamp_s=t, track_id=obj.track_id,
                    line_id=line.id, direction=line.direction_name(direction), direction_sign=direction,
                    class_name="", confidence=0.0,
                    speed_kmh=speed_of(obj.track_id) if speed_of else None,
                )
                st.pending[line.id] = ev

            # Validation des franchissements en attente (piste assez longue)
            if st.pending and st.hits >= self.min_track_hits:
                for line_id, ev in list(st.pending.items()):
                    st.counted_lines.add(line_id)
                    del st.pending[line_id]
                    if self._is_duplicate(obj, line_id, boxes):
                        self.suppressed_duplicates += 1
                        continue
                    self._counted_ids[line_id].add(obj.track_id)
                    ev.class_name = st.majority_class()
                    ev.confidence = st.max_conf
                    if ev.speed_kmh is None and speed_of:
                        ev.speed_kmh = speed_of(obj.track_id)
                    self.counts[(line_id, ev.direction, ev.class_name)] += 1
                    self.events.append(ev)
                    new_events.append(ev)

        self._forget(t)
        return new_events

    def totals_by_line(self) -> dict[tuple[str, str], int]:
        """(line_id, direction) -> total toutes classes."""
        out: Counter = Counter()
        for (line_id, direction, _), n in self.counts.items():
            out[(line_id, direction)] += n
        return dict(out)

    def totals_by_class(self) -> dict[str, int]:
        out: Counter = Counter()
        for (_, _, cls), n in self.counts.items():
            out[cls] += n
        return dict(out)

    # ------------------------------------------------------------- interne
    def _is_duplicate(self, obj: TrackedObject, line_id: str, boxes: dict) -> bool:
        """Une autre piste, déjà comptée sur cette ligne, occupe-t-elle (presque) la même boîte ?"""
        if self.duplicate_iou <= 0 and self.duplicate_containment <= 0:
            return False
        a = obj.bbox
        area = (a[2] - a[0]) * (a[3] - a[1])
        for tid in self._counted_ids[line_id]:
            if tid == obj.track_id or tid not in boxes:
                continue
            b = boxes[tid]
            if 0 < self.duplicate_iou <= box_iou(b, a):
                return True
            # fragment : boîte plus petite, presque entièrement dans celle d'un véhicule déjà compté
            if (0 < self.duplicate_containment <= box_containment(a, b)
                    and area < (b[2] - b[0]) * (b[3] - b[1])):
                return True
        return False

    def _forget(self, t: float) -> None:
        stale = [tid for tid, st in self._tracks.items() if t - st.last_seen_t > self.forget_after_s]
        for tid in stale:
            del self._tracks[tid]
            for ids in self._counted_ids.values():
                ids.discard(tid)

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
from .geometry import anchor_point, box_containment, box_iou, path_crosses_segment, side_of_line, sign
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
        self._px = {ln.id: ln.to_pixels(frame_width, frame_height) for ln in lines}
        self._tracks: dict[int, _TrackState] = defaultdict(_TrackState)
        self._counted_ids: dict[str, set[int]] = {ln.id: set() for ln in lines}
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


# ============================================================================ comptage sans ligne
TRACKS_LINE_ID = "image"     # identifiant « de ligne » des événements du mode sans ligne


@dataclass
class _FreeTrack:
    hits: int = 0
    first_point: np.ndarray | None = None
    first_boxes: list = field(default_factory=list)   # 3 premières boîtes (médiane = départ lissé)
    recent_boxes: list = field(default_factory=list)  # 3 dernières boîtes (médiane = position lissée)
    last_point: np.ndarray | None = None
    prev_point: np.ndarray | None = None
    last_t: float = 0.0
    prev_t: float = 0.0
    last_box: tuple = ()
    class_votes: Counter = field(default_factory=Counter)
    max_conf: float = 0.0
    counted: bool = False
    relinked: bool = False        # suite d'une piste déjà comptée (occultation)
    consumed: bool = False        # cette piste perdue a déjà été rattachée à une nouvelle piste

    def majority_class(self) -> str:
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "inconnu"


def heading_label(dx: float, dy: float) -> str:
    """Sens de déplacement dans l'image (axe dominant)."""
    if abs(dy) >= abs(dx):
        return "vers le bas" if dy > 0 else "vers le haut"
    return "vers la droite" if dx > 0 else "vers la gauche"


class TrackCounter:
    """Comptage sans ligne : chaque véhicule suivi **et en mouvement** est compté une fois, dans toute l'image.

    Règles :
    * la piste doit avoir été vue au moins ``min_track_hits`` images ;
    * le véhicule doit s'être réellement déplacé : on compare la médiane des 3 premières et des 3
      dernières boîtes, et l'on ne retient un déplacement horizontal que si **les deux bords** de la boîte
      ont bougé dans le même sens (une boîte qui s'agrandit d'un côté, parce que le véhicule sort d'une
      occultation, ne bouge pas) ; en vue de côté ou de face, le déplacement vertical est celui du bas
      de la boîte (contact avec la route). Ce déplacement doit atteindre ``min_move`` × diagonale de
      l'image **et** ``min_move_box`` × la taille du véhicule : un véhicule garé ou arrêté n'est pas compté ;
    * rattachement après occultation : une nouvelle piste qui apparaît là où une piste déjà comptée
      vient de disparaître (moins de ``relink_s`` secondes ; à moins de ``relink_dist`` × diagonale de
      la position prévue, ou boîte en grande partie dans la dernière boîte de l'ancienne piste) est
      considérée comme le même véhicule ;
    * anti-doublon : boîte quasi superposée à celle d'un véhicule déjà compté, ou contenue à
      ``duplicate_containment`` dans l'une ou l'autre avec des tailles comparables (véhicule proche de
      la caméra coupé en deux boîtes) ;
    * le sens est l'axe dominant du déplacement dans l'image (vers le bas, le haut, la gauche, la droite).

    Même interface que :class:`LineCounter` : les événements vont dans ``events.csv`` avec
    ``line_id = "image"``.
    """

    def __init__(self, frame_width: int, frame_height: int, anchor: str = "bottom_center",
                 min_track_hits: int = 5, min_move: float = 0.05, min_move_box: float = 0.4,
                 relink_s: float = 2.0, relink_dist: float = 0.08, forget_after_s: float = 10.0,
                 video_name: str = "", duplicate_iou: float = 0.6, duplicate_containment: float = 0.65):
        self.lines: list = []
        self.anchor = anchor
        self.min_track_hits = max(1, int(min_track_hits))
        self.diag = float(np.hypot(frame_width, frame_height))
        self.min_move_px = float(min_move) * self.diag
        self.min_move_box = float(min_move_box)
        self.relink_s = float(relink_s)
        self.relink_px = float(relink_dist) * self.diag
        self.forget_after_s = forget_after_s
        self.video_name = video_name
        self.duplicate_iou = duplicate_iou
        self.duplicate_containment = duplicate_containment
        self.suppressed_duplicates = 0
        self.relinked = 0
        self._tracks: dict[int, _FreeTrack] = {}
        self.events: list[CrossingEvent] = []
        self.counts: Counter = Counter()

    def track_class(self, track_id: int) -> str:
        st = self._tracks.get(track_id)
        return st.majority_class() if st else "inconnu"

    def update(self, objects: list[TrackedObject], frame_idx: int, t: float,
               speed_of: Callable[[int], float | None] | None = None) -> list[CrossingEvent]:
        new_events: list[CrossingEvent] = []
        visible = {o.track_id for o in objects}
        boxes = {o.track_id: o.bbox for o in objects}
        for obj in objects:
            p = anchor_point(obj.bbox, self.anchor)
            st = self._tracks.get(obj.track_id)
            if st is None:
                st = self._tracks[obj.track_id] = _FreeTrack(first_point=p)
                self._try_relink(st, p, obj.bbox, t, visible)
            st.hits += 1
            st.prev_point, st.prev_t = st.last_point, st.last_t
            st.last_point, st.last_t, st.last_box = p, t, obj.bbox
            if len(st.first_boxes) < 3:
                st.first_boxes.append(obj.bbox)
            st.recent_boxes = (st.recent_boxes + [obj.bbox])[-3:]
            st.class_votes[obj.class_name] += max(obj.confidence, 1e-3)
            st.max_conf = max(st.max_conf, obj.confidence)
            if st.counted or st.hits < self.min_track_hits:
                continue
            dx, dy, size = self._displacement(st)
            moved = float(np.hypot(dx, dy))
            if moved < self.min_move_px or moved < self.min_move_box * size:
                continue
            d = (dx, dy)
            st.counted = True
            if self._is_duplicate(obj, boxes):
                self.suppressed_duplicates += 1
                continue
            direction = heading_label(float(d[0]), float(d[1]))
            ev = CrossingEvent(video=self.video_name, frame=frame_idx, timestamp_s=t, track_id=obj.track_id,
                               line_id=TRACKS_LINE_ID, direction=direction, direction_sign=0,
                               class_name=st.majority_class(), confidence=st.max_conf,
                               speed_kmh=speed_of(obj.track_id) if speed_of else None)
            self.counts[(TRACKS_LINE_ID, direction, ev.class_name)] += 1
            self.events.append(ev)
            new_events.append(ev)
        self._forget(t)
        return new_events

    def totals_by_line(self) -> dict[tuple[str, str], int]:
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
    def _displacement(self, st: _FreeTrack) -> tuple[float, float, float]:
        """Déplacement robuste (dx, dy) entre le début et la fin de la piste, et taille du véhicule."""
        b0 = np.median(np.array(st.first_boxes, dtype=float), axis=0)
        b1 = np.median(np.array(st.recent_boxes, dtype=float), axis=0)

        def both_edges(d_lo: float, d_hi: float) -> float:
            if d_lo * d_hi <= 0:
                return 0.0          # un bord fixe (ou bords opposés) : la boîte change de taille, pas de place
            return float(np.sign(d_lo) * min(abs(d_lo), abs(d_hi)))

        dx = both_edges(b1[0] - b0[0], b1[2] - b0[2])
        if self.anchor == "center":
            dy = both_edges(b1[1] - b0[1], b1[3] - b0[3])
        else:
            dy = float(b1[3] - b0[3])  # bas de la boîte = contact avec la route
        # taille de référence = la plus petite des deux (un véhicule qui s'éloigne rétrécit)
        size = float(min(max(b1[2] - b1[0], b1[3] - b1[1]), max(b0[2] - b0[0], b0[3] - b0[1])))
        return dx, dy, size

    def _try_relink(self, st: _FreeTrack, p: np.ndarray, box: tuple, t: float, visible: set[int]) -> None:
        best, best_d = None, None
        for tid, old in self._tracks.items():
            if tid in visible or not old.counted or old.consumed or old.last_point is None:
                continue
            gap = t - old.last_t
            if gap <= 0 or gap > self.relink_s:
                continue
            pred = old.last_point
            if old.prev_point is not None and old.last_t > old.prev_t:
                v = (old.last_point - old.prev_point) / (old.last_t - old.prev_t)
                pred = old.last_point + v * gap
            dist = float(np.hypot(*(p - pred)))
            bw = old.last_box[2] - old.last_box[0] if old.last_box else 0.0
            overlap = bool(old.last_box) and (box_containment(box, old.last_box) >= 0.5
                                              or box_iou(box, old.last_box) >= 0.3)
            if (dist <= max(self.relink_px, 0.6 * bw) or overlap) and (best_d is None or dist < best_d):
                best, best_d = old, dist
        if best is not None:
            best.consumed = True
            st.counted = st.relinked = True
            st.class_votes = Counter(best.class_votes)
            self.relinked += 1

    def _is_duplicate(self, obj: TrackedObject, boxes: dict) -> bool:
        """Boîte presque superposée à un véhicule déjà compté, ou l'une contenue dans l'autre."""
        a = obj.bbox
        for tid, b in boxes.items():
            if tid == obj.track_id or not self._tracks.get(tid) or not self._tracks[tid].counted:
                continue
            if 0 < self.duplicate_iou <= box_iou(b, a):
                return True
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            # morceau du même véhicule : l'une des boîtes est dans l'autre ET les tailles sont comparables
            # (une petite voiture cachée derrière un camion n'est pas un morceau du camion)
            comparable = min(area_a, area_b) >= 0.35 * max(area_a, area_b)
            if comparable and 0 < self.duplicate_containment <= max(box_containment(a, b), box_containment(b, a)):
                return True
        return False

    def _forget(self, t: float) -> None:
        for tid in [tid for tid, st in self._tracks.items() if t - st.last_t > self.forget_after_s]:
            del self._tracks[tid]


# ============================================================================ choix du compteur
def counting_mode(scene, ccfg: dict) -> str:
    """« lines » si la scène a des lignes et que la config ne demande pas le mode sans ligne, sinon « tracks »."""
    if not getattr(scene, "counting_lines", None):
        return "tracks"
    return "tracks" if str(ccfg.get("mode", "lines")).lower() in ("tracks", "sans_ligne", "pistes") else "lines"


def make_counter(scene, ccfg: dict, width: int, height: int, video_name: str = "", mode: str | None = None):
    """Compteur adapté à la scène et à la configuration (``counting`` de default.yaml)."""
    mode = mode or counting_mode(scene, ccfg)
    common = dict(anchor=scene.anchor, forget_after_s=ccfg["forget_after_s"], video_name=video_name,
                  duplicate_iou=ccfg.get("duplicate_iou", 0.7),
                  duplicate_containment=ccfg.get("duplicate_containment", 0.8))
    if mode == "tracks":
        t = ccfg.get("tracks", {}) or {}
        common.update(duplicate_iou=t.get("duplicate_iou", 0.6),
                      duplicate_containment=t.get("duplicate_containment", 0.65))
        return TrackCounter(width, height, min_track_hits=t.get("min_track_hits", 5),
                            min_move=t.get("min_move", 0.05), min_move_box=t.get("min_move_box", 0.4),
                            relink_s=t.get("relink_s", 2.0), relink_dist=t.get("relink_dist", 0.08), **common)
    return LineCounter(scene.counting_lines, width, height, min_track_hits=ccfg["min_track_hits"], **common)

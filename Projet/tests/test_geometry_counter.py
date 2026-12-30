import numpy as np

from vehicle_counter.config import LineSpec
from vehicle_counter.counter import LineCounter
from vehicle_counter.geometry import Homography, anchor_point, path_crosses_segment, positive_normal, side_of_line
from vehicle_counter.objects import TrackedObject

W, H = 100, 100
HLINE = LineSpec("L1", (0.0, 0.5), (1.0, 0.5), pos_name="descendant", neg_name="montant")


def obj(tid, cx, cy, cls="voiture", conf=0.9, size=10):
    return TrackedObject(tid, (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2), cls, conf)


def test_side_and_normal_agree():
    a, b = np.array([0.0, 50.0]), np.array([100.0, 50.0])
    below = np.array([50.0, 80.0])
    assert side_of_line(below, a, b) > 0  # y vers le bas : « pos » = sous la ligne
    n = positive_normal(a, b)
    assert side_of_line((a + b) / 2 + n, a, b) > 0


def test_path_crossing_direction_and_extent():
    a, b = np.array([0.0, 50.0]), np.array([100.0, 50.0])
    assert path_crosses_segment(np.array([50, 40.0]), np.array([50, 60.0]), a, b) == 1
    assert path_crosses_segment(np.array([50, 60.0]), np.array([50, 40.0]), a, b) == -1
    assert path_crosses_segment(np.array([50, 40.0]), np.array([50, 45.0]), a, b) == 0
    # passage au-delà de l'extrémité d'un segment court
    a2, b2 = np.array([0.0, 50.0]), np.array([30.0, 50.0])
    assert path_crosses_segment(np.array([60, 40.0]), np.array([60, 60.0]), a2, b2) == 0


def test_anchor_points():
    assert np.allclose(anchor_point((0, 0, 10, 20), "bottom_center"), [5, 20])
    assert np.allclose(anchor_point((0, 0, 10, 20), "center"), [5, 10])


def test_counts_each_direction_once():
    c = LineCounter([HLINE], W, H, anchor="center", min_track_hits=1)
    for y in range(30, 80, 5):  # descend
        c.update([obj(1, 20, y)], y, y / 10)
    for y in range(80, 20, -5):  # monte
        c.update([obj(2, 70, y)], 100 + y, 10 + (80 - y) / 10)
    assert c.totals_by_line() == {("L1", "descendant"): 1, ("L1", "montant"): 1}


def test_jitter_on_line_counted_once():
    c = LineCounter([HLINE], W, H, anchor="center", min_track_hits=1)
    ys = [40, 45, 49, 51, 49, 52, 48, 53, 60]
    for i, y in enumerate(ys):
        c.update([obj(1, 50, y)], i, i * 0.1)
    assert sum(c.counts.values()) == 1


def test_min_hits_defers_then_validates():
    c = LineCounter([HLINE], W, H, anchor="center", min_track_hits=4)
    events = []
    for i, y in enumerate([45, 55, 60, 65, 70]):
        events += c.update([obj(1, 50, y)], i, i * 0.1)
    assert len(events) == 1
    assert events[0].frame == 1  # horodatage du franchissement réel, pas de la validation
    # une piste trop courte n'est jamais comptée
    c2 = LineCounter([HLINE], W, H, anchor="center", min_track_hits=4)
    for i, y in enumerate([45, 55]):
        c2.update([obj(9, 50, y)], i, i * 0.1)
    assert not c2.events


def test_majority_class_vote():
    c = LineCounter([HLINE], W, H, anchor="center", min_track_hits=1)
    seq = [("camion", 0.3), ("voiture", 0.9), ("voiture", 0.8), ("voiture", 0.9)]
    for i, (cls, conf) in enumerate(seq):
        c.update([obj(1, 50, 40 + 2 * i, cls, conf)], i, i * 0.1)
    c.update([obj(1, 50, 60, "camion", 0.3)], 10, 1.0)
    assert c.events[0].class_name == "voiture"


def test_homography_scaling():
    h = Homography(np.array([[0, 0], [100, 0], [100, 50], [0, 50]]), np.array([[0, 0], [10, 0], [10, 5], [0, 5]]))
    assert np.allclose(h.to_world(np.array([[50, 25]])), [[5, 2.5]], atol=1e-4)


def _run_pair(second_box_fn, **kw):
    """Véhicule 1 (grande boîte) compté, puis une 2e piste apparaît sur lui et franchit la ligne."""
    c = LineCounter([HLINE], W, H, anchor="center", min_track_hits=1, **kw)
    for i, y in enumerate(range(30, 72, 4)):
        big = TrackedObject(1, (20, y - 15, 60, y + 15), "voiture", 0.9)
        objs = [big]
        if y >= 46:  # la 2e piste naît juste avant la ligne, sur le même véhicule
            objs.append(TrackedObject(2, second_box_fn(y), "voiture", 0.6))
        c.update(objs, i, i * 0.1)
    return c


def test_duplicate_track_same_box_is_suppressed():
    c = _run_pair(lambda y: (21, y - 14, 61, y + 15))
    assert len(c.events) == 1 and c.suppressed_duplicates == 1


def test_fragment_inside_counted_box_is_suppressed():
    # morceau du véhicule (bord de l'image) : IoU faible mais boîte contenue dans celle du véhicule
    c = _run_pair(lambda y: (20, y - 14, 34, y + 4), duplicate_iou=0.7, duplicate_containment=0.8)
    assert len(c.events) == 1 and c.suppressed_duplicates == 1
    c = _run_pair(lambda y: (20, y - 14, 34, y + 4), duplicate_iou=0.7, duplicate_containment=0)
    assert len(c.events) == 2  # règle désactivée : le fragment est compté


def test_distinct_vehicle_next_to_counted_one_is_counted():
    c = _run_pair(lambda y: (62, y - 15, 95, y + 15))
    assert len(c.events) == 2 and c.suppressed_duplicates == 0

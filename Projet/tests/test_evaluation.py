import math

import pandas as pd

from vehicle_counter.aggregation import aggregate_counts
from vehicle_counter.evaluation import acceptance, count_errors, evaluate_counts, match_events, prf, wape

COLS = ["video", "line_id", "direction", "class_name", "timestamp_s"]


def df(rows):
    return pd.DataFrame(rows, columns=COLS)


GT = df([["v", "L1", "in", "voiture", 10.0], ["v", "L1", "in", "voiture", 20.0],
         ["v", "L1", "out", "voiture", 30.0], ["v", "L1", "out", "voiture", 1000.0]])


def test_perfect_prediction():
    rep = evaluate_counts(GT.copy(), GT, interval_s=900, tolerance_s=1.0)
    assert rep["wape"] == 0
    assert rep["crossing"]["f1"] == 1.0


def test_wape_counts_both_error_types():
    pred = df([["v", "L1", "in", "voiture", 10.2],                       # 1 manquant (20 s)
               ["v", "L1", "out", "voiture", 30.1], ["v", "L1", "out", "voiture", 35.0],  # 1 en trop
               ["v", "L1", "out", "voiture", 1000.0]])
    table = count_errors(pred, GT, interval_s=900)
    assert math.isclose(wape(table), 2 / 4)


def test_compensating_errors_hidden_by_wape_but_not_f1():
    # même total, mais les événements ne correspondent pas : WAPE = 0, F1 < 1
    pred = df([["v", "L1", "in", "voiture", 10.0], ["v", "L1", "in", "voiture", 50.0],
               ["v", "L1", "out", "voiture", 30.0], ["v", "L1", "out", "voiture", 1000.0]])
    rep = evaluate_counts(pred, GT, interval_s=900, tolerance_s=1.0)
    assert rep["wape"] == 0
    assert rep["crossing"]["f1"] < 1


def test_matching_respects_tolerance_and_one_to_one():
    g = df([["v", "L1", "in", "voiture", 10.0]])
    p = df([["v", "L1", "in", "voiture", 10.4], ["v", "L1", "in", "voiture", 10.6]])
    tp, fp, fn, pairs = match_events(p, g, 1.0, ["video", "line_id", "direction"])
    assert (tp, fp, fn) == (1, 1, 0)
    assert abs(pairs[0][2] - 0.4) < 1e-9
    assert prf(1, 1, 0)["precision"] == 0.5


def test_aggregation_15min():
    ev = GT.assign(frame=0, track_id=range(4), direction_sign=1, confidence=1.0, speed_kmh=None)
    agg = aggregate_counts(ev, 900, "2026-11-20T08:00:00")
    assert agg["count"].sum() == 4
    assert set(agg["interval_start"]) == {"2026-11-20T08:00", "2026-11-20T08:15"}


def test_acceptance_rules():
    def rep(w, f1, fps):
        return {"counts": {"wape": w, "worst_direction_wape": w, "crossing": {"f1": f1}},
                "counts_by_condition": {}, "fps": fps}

    th = {"wape_max": 0.1, "night_wape_max": 0.2, "f1_min": 0.9, "baseline_ratio_min": 2.0, "fps_min": 25,
          "redlight_precision_min": 0.9, "redlight_recall_min": 0.7, "speed_mae_max_kmh": 5}
    crits = acceptance(rep(0.05, 0.95, 30), th, baseline=rep(0.2, 0.5, 200))
    assert all(c["ok"] for c in crits)
    crits = acceptance(rep(0.08, 0.95, 30), th, baseline=rep(0.1, 0.5, 200))
    assert [c["ok"] for c in crits if "baseline" in c["critere"]] == [False]

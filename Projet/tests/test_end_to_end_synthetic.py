"""Test de bout en bout sans GPU ni téléchargement : vidéo synthétique → baseline → évaluation."""
from pathlib import Path

import pandas as pd

from vehicle_counter.config import SceneConfig, load_config
from vehicle_counter.evaluation import evaluate_counts, evaluate_events_by_type, evaluate_speed, load_csv
from vehicle_counter.pipeline import run_video
from vehicle_counter.synthetic import generate


def test_baseline_pipeline_on_synthetic_video(tmp_path):
    paths = generate(tmp_path / "data", duration_s=20.0, fps=25.0)
    scene = SceneConfig.load(paths["scene"])
    cfg = load_config()
    res = run_video(paths["video"], scene, cfg, tmp_path / "out", method="baseline", save_video=False)

    for f in ("events.csv", "counts_15min.csv", "violations.csv", "run_meta.json"):
        assert (tmp_path / "out" / f).exists()

    gt = load_csv(paths["gt_counts"], ["video", "line_id", "direction", "timestamp_s"])
    rep = evaluate_counts(res.events, gt, interval_s=900, tolerance_s=1.0)
    assert rep["wape"] <= 0.1
    assert rep["crossing"]["f1"] >= 0.9

    gv = load_csv(paths["gt_violations"], ["video", "type", "timestamp_s"])
    vrep = evaluate_events_by_type(res.violations, gv, tolerance_s=1.0)["feu_rouge"]
    assert vrep["recall"] == 1.0 and vrep["precision"] == 1.0

    gs = load_csv(paths["gt_speeds"], ["video", "line_id", "timestamp_s", "speed_kmh"])
    srep = evaluate_speed(res.events, gs, tolerance_s=1.0)
    assert srep["mae_kmh"] < 2.0


def test_scene_roundtrip(tmp_path):
    scene = SceneConfig.load(Path(__file__).resolve().parents[1] / "config" / "scenes" / "demo_parking.json")
    scene.save(tmp_path / "s.json")
    again = SceneConfig.load(tmp_path / "s.json")
    assert again.to_dict() == scene.to_dict()
    assert again.stop_line.is_violation_sign(-1) and not again.stop_line.is_violation_sign(1)


def test_stride_keeps_timestamps(tmp_path):
    paths = generate(tmp_path / "data", duration_s=20.0, fps=25.0)
    scene = SceneConfig.load(paths["scene"])
    res = run_video(paths["video"], scene, load_config(), tmp_path / "out2", method="baseline",
                    save_video=False, stride=2)
    gt = pd.read_csv(paths["gt_counts"])
    rep = evaluate_counts(res.events, gt, interval_s=900, tolerance_s=1.0)
    assert rep["crossing"]["f1"] == 1.0  # l'échauffement MOG2 est ramené au pas d'analyse
    assert res.meta["frames_inferred"] * 2 >= res.meta["frames_processed"] - 1

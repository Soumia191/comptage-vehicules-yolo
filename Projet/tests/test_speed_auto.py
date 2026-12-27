"""Vitesse sans calibration (approximative, seulement quand l'angle s'y prête) et calibration en 4 clics."""
import numpy as np
import pytest

from vehicle_counter.config import HomographySpec, SceneConfig, load_config
from vehicle_counter.speed import AutoSpeedEstimator, SpeedEstimator, make_speed_estimator, speed_mode

W, H, FPS = 960, 540, 15.0


def feed(est, frames, cls="voiture", anchor="bottom"):
    v = None
    for i, (x, y, w, h) in enumerate(frames):
        box = (x - w / 2, y - h, x + w / 2, y)
        p = np.array([x, y - h / 2]) if anchor == "center" else np.array([x, y])
        v = est.update(1, p, i / FPS, box=box, class_name=cls)
    return v


def test_side_crossing_car_gets_an_approximate_speed():
    # boîte de 90 px (≈ 4,5 m) qui avance de 30 px par image à 15 img/s : 5 longueurs/s = 22,5 m/s = 81 km/h
    v = feed(AutoSpeedEstimator(W, H), [(100 + 30 * i, 400, 90, 50) for i in range(30)])
    assert v == pytest.approx(81, rel=0.05)


def test_approaching_car_seen_from_the_front_gets_no_speed():
    # s'approche de la caméra : déplacement vertical et boîte qui grossit -> la boîte ne mesure pas la longueur
    frames = [(480, 200 + 8 * i, 60 + 3 * i, 50 + 3 * i) for i in range(40)]
    assert feed(AutoSpeedEstimator(W, H), frames) is None


def test_far_small_vehicle_gets_no_speed_but_top_view_always_does():
    small = [(100 + 6 * i, 300, 40, 25) for i in range(40)]          # 40 px < 7 % de 960 px
    assert feed(AutoSpeedEstimator(W, H), small) is None
    down = [(480, 100 + 20 * i, 90, 180) for i in range(30)]          # vue de dessus : toujours mesurée
    v = feed(AutoSpeedEstimator(W, H, top_view=True), down, anchor="center")
    assert v == pytest.approx(20 * FPS / 180 * 4.5 * 3.6, rel=0.08)


def test_stopped_vehicle_and_persons_have_no_speed():
    still = [(300 + (i % 2), 400, 100, 60) for i in range(40)]
    assert feed(AutoSpeedEstimator(W, H), still) is None
    assert feed(AutoSpeedEstimator(W, H), [(100 + 30 * i, 400, 90, 50) for i in range(30)], cls="personne") is None


def test_make_speed_estimator_and_modes():
    cfg = load_config()
    calibrated = SceneConfig.from_dict({"name": "s", "counting_lines": [], "homography": {
        "image_points": [[0.1, 0.9], [0.9, 0.9], [0.7, 0.5], [0.3, 0.5]],
        "world_points": [[0, 0], [7, 0], [7, 30], [0, 30]]}})
    plain = SceneConfig.from_dict({"name": "s", "counting_lines": []})
    est = make_speed_estimator(calibrated, cfg, W, H)
    assert isinstance(est, SpeedEstimator) and speed_mode(est) == "calibree"
    est = make_speed_estimator(plain, cfg, W, H)
    assert isinstance(est, AutoSpeedEstimator) and speed_mode(est) == "approximative"
    cfg["speed"]["auto"]["enabled"] = False
    assert speed_mode(make_speed_estimator(plain, cfg, W, H)) == "aucune"


def test_four_click_calibration_gives_exact_speed():
    from web.services.calibration import parse_calibration
    # rectangle vu de face, sans perspective : 400 px pour 4 m de large, 300 px pour 3 m de long -> 100 px/m
    form = {"c_x1": 0.2, "c_y1": 0.8, "c_x2": 0.6, "c_y2": 0.8, "c_x3": 0.6, "c_y3": 0.2, "c_x4": 0.2, "c_y4": 0.2,
            "c_largeur": "4", "c_longueur": "3"}
    data = parse_calibration(form)
    assert data["world_points"][2] == [4.0, 3.0]
    spec = HomographySpec.from_dict({k: data[k] for k in ("image_points", "world_points")})
    est = SpeedEstimator(spec, 1000, 500)
    v = None
    for i in range(20):                       # 10 px par image à 25 img/s = 250 px/s
        v = est.update(1, np.array([300 + 10 * i, 250]), i / 25)
    # 1000 px de large pour 0,4 de l'image = 400 px -> 4 m : 100 px/m ; 250 px/s = 2,5 m/s = 9 km/h
    assert v == pytest.approx(9.0, rel=0.02)


@pytest.mark.parametrize("form, msg", [
    ({"c_x1": 0.2, "c_y1": 0.8, "c_x2": 0.6, "c_y2": 0.2, "c_x3": 0.6, "c_y3": 0.8, "c_x4": 0.2, "c_y4": 0.2,
      "c_largeur": "4", "c_longueur": "3"}, "en faisant le tour"),
    ({"c_x1": 0.2, "c_y1": 0.8, "c_x2": 0.21, "c_y2": 0.8, "c_x3": 0.21, "c_y3": 0.79, "c_x4": 0.2, "c_y4": 0.79,
      "c_largeur": "4", "c_longueur": "3"}, "trop petit"),
    ({"c_x1": 0.2, "c_largeur": "4", "c_longueur": "3"}, "incomplète"),
    ({"c_x1": 0.2, "c_y1": 0.8, "c_x2": 0.6, "c_y2": 0.8, "c_x3": 0.6, "c_y3": 0.2, "c_x4": 0.2, "c_y4": 0.2,
      "c_largeur": "0", "c_longueur": "3"}, "entre"),
])
def test_bad_calibrations_are_refused(form, msg):
    from web.services.calibration import parse_calibration
    with pytest.raises(ValueError, match=msg):
        parse_calibration(form)
    assert parse_calibration({}) is None

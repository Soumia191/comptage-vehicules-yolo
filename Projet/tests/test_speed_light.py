import numpy as np

from vehicle_counter.config import HomographySpec, TrafficLightSpec
from vehicle_counter.objects import TrackedObject
from vehicle_counter.speed import SpeedEstimator
from vehicle_counter.traffic_light import LightState, TrafficLightMonitor, classify_light_roi
from vehicle_counter.violations import SpeedingDetector


def test_constant_speed_is_recovered():
    # 100 px = 10 m → 0,1 m/px ; 50 px/s = 5 m/s = 18 km/h
    hom = HomographySpec([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (10, 0), (10, 10), (0, 10)])
    est = SpeedEstimator(hom, 100, 100, window_s=0.5, smoothing=5)
    v = None
    for i in range(50):
        t = i / 25
        v = est.update(1, np.array([10 + 50 * t, 50.0]), t)
    assert abs(v - 18.0) < 0.5


def test_speed_disabled_without_homography():
    est = SpeedEstimator(None, 100, 100)
    assert est.update(1, np.array([0.0, 0.0]), 0.0) is None


def test_cycle_and_intervals():
    cyc = TrafficLightMonitor(TrafficLightSpec(mode="cycle", cycle_s=60, red_start_s=30, red_duration_s=20,
                                               yellow_duration_s=3), 10, 10)
    assert cyc.state_from_cycle(10) == LightState.GREEN
    assert cyc.state_from_cycle(28) == LightState.YELLOW
    assert cyc.state_from_cycle(35) == LightState.RED
    assert cyc.state_from_cycle(95) == LightState.RED  # cycle suivant
    itv = TrafficLightMonitor(TrafficLightSpec(mode="intervals", red_intervals=[(5, 8)]), 10, 10)
    assert itv.update(None, 6) == LightState.RED
    assert itv.update(None, 9) == LightState.GREEN


def test_hsv_reading_and_elapsed():
    red = np.zeros((20, 20, 3), np.uint8)
    red[5:15, 5:15] = (0, 0, 255)
    green = np.zeros((20, 20, 3), np.uint8)
    green[5:15, 5:15] = (0, 255, 0)
    assert classify_light_roi(red)[0] == LightState.RED
    assert classify_light_roi(green)[0] == LightState.GREEN
    assert classify_light_roi(np.zeros((20, 20, 3), np.uint8))[0] == LightState.UNKNOWN

    mon = TrafficLightMonitor(TrafficLightSpec(mode="hsv", roi=(0, 0, 1, 1), smoothing_frames=1), 20, 20)
    mon.update(green, 0.0)
    mon.update(red, 1.0)
    assert mon.state == LightState.RED
    assert abs(mon.elapsed_in_state(2.5) - 1.5) < 1e-9


def test_speeding_detector_flags_once():
    det = SpeedingDetector(50.0, min_samples=2, video_name="demo")
    obj = TrackedObject(1, (0, 0, 10, 10), "voiture", 0.9)
    kwargs = dict(class_of=lambda k: "voiture", speed_of=lambda k: 62.0, samples_of=lambda k: 2)
    first = det.update([obj], 1, 0.1, **kwargs)
    second = det.update([obj], 2, 0.2, **kwargs)
    assert len(first) == 1 and first[0].type == "exces_vitesse" and first[0].speed_kmh == 62.0
    assert second == []

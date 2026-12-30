"""Comptage sans ligne (TrackCounter) : véhicules en mouvement comptés une fois, sur toute l'image."""
from pathlib import Path

from vehicle_counter.config import GENERIC_SCENE, SceneConfig, find_scene_for_video, generic_scene_path, load_config
from vehicle_counter.counter import LineCounter, TrackCounter, counting_mode, make_counter
from vehicle_counter.objects import TrackedObject
from vehicle_counter.pipeline import run_video
from vehicle_counter.synthetic import generate

W, H = 960, 540
SCENES = Path(__file__).resolve().parents[1] / "config" / "scenes"


def obj(tid, x, y, w=80, h=50, cls="voiture", conf=0.8):
    """Boîte dont le bas-centre est en (x, y)."""
    return TrackedObject(track_id=tid, bbox=(x - w / 2, y - h, x + w / 2, y), class_name=cls, confidence=conf)


def run(counter, frames, fps=15.0):
    for i, objects in enumerate(frames):
        counter.update(objects, i, i / fps)
    return counter


def test_moving_vehicle_counted_once_with_heading():
    c = run(TrackCounter(W, H), [[obj(1, 100 + 12 * i, 400)] for i in range(40)])
    assert len(c.events) == 1
    ev = c.events[0]
    assert ev.line_id == "image" and ev.direction == "vers la droite" and ev.class_name == "voiture"
    assert c.totals_by_line() == {("image", "vers la droite"): 1}


def test_parked_vehicle_with_jittering_or_growing_box_is_not_counted():
    frames = []
    for i in range(60):
        jitter = (i % 3) - 1
        # boîte qui « respire » et s'élargit d'un seul côté (sortie d'occultation) : pas un déplacement
        w = 40 + min(i, 20) * 4
        frames.append([TrackedObject(1, (300 - 40 + jitter, 350, 300 - 40 + w + jitter, 400 + jitter), "voiture", 0.7)])
    c = run(TrackCounter(W, H), frames)
    assert c.events == []


def test_identity_switch_after_occlusion_is_relinked():
    frames = [[obj(1, 100 + 12 * i, 400)] for i in range(20)]       # piste 1 comptée
    frames += [[] for _ in range(8)]                                  # occultation ~0,5 s
    frames += [[obj(2, 100 + 12 * (28 + i), 400)] for i in range(20)]  # même véhicule, nouvel identifiant
    c = run(TrackCounter(W, H), frames)
    assert len(c.events) == 1 and c.relinked == 1


def test_two_vehicles_are_both_counted():
    frames = [[obj(1, 100 + 12 * i, 400), obj(2, 860 - 12 * i, 250)] for i in range(40)]
    c = run(TrackCounter(W, H), frames)
    assert len(c.events) == 2
    assert {e.direction for e in c.events} == {"vers la droite", "vers la gauche"}


def test_fragment_is_a_duplicate_but_hidden_small_car_is_not():
    # morceau d'un même véhicule (tailles comparables, boîte contenue) : ignoré
    frames = [[obj(1, 100 + 12 * i, 450, w=200, h=150)] for i in range(10)]
    frames += [[obj(1, 100 + 12 * (10 + i), 450, w=200, h=150), obj(3, 100 + 12 * (10 + i) + 20, 440, w=130, h=120)]
               for i in range(20)]
    c = run(TrackCounter(W, H), frames)
    assert len(c.events) == 1 and c.suppressed_duplicates == 1
    # petite voiture cachée derrière un camion (boîte contenue mais 10 fois plus petite) : comptée
    frames = [[obj(1, 100 + 10 * i, 500, w=400, h=250), obj(2, 150 + 10 * i, 420, w=60, h=40)] for i in range(40)]
    c = run(TrackCounter(W, H), frames)
    assert len(c.events) == 2


def test_make_counter_chooses_the_mode():
    ccfg = load_config()["counting"]
    with_lines = SceneConfig.load(SCENES / "demo_carrefour_feu.json")
    generic = SceneConfig.load(generic_scene_path(SCENES))
    assert isinstance(make_counter(with_lines, ccfg, W, H), LineCounter)
    assert isinstance(make_counter(generic, ccfg, W, H), TrackCounter)
    assert counting_mode(with_lines, {**ccfg, "mode": "tracks"}) == "tracks"
    assert generic.counting_lines == [] and generic.name == GENERIC_SCENE


def test_generic_scene_is_never_guessed_from_the_video_name():
    assert find_scene_for_video("image entiere.mp4", SCENES) is None
    assert find_scene_for_video("demo_parking.mp4", SCENES).stem == "demo_parking"


def test_pipeline_without_line_on_synthetic_video(tmp_path):
    paths = generate(tmp_path / "data", duration_s=20.0, fps=25.0)
    scene = SceneConfig.load(paths["scene"])
    cfg = load_config()
    cfg["counting"]["mode"] = "tracks"
    lines = run_video(paths["video"], scene, load_config(), tmp_path / "l", method="baseline", save_video=False)
    tracks = run_video(paths["video"], scene, cfg, tmp_path / "t", method="baseline", save_video=False)
    assert tracks.meta["counting_mode"] == "tracks" and lines.meta["counting_mode"] == "lines"
    assert set(tracks.events["line_id"]) == {"image"}
    # chaque véhicule synthétique traverse l'image : même nombre de véhicules qu'avec la ligne
    assert len(tracks.events) == len(lines.events) > 0
    assert (tmp_path / "t" / "counts_15min.csv").exists()

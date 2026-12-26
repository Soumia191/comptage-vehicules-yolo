"""Feu rouge sous occultation : raccordement de pistes coupées de part et d'autre de la ligne d'arrêt."""
from vehicle_counter.config import StopLineSpec
from vehicle_counter.objects import TrackedObject
from vehicle_counter.traffic_light import LightState
from vehicle_counter.violations import RedLightDetector

W, H, FPS = 1000, 600, 25.0
# ligne d'arrêt horizontale y = 300, x de 300 à 700 ; franchissement interdit = vers le haut (neg)
STOP = StopLineSpec.from_dict({"id": "arret", "p1": [0.3, 0.5], "p2": [0.7, 0.5],
                               "pos_name": "approche", "neg_name": "depart", "violation_direction": "neg"})


def box(cx, ybot, w=60, h=40):
    return (cx - w / 2, ybot - h, cx + w / 2, ybot)


def run(track_frames):
    """track_frames : liste de listes (une par image) de (id, cx, ybot, largeur)."""
    det = RedLightDetector(STOP, W, H, anchor="bottom_center", grace_s=0.5, min_track_hits=3)
    for i, objs in enumerate(track_frames):
        t = 2.0 + i / FPS
        det.update([TrackedObject(tid, box(cx, y, w), "voiture", 0.9) for tid, cx, y, w in objs], i, t,
                   LightState.RED, red_elapsed_s=t, class_of=lambda k: "voiture", speed_of=lambda k: None)
    return det.violations


def masked_crossing(new_x=500, new_w=60, gap_frames=15):
    frames = [[(1, 500, 340 - 2 * i, 60)] for i in range(15)]          # s'approche : y 340 → 312
    frames += [[] for _ in range(gap_frames)]                          # masqué (bus, pick-up…)
    frames += [[(2, new_x, 285 - 2 * i, new_w)] for i in range(10)]   # réapparaît au-delà : y 285 → 267
    return frames


def test_franchissement_masque_reconstitue():
    v = run(masked_crossing())
    assert len(v) == 1 and "reconstitué" in v[0].note and "1→2" in v[0].note


def test_pas_de_raccord_si_gabarit_different():
    assert run(masked_crossing(new_w=15)) == []          # petite voiture lointaine ≠ véhicule masqué


def test_pas_de_raccord_hors_du_segment():
    frames = [[(1, 250, 340 - 2 * i, 60)] for i in range(15)] + [[] for _ in range(10)] + \
             [[(2, 260, 285 - 2 * i, 60)] for i in range(10)]               # voie voisine (x < 300)
    assert run(frames) == []


def test_pas_de_raccord_apres_un_long_masquage():
    assert run(masked_crossing(gap_frames=60)) == []      # 2,4 s > 1,5 s : trop incertain


def test_franchissement_visible_toujours_detecte():
    frames = [[(1, 500, 330 - 3 * i, 60)] for i in range(25)]          # traverse y = 300 sans être masqué
    v = run(frames)
    assert len(v) == 1 and v[0].note == ""

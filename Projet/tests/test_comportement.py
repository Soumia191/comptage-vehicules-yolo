"""Tests de comportement : ce que le système doit faire, quelles que soient les valeurs exactes.

Chaque test change une seule chose dans une situation simple et vérifie le sens de l'effet.
Aucun ne lance YOLO : les véhicules suivis sont donnés directement.
"""
import numpy as np
import pytest

from vehicle_counter.config import HomographySpec, LineSpec, StopLineSpec
from vehicle_counter.counter import LineCounter
from vehicle_counter.objects import TrackedObject
from vehicle_counter.speed import SpeedEstimator
from vehicle_counter.traffic_light import LightState
from vehicle_counter.violations import RedLightDetector, SpeedingDetector

W, H, FPS = 1000, 600, 25.0


def box(cx, cy, size=40):
    return (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)


def count_descent(line: LineSpec, objects_order=lambda objs: objs):
    """Deux véhicules descendent l'image en même temps ; renvoie les totaux par sens."""
    c = LineCounter([line], W, H, anchor="center", min_track_hits=1)
    for i, y in enumerate(range(200, 420, 10)):
        objs = [TrackedObject(1, box(300, y), "voiture", 0.9), TrackedObject(2, box(700, y), "bus", 0.8)]
        c.update(objects_order(objs), i, i / FPS)
    return c.totals_by_line()


LINE = LineSpec("L1", (0.0, 0.5), (1.0, 0.5), pos_name="descendant", neg_name="montant")


def test_inverser_la_ligne_inverse_le_sens_compte():
    direct = count_descent(LINE)
    inverse = count_descent(LineSpec("L1", (1.0, 0.5), (0.0, 0.5), pos_name="descendant", neg_name="montant"))
    assert direct == {("L1", "descendant"): 2}
    assert inverse == {("L1", "montant"): 2}


def test_ordre_des_detections_sans_effet():
    assert count_descent(LINE) == count_descent(LINE, objects_order=lambda objs: list(reversed(objs)))


def test_vehicule_qui_ne_franchit_pas_n_est_pas_compte():
    c = LineCounter([LINE], W, H, anchor="center", min_track_hits=1)
    for i, y in enumerate(range(100, 280, 10)):              # s'arrête avant y = 300
        c.update([TrackedObject(1, box(500, y), "voiture", 0.9)], i, i / FPS)
    assert c.totals_by_line() == {}


@pytest.mark.parametrize("facteur", [1.5, 2.0, 3.0])
def test_vitesse_proportionnelle_au_deplacement(facteur):
    hom = HomographySpec([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (100, 0), (100, 60), (0, 60)])

    def mesure(px_par_s):
        est = SpeedEstimator(hom, W, H, window_s=0.5, smoothing=5)
        v = None
        for i in range(50):
            t = i / FPS
            v = est.update(1, np.array([100 + px_par_s * t, 300.0]), t)
        return v

    v1, v2 = mesure(80), mesure(80 * facteur)
    assert v2 == pytest.approx(v1 * facteur, rel=0.03)


STOP = StopLineSpec.from_dict({"id": "arret", "p1": [0.3, 0.5], "p2": [0.7, 0.5],
                               "pos_name": "approche", "neg_name": "depart", "violation_direction": "neg"})


def alertes_feu(light: LightState, retard_s: float):
    """Un véhicule franchit la ligne d'arrêt (vers le haut) `retard_s` secondes après le passage au rouge."""
    det = RedLightDetector(STOP, W, H, anchor="bottom_center", grace_s=0.5, min_track_hits=3)
    t_franchissement = 2.0
    for i in range(30):
        t = 1.4 + i / FPS
        y = 330 - 2.5 * i                                    # traverse y = 300 vers t = 1,88 s
        det.update([TrackedObject(1, (480, y - 40, 540, y), "voiture", 0.9)], i, t, light,
                   red_elapsed_s=retard_s + (t - t_franchissement), class_of=lambda k: "voiture",
                   speed_of=lambda k: None)
    return det.violations


def test_feu_vert_jamais_d_alerte():
    assert alertes_feu(LightState.GREEN, 3.0) == []


def test_franchissement_juste_apres_le_rouge_tolere():
    assert alertes_feu(LightState.RED, 0.2) == []           # sous le délai de 0,5 s


def test_franchissement_tardif_au_rouge_signale():
    v = alertes_feu(LightState.RED, 1.5)
    assert len(v) == 1 and v[0].type == "feu_rouge"


def test_exces_de_vitesse_seulement_au_dessus_de_la_limite():
    """Régression : le détecteur plantait (NameError) dès qu'une scène avait une limite de vitesse."""
    det = SpeedingDetector(limit_kmh=50, min_samples=3, video_name="essai")
    vitesses = {1: 42.0, 2: 61.0}
    for i in range(10):
        objs = [TrackedObject(1, box(300, 300), "voiture", 0.9), TrackedObject(2, box(600, 300), "voiture", 0.9)]
        det.update(objs, i, i / FPS, class_of=lambda k: "voiture", speed_of=vitesses.get, samples_of=lambda k: 5)
    assert [v.track_id for v in det.violations] == [2]
    assert det.violations[0].type == "exces_vitesse"

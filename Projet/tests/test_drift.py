"""Surveillance de la dérive : des images de nuit ne ressemblent plus aux vidéos de référence."""
import json

import numpy as np

from vehicle_counter import drift


def ref_jour(n=60, seed=0):
    r = np.random.default_rng(seed)
    return {"luminosite": list(0.55 + 0.03 * r.standard_normal(n)), "contraste": list(0.22 + 0.02 * r.standard_normal(n)),
            "videos": ["jour.mp4"]}


def test_mean_shift_en_ecarts_types():
    assert drift.mean_shift([0, 2, 4], [2, 2]) == 0
    assert abs(drift.mean_shift([0, 2, 4], [4]) - 1.0) < 1e-9          # écart-type de la référence = 2


def test_images_de_jour_sans_derive():
    recent = [{"luminosite": v, "contraste": c} for v, c in zip(ref_jour(seed=1)["luminosite"],
                                                               ref_jour(seed=1)["contraste"])]
    res = drift.compare(ref_jour(), recent)
    assert not any(r["derive"] for r in res.values())


def test_images_de_nuit_en_derive():
    recent = [{"luminosite": 0.12, "contraste": 0.08} for _ in range(40)]
    res = drift.compare(ref_jour(), recent)
    assert res["luminosite"]["derive"] and res["luminosite"]["ecart"] > 5


def test_image_stats():
    img = np.full((10, 10, 3), 255, np.uint8)
    assert drift.image_stats(img) == {"luminosite": 1.0, "contraste": 0.0}


def test_commande_code_de_sortie(tmp_path):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(ref_jour()), encoding="utf-8")
    log = tmp_path / "predictions.jsonl"
    log.write_text("\n".join(json.dumps({"luminosite": 0.1, "contraste": 0.05}) for _ in range(35)), encoding="utf-8")
    assert drift.main(["--ref-file", str(ref), "--log", str(log)]) == 1        # DÉRIVE
    log.write_text("\n".join(json.dumps({"luminosite": 0.55, "contraste": 0.22}) for _ in range(35)), encoding="utf-8")
    assert drift.main(["--ref-file", str(ref), "--log", str(log)]) == 0
    log.write_text(json.dumps({"luminosite": 0.5}), encoding="utf-8")
    assert drift.main(["--ref-file", str(ref), "--log", str(log)]) == 2        # trop peu de relevés

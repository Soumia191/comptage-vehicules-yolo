"""API FastAPI : contrat, clé, rôles, validation, CORS, surveillance.

TestClient envoie les requêtes directement à l'application, sans serveur. Le détecteur et le comptage
sont remplacés par des faux : les tests ne lancent jamais YOLO et ne touchent pas aux vrais logs/.
"""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vehicle_counter.api.main import create_app
from vehicle_counter.api.settings import Settings
from vehicle_counter.rag import PAS_TROUVE, RagEngine

KEY, ADMIN = "cle-test", "cle-admin-test"
H, HA = {"X-API-Key": KEY}, {"X-API-Key": ADMIN}


class FakeDetector:
    def detect(self, image):
        return [{"class_name": "voiture", "confidence": 0.91, "bbox": [1, 2, 30, 40]},
                {"class_name": "bus", "confidence": 0.62, "bbox": [50, 10, 90, 60]}]


def fake_count(video, scene_path, sans_ligne, stride, out_dir):
    return {"counting_mode": "tracks" if sans_ligne else "lines", "n_vehicules": 3, "n_alertes": 1,
            "par_sens": [{"ligne": "L1", "sens": "nord", "nombre": 3}], "par_classe": {"voiture": 3},
            "speed_mode": "aucune", "processing_fps": 12.5}


def png(w=64, h=48, value=120) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), value, np.uint8))
    return buf.tobytes()


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "README.md").write_text("# Projet\n\n## Vitesse\n\nLa vitesse est calculée par homographie à "
                                        "partir de quatre points calibrés au sol.\n", encoding="utf-8")
    return RagEngine(tmp_path, use_embeddings=False)


def make(tmp_path, corpus=None, detector=None, **kw):
    st = Settings(api_key=KEY, admin_api_key=ADMIN, log_dir=tmp_path / "logs", rate_limit_per_min=0,
                  cors_origins=["http://localhost:5000"], **kw)
    app = create_app(st, detector=detector, index=corpus, count_fn=fake_count, load_models=False)
    return TestClient(app), app


@pytest.fixture
def client(tmp_path, corpus):
    c, _ = make(tmp_path, corpus, FakeDetector())
    return c


def test_health_public(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] and r.json()["index_loaded"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "fausse"}])
def test_v1_exige_une_cle_valide(client, headers):
    assert client.get("/v1/scenes", headers=headers).status_code == 401


def test_scenes(client):
    r = client.get("/v1/scenes", headers=H)
    assert r.status_code == 200 and any(s["key"] == "demo_parking" for s in r.json())


def test_detect_et_releve_pour_la_derive(tmp_path, corpus):
    c, _ = make(tmp_path, corpus, FakeDetector())
    r = c.post("/v1/detect", headers=H, files={"image": ("a.png", png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["n_vehicules"] == 2 and body["par_classe"] == {"voiture": 1, "bus": 1}
    assert abs(body["luminosite"] - 120 / 255) < 0.01
    rec = json.loads((tmp_path / "logs" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["n_vehicules"] == 2 and "luminosite" in rec and "bbox" not in rec


def test_detect_sans_modele_503(tmp_path, corpus):
    c, _ = make(tmp_path, corpus, detector=None)
    assert c.post("/v1/detect", headers=H, files={"image": ("a.png", png(), "image/png")}).status_code == 503
    assert c.get("/health").json()["model_loaded"] is False


CAS_REFUSES = [
    ("pas une image", "/v1/detect", {"files": {"image": ("a.txt", b"bonjour", "text/plain")}}, 415),
    ("image illisible", "/v1/detect", {"files": {"image": ("a.png", b"pas des pixels", "image/png")}}, 422),
    ("champ image manquant", "/v1/detect", {"files": {"autre": ("a.png", png(), "image/png")}}, 422),
    ("vidéo au mauvais format", "/v1/count", {"files": {"video": ("a.txt", b"x", "text/plain")}}, 415),
    ("pas absurde", "/v1/count", {"files": {"video": ("a.mp4", b"x", "video/mp4")}, "data": {"stride": "9"}}, 422),
    ("scène inconnue", "/v1/count", {"files": {"video": ("a.mp4", b"x", "video/mp4")}, "data": {"scene": "nulle"}}, 404),
    ("question trop courte", "/v1/question", {"json": {"question": "?"}}, 422),
    ("champ en trop", "/v1/question", {"json": {"question": "Comment ?", "role": "admin"}}, 422),
    ("k hors bornes", "/v1/question", {"json": {"question": "La vitesse ?", "k": 50}}, 422),
    ("mauvaise route", "/v1/predcit", {"json": {}}, 404),
]


@pytest.mark.parametrize("description, url, kwargs, attendu", CAS_REFUSES, ids=[c[0] for c in CAS_REFUSES])
def test_requete_refusee(client, description, url, kwargs, attendu):
    assert client.post(url, headers=H, **kwargs).status_code == attendu


def test_image_trop_grosse_413(tmp_path, corpus):
    c, _ = make(tmp_path, corpus, FakeDetector(), max_image_mb=0)
    assert c.post("/v1/detect", headers=H, files={"image": ("a.png", png(), "image/png")}).status_code == 413


def test_count(client):
    r = client.post("/v1/count", headers=H, files={"video": ("rue.mp4", b"x", "video/mp4")},
                    data={"stride": "2"})
    assert r.status_code == 200
    body = r.json()
    assert body["scene"] == "image_entiere" and body["counting_mode"] == "tracks"    # vidéo inconnue : sans ligne
    assert body["par_sens"][0]["nombre"] == 3


def test_question_avec_sources_et_hors_corpus(client):
    r = client.post("/v1/question", headers=H, json={"question": "Comment la vitesse est-elle calculée ?"})
    assert r.status_code == 200 and r.json()["sources"] and "README.md" in r.json()["sources"][0]
    r = client.post("/v1/question", headers=H, json={"question": "Quelle est la capitale de l'Australie ?"})
    assert r.json()["reponse"] == PAS_TROUVE and r.json()["sources"] == []


def test_question_sans_index_503(tmp_path):
    c, _ = make(tmp_path, None, FakeDetector())
    assert c.post("/v1/question", headers=H, json={"question": "La vitesse ?"}).status_code == 503


def test_reindex_reserve_a_l_admin(client):
    assert client.post("/v1/reindex", headers=H).status_code == 403
    r = client.post("/v1/reindex", headers=HA)
    assert r.status_code == 200 and r.json()["n_passages"] > 0


def test_serveur_sans_cle_configuree_500(tmp_path):
    app = create_app(Settings(log_dir=tmp_path), detector=FakeDetector(), load_models=False)
    assert TestClient(app).get("/v1/scenes", headers=H).status_code == 500


def test_cors_origine_autorisee_seulement(client):
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-api-key"}
    ok = client.options("/v1/detect", headers={"Origin": "http://localhost:5000", **pre})
    ko = client.options("/v1/detect", headers={"Origin": "http://localhost:5001", **pre})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5000"
    assert "access-control-allow-origin" not in ko.headers


def test_limite_de_debit_429(tmp_path):
    app = create_app(Settings(api_key=KEY, log_dir=tmp_path, rate_limit_per_min=3), detector=FakeDetector(),
                     load_models=False)
    c = TestClient(app)
    codes = [c.get("/health").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_stats_comptent_les_requetes(client):
    client.get("/health")
    client.get("/v1/scenes")
    s = client.get("/stats").json()
    assert s["par_route"]["/health"] >= 1 and s["par_code"]["401"] >= 1


def test_cle_laissee_a_changez_moi_comptee_absente(monkeypatch):
    from vehicle_counter.api.settings import Settings, secret_or_none
    monkeypatch.setenv("TRAFFICVISION_API_KEY", "changez-moi")
    monkeypatch.setenv("TRAFFICVISION_ADMIN_API_KEY", "changez-moi-aussi")
    s = Settings.from_env()
    assert s.api_key is None and s.admin_api_key is None
    assert secret_or_none("une-vraie-cle") == "une-vraie-cle" and secret_or_none("") is None


def test_fichier_env_lu_sans_ecraser(tmp_path, monkeypatch):
    from vehicle_counter.api.settings import load_dotenv
    env = tmp_path / ".env"
    env.write_text("# commentaire\nTV_TEST_A=depuis-env\nTV_TEST_B='deja'\n", encoding="utf-8")
    monkeypatch.delenv("TV_TEST_A", raising=False)
    monkeypatch.setenv("TV_TEST_B", "existante")
    load_dotenv(env)
    import os
    assert os.environ["TV_TEST_A"] == "depuis-env" and os.environ["TV_TEST_B"] == "existante"
    monkeypatch.delenv("TV_TEST_A")

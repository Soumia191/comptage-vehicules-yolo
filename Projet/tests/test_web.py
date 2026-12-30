"""Tests de l'interface web Flask : comptes, rôles, droits d'accès, analyses et alertes."""
from __future__ import annotations

import html
import io
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("flask_sqlalchemy")
pytest.importorskip("flask_login")

from web import create_app  # noqa: E402
from web.config import TestConfig  # noqa: E402
from web.extensions import db  # noqa: E402
from web.models import (  # noqa: E402
    Alert,
    AlertStatus,
    Analysis,
    AnalysisStatus,
    Role,
    Scene,
    User,
    VehicleCount,
    Video,
)
from web.services.analysis_runner import import_results, run_analysis  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def app(tmp_path):
    app = create_app(TestConfig, UPLOAD_DIR=tmp_path / "uploads", RESULTS_DIR=tmp_path / "resultats",
                     CALIBRATION_DIR=tmp_path / "calibrations")
    with app.app_context():
        admin = User.query.filter_by(role=Role.ADMIN).first()
        admin.must_change_password = False
        user = User(username="ingenieur", email="ing@commune.ma", full_name="Ingénieure Trafic", role=Role.USER)
        user.set_password("Trafic2026")
        other = User(username="autre", email="autre@commune.ma", full_name="Autre Utilisateur", role=Role.USER)
        other.set_password("Autre2026")
        db.session.add_all([user, other])
        db.session.commit()
    yield app


def text(response) -> str:
    return html.unescape(response.get_data(as_text=True))


def login(client, ident, password):
    return client.post("/connexion", data={"identifiant": ident, "mot_de_passe": password}, follow_redirects=True)


def make_analysis(app, username="ingenieur", status=AnalysisStatus.DONE, out_dir=None):
    with app.app_context():
        user = User.query.filter_by(username=username).first()
        scene = Scene.query.filter_by(key="demo_carrefour_feu").first()
        video = Video(owner=user, original_name="demo_carrefour_feu.mp4",
                      stored_path=str(ROOT / "data" / "videos" / "demo_carrefour_feu.mp4"), is_demo=True,
                      duration_s=51.4, fps=29.97, width=1280, height=720)
        a = Analysis(owner=user, video=video, scene=scene, status=status, out_dir=str(out_dir) if out_dir else None)
        db.session.add_all([video, a])
        db.session.commit()
        return a.id


def write_results(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"video": "v", "frame": 10, "timestamp_s": 1.0, "track_id": 1, "line_id": "L1", "direction": "approche",
         "direction_sign": 1, "class_name": "voiture", "confidence": .9, "speed_kmh": 42.0},
        {"video": "v", "frame": 40, "timestamp_s": 4.0, "track_id": 2, "line_id": "L1", "direction": "approche",
         "direction_sign": 1, "class_name": "voiture", "confidence": .9, "speed_kmh": 47.0},
        {"video": "v", "frame": 90, "timestamp_s": 12.0, "track_id": 3, "line_id": "L2", "direction": "depart",
         "direction_sign": -1, "class_name": "camion", "confidence": .8, "speed_kmh": None},
    ]).to_csv(out / "events.csv", index=False)
    pd.DataFrame([{"video": "v", "interval_index": 0, "interval_start_s": 0, "line_id": "L1",
                   "direction": "approche", "class_name": "voiture", "count": 2}]).to_csv(out / "counts_15min.csv",
                                                                                      index=False)
    pd.DataFrame([{"video": "v", "type": "feu_rouge", "frame": 540, "timestamp_s": 18.1, "track_id": 282,
                   "class_name": "voiture", "speed_kmh": 21.4, "light_state": "rouge", "red_elapsed_s": 6.0,
                   "clip_path": "C:\\outputs\\clips\\feu_rouge_x.mp4", "note": "franchissement reconstitué"}]
                 ).to_csv(out / "violations.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"processing_fps": 14.2, "video_info": {
        "fps": 29.97, "width": 1280, "height": 720, "duration_s": 51.4}}), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- comptes et rôles
def test_default_admin_created_with_forced_password_change(tmp_path):
    app = create_app(TestConfig, UPLOAD_DIR=tmp_path / "u", RESULTS_DIR=tmp_path / "r")
    with app.app_context():
        admin = User.query.one()
        assert admin.is_admin and admin.must_change_password
    client = app.test_client()
    r = login(client, "admin", "Admin@2026")
    assert "Mot de passe provisoire" in text(r)
    assert client.get("/admin/").status_code == 302                  # bloqué tant que le mot de passe n'est pas changé


def test_registration_requires_admin_activation(app):
    client = app.test_client()
    r = client.post("/inscription", data={"full_name": "Nouvel Agent", "username": "agent", "email": "agent@x.ma",
                                          "mot_de_passe": "Agent2026", "confirmation": "Agent2026"},
                    follow_redirects=True)
    assert "doit l'activer" in text(r)
    r = login(client, "agent", "Agent2026")
    assert "pas encore activé" in text(r)
    with app.app_context():
        agent = User.query.filter_by(username="agent").one()
        assert agent.role == Role.USER and not agent.is_active_account


def test_registration_rejects_weak_password_and_duplicates(app):
    client = app.test_client()
    r = client.post("/inscription", data={"full_name": "X", "username": "ingenieur", "email": "bad",
                                          "mot_de_passe": "court", "confirmation": "court"}, follow_redirects=True)
    page = text(r)
    assert "déjà utilisé" in page and "e-mail invalide" in page and "8 caractères" in page


def test_wrong_password_is_refused_and_logged(app):
    client = app.test_client()
    r = login(client, "ingenieur", "mauvais")
    assert "incorrect" in text(r)
    from web.models import ActivityLog
    with app.app_context():
        assert ActivityLog.query.filter_by(action="connexion_echouee").count() == 1


def test_user_cannot_open_admin_pages(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    for url in ("/admin/", "/admin/utilisateurs", "/admin/scenes", "/admin/journal", "/admin/analyses"):
        assert client.get(url).status_code == 403
    assert client.get("/tableau-de-bord").status_code == 200


def test_admin_creates_edits_and_deactivates_user(app):
    client = app.test_client()
    login(client, "admin", "Admin@2026")
    r = client.post("/admin/utilisateurs/nouveau", data={"full_name": "Opérateur Nuit", "username": "operateur",
                                                         "email": "op@commune.ma", "role": Role.USER,
                                                         "mot_de_passe": "Operateur1"}, follow_redirects=True)
    assert "créé" in text(r)
    with app.app_context():
        op = User.query.filter_by(username="operateur").one()
        op_id = op.id
    client.post(f"/admin/utilisateurs/{op_id}/modifier", data={"full_name": "Opérateur Nuit", "username": "operateur",
                                                                "email": "op@commune.ma", "role": Role.ADMIN})
    client.post(f"/admin/utilisateurs/{op_id}/etat")
    with app.app_context():
        op = db.session.get(User, op_id)
        assert op.role == Role.ADMIN and not op.is_active_account


def test_last_admin_cannot_be_demoted_or_deleted(app):
    client = app.test_client()
    login(client, "admin", "Admin@2026")
    with app.app_context():
        admin_id = User.query.filter_by(username="admin").one().id
    r = client.post(f"/admin/utilisateurs/{admin_id}/modifier", data={"full_name": "A", "username": "admin",
                                                                       "email": "admin@trafficvision.local",
                                                                       "role": Role.USER}, follow_redirects=True)
    assert "propre rôle" in text(r)
    client.post(f"/admin/utilisateurs/{admin_id}/supprimer")
    with app.app_context():
        assert db.session.get(User, admin_id).is_admin


def test_reset_password_forces_change(app):
    client = app.test_client()
    login(client, "admin", "Admin@2026")
    with app.app_context():
        uid = User.query.filter_by(username="ingenieur").one().id
    r = client.post(f"/admin/utilisateurs/{uid}/reinitialiser", follow_redirects=True)
    assert "Mot de passe provisoire" in text(r)
    with app.app_context():
        assert db.session.get(User, uid).must_change_password


def test_csrf_token_required_when_enabled(tmp_path):
    app = create_app(TestConfig, WTF_CSRF_ENABLED=True, UPLOAD_DIR=tmp_path / "u", RESULTS_DIR=tmp_path / "r")
    client = app.test_client()
    assert client.post("/connexion", data={"identifiant": "admin", "mot_de_passe": "Admin@2026"}).status_code == 400


# ----------------------------------------------------------------------------- analyses
def test_scenes_are_synchronised_from_config(app):
    with app.app_context():
        keys = {s.key for s in Scene.query.all()}
    assert {"demo_carrefour_feu", "demo_parking"} <= keys


def test_new_analysis_with_demo_video_detects_scene_and_queues(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/analyses/nouvelle", data={"source": "demo", "demo": "demo_carrefour_feu.mp4", "scene": "auto",
                                                "methode": "yolo", "modele": "auto", "pas": "2"})
    assert r.status_code == 302
    with app.app_context():
        a = Analysis.query.one()
        assert a.scene.key == "demo_carrefour_feu" and a.status == AnalysisStatus.PENDING and a.stride == 2
        assert a.video.is_demo and a.video.width > 0


def test_wrong_scene_is_refused_unless_forced(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    with app.app_context():
        parking = Scene.query.filter_by(key="demo_parking").one().id
    data = {"source": "demo", "demo": "demo_carrefour_feu.mp4", "scene": str(parking), "methode": "yolo",
            "modele": "auto", "pas": "1"}
    r = client.post("/analyses/nouvelle", data=data, follow_redirects=True)
    assert "autre caméra" in text(r)
    with app.app_context():
        assert Analysis.query.count() == 0
    client.post("/analyses/nouvelle", data={**data, "forcer": "1"})
    with app.app_context():
        assert Analysis.query.count() == 1


def test_upload_rejects_unreadable_or_wrong_format(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/analyses/nouvelle", data={"source": "import", "scene": "auto", "methode": "yolo", "modele": "auto",
                                                "pas": "1", "video": (io.BytesIO(b"pas une video"), "notes.txt")},
                    content_type="multipart/form-data", follow_redirects=True)
    assert "Format non pris en charge" in text(r)
    r = client.post("/analyses/nouvelle", data={"source": "import", "scene": "auto", "methode": "yolo", "modele": "auto",
                                                "pas": "1", "video": (io.BytesIO(b"\x00" * 100), "demo_parking.mp4")},
                    content_type="multipart/form-data", follow_redirects=True)
    assert "illisible" in text(r)
    assert not any((Path(app.config["UPLOAD_DIR"])).iterdir())


def test_import_results_fills_counts_and_alerts(app, tmp_path):
    out = write_results(tmp_path / "res")
    aid = make_analysis(app, out_dir=out)
    with app.app_context():
        a = db.session.get(Analysis, aid)
        import_results(a, out)
        db.session.commit()
        assert a.n_events == 3 and a.n_violations == 1 and a.processing_fps == 14.2
        counts = {(c.line_id, c.direction, c.class_name): c.count for c in VehicleCount.query.all()}
        assert counts == {("L1", "approche", "voiture"): 2, ("L2", "depart", "camion"): 1}
        al = Alert.query.one()
        assert al.type == "feu_rouge" and al.status == AlertStatus.PENDING and al.clip_path.endswith("feu_rouge_x.mp4")


def test_run_analysis_with_fake_pipeline(app, tmp_path):
    aid = make_analysis(app, status=AnalysisStatus.PENDING)
    calls = {}

    def fake_run_video(video, scene, cfg, out_dir, method, save_video, stride, progress_cb):
        calls["weights"] = cfg["model"]["weights"]
        progress_cb(50, 100)
        write_results(Path(out_dir))

        class R:
            meta = json.loads((Path(out_dir) / "run_meta.json").read_text())
        return R()

    with app.app_context():
        run_analysis(aid, run_video=fake_run_video)
        a = db.session.get(Analysis, aid)
        assert a.status == AnalysisStatus.DONE and a.progress == 100 and a.n_events == 3
        assert Path(calls["weights"]).name == "yolo26n.pt"


def test_run_analysis_failure_is_reported(app):
    aid = make_analysis(app, status=AnalysisStatus.PENDING)

    def broken(*a, **k):
        raise RuntimeError("vidéo corrompue")

    with app.app_context():
        run_analysis(aid, run_video=broken)
        a = db.session.get(Analysis, aid)
        assert a.status == AnalysisStatus.FAILED and "vidéo corrompue" in a.error_message


def test_results_page_charts_and_csv_download(app, tmp_path):
    out = write_results(tmp_path / "res")
    aid = make_analysis(app, out_dir=out)
    with app.app_context():
        import_results(db.session.get(Analysis, aid), out)
        db.session.commit()
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    page = text(client.get(f"/analyses/{aid}"))
    assert "Véhicules comptés" in page and "franchissement reconstitué" in page
    charts = client.get(f"/api/analyses/{aid}/graphiques").get_json()
    assert charts["classes"]["labels"] == ["voiture", "camion"] and charts["speed_stats"]["n"] == 2
    r = client.get(f"/analyses/{aid}/fichier/evenements")
    assert r.status_code == 200 and b"timestamp_s" in r.data


def test_users_only_see_their_own_analyses(app, tmp_path):
    aid = make_analysis(app, username="ingenieur", out_dir=write_results(tmp_path / "res"))
    client = app.test_client()
    login(client, "autre", "Autre2026")
    assert client.get(f"/analyses/{aid}").status_code == 403
    assert client.get(f"/analyses/{aid}/fichier/evenements").status_code == 403
    assert client.get(f"/api/analyses/{aid}/etat").status_code == 403
    client.post("/deconnexion")
    login(client, "admin", "Admin@2026")
    assert client.get(f"/analyses/{aid}").status_code == 200           # l'administrateur voit tout


def test_alert_decision_is_recorded(app, tmp_path):
    out = write_results(tmp_path / "res")
    aid = make_analysis(app, out_dir=out)
    with app.app_context():
        import_results(db.session.get(Analysis, aid), out)
        db.session.commit()
        alert_id = Alert.query.one().id
    client = app.test_client()
    login(client, "autre", "Autre2026")
    assert client.post(f"/alertes/{alert_id}/decision", data={"decision": "confirmee"}).status_code == 403
    client.post("/deconnexion")
    login(client, "ingenieur", "Trafic2026")
    client.post(f"/alertes/{alert_id}/decision", data={"decision": "rejetee", "commentaire": "piéton masquant",
                                                       "retour": "https://exemple.com"})
    with app.app_context():
        al = db.session.get(Alert, alert_id)
        assert al.status == AlertStatus.REJECTED and al.reviewed_by.username == "ingenieur"
        assert al.review_comment == "piéton masquant"


def test_admin_dashboard_statistics(app, tmp_path):
    out = write_results(tmp_path / "res")
    aid = make_analysis(app, out_dir=out)
    with app.app_context():
        import_results(db.session.get(Analysis, aid), out)
        db.session.commit()
        from web.services.stats import admin_overview
        ov = admin_overview()
        assert ov["vehicles"] == 3 and ov["pending_alerts"] == 1 and ov["n_users"] == 3
    client = app.test_client()
    login(client, "admin", "Admin@2026")
    assert "Véhicules comptés" in text(client.get("/admin/"))


def test_admin_scene_upload_is_validated(app, tmp_path):
    app.config["SCENES_DIR"] = tmp_path / "scenes"
    (tmp_path / "scenes").mkdir()
    client = app.test_client()
    login(client, "admin", "Admin@2026")
    bad = io.BytesIO(json.dumps({"name": "x", "counting_lines": [{"id": "A", "p1": [0, 0]}]}).encode())
    r = client.post("/admin/scenes", data={"scene": (bad, "x.json")}, content_type="multipart/form-data",
                    follow_redirects=True)
    assert "Scène refusée" in text(r)
    good = {"name": "Rond-point Hay Hassani", "counting_lines": [
        {"id": "L1", "p1": [0.1, 0.5], "p2": [0.9, 0.5], "pos_name": "entrant", "neg_name": "sortant"}]}
    r = client.post("/admin/scenes", data={"scene": (io.BytesIO(json.dumps(good).encode()), "rp.json")},
                    content_type="multipart/form-data", follow_redirects=True)
    assert "enregistrée" in text(r)
    assert (tmp_path / "scenes" / "rond_point_hay_hassani.json").exists()


# ----------------------------------------------------------------------------- accueil et caméra en direct
def test_home_page_is_public_and_redirects_logged_in_users(app):
    client = app.test_client()
    r = client.get("/")
    assert r.status_code == 200 and "Comptez le trafic" in text(r)
    login(client, "ingenieur", "Trafic2026")
    r = client.get("/")
    assert r.status_code == 302 and r.headers["Location"].endswith("/tableau-de-bord")


def test_camera_page_loads_for_users(app):
    client = app.test_client()
    assert client.get("/camera/").status_code == 302                 # connexion obligatoire
    login(client, "ingenieur", "Trafic2026")
    page = text(client.get("/camera/"))
    assert "Démarrer le comptage" in page and "Réservée aux administrateurs" in page
    assert client.get("/camera/etat").get_json()["running"] is False


def test_parse_source_rules():
    from web.services.live import parse_source
    demos = [ROOT / "data" / "videos" / "demo_parking.mp4"]
    assert parse_source("webcam:0", demos, False).kind == "webcam"
    assert parse_source("demo:demo_parking.mp4", demos, False).value.endswith("demo_parking.mp4")
    for bad in ("webcam:x", "webcam:12", "demo:../secret.mp4", "fichier:/etc/passwd", ""):
        with pytest.raises(ValueError):
            parse_source(bad, demos, True)
    with pytest.raises(PermissionError):
        parse_source("url:rtsp://192.168.1.20/stream", demos, False)
    with pytest.raises(ValueError):
        parse_source("url:file:///etc/passwd", demos, True)
    assert parse_source("url:rtsp://user:mdp@192.168.1.20:554/s", demos, True).label == "Caméra IP rtsp://192.168.1.20:554"


def test_drawn_line_scene_validation():
    from web.services.live import drawn_line_scene
    sc = drawn_line_scene((0.1, 0.6), (0.9, 0.6))
    assert sc["counting_lines"][0]["pos_name"] == "sens 1"
    with pytest.raises(ValueError):
        drawn_line_scene((0.5, 0.5), (0.51, 0.5))
    with pytest.raises(ValueError):
        drawn_line_scene((-0.2, 0.5), (0.9, 0.5))


def test_camera_start_rejects_bad_requests(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/camera/demarrer", data={"source": "webcam:x", "scene": "ligne"})
    assert r.status_code == 400 and "webcam" in r.get_json()["error"]
    r = client.post("/camera/demarrer", data={"source": "url:rtsp://10.0.0.5/s", "scene": "ligne"})
    assert r.status_code == 403
    r = client.post("/camera/demarrer", data={"source": "demo:demo_parking.mp4", "scene": "ligne",
                                              "x1": "0.5", "y1": "0.5", "x2": "0.5", "y2": "0.51"})
    assert r.status_code == 400 and "trop courte" in r.get_json()["error"]
    r = client.post("/camera/demarrer", data={"source": "demo:demo_parking.mp4", "scene": "ligne"})
    assert r.status_code == 400 and "ligne" in r.get_json()["error"]


def test_camera_preview_of_demo_video(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.get("/camera/apercu?source=demo:demo_parking.mp4")
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.data[:2] == b"\xff\xd8"


def test_live_session_with_demo_video_as_camera(app):
    pytest.importorskip("ultralytics")
    from web.models import LiveSession
    from web.services.live import engine
    app.config.update(LIVE_REALTIME=False, LIVE_MAX_FRAMES=45)
    owner, other = app.test_client(), app.test_client()
    login(owner, "ingenieur", "Trafic2026")
    login(other, "autre", "Autre2026")
    with app.app_context():
        scene_id = Scene.query.filter_by(key="demo_carrefour_feu").one().id
    r = owner.post("/camera/demarrer", data={"source": "demo:demo_carrefour_feu.mp4", "scene": str(scene_id),
                                             "modele": "yolo26n.pt"})
    assert r.status_code == 200, r.get_json()
    sid = r.get_json()["session_id"]
    assert other.post("/camera/demarrer", data={"source": "webcam:0", "scene": "ligne", "x1": 0, "y1": .5,
                                                "x2": 1, "y2": .5}).status_code == 409
    st = other.get("/camera/etat").get_json()
    if st["running"]:
        assert st["can_stop"] is False
        assert other.post("/camera/arreter").status_code == 403
    engine.wait(timeout=120)
    assert owner.get("/camera/etat").get_json()["running"] is False
    with app.app_context():
        s = db.session.get(LiveSession, sid)
        assert s.status == "terminee", s.error_message
        assert s.frames == 45 and s.ended_at is not None
        assert "par_sens" in s.counts
    r = owner.get(f"/camera/sessions/{sid}/fichier/evenements")
    assert r.status_code == 200 and b"timestamp_s" in r.data
    assert other.get(f"/camera/sessions/{sid}/fichier/evenements").status_code == 403
    page = text(owner.get("/camera/"))
    assert "Sessions précédentes" in page and "demo_carrefour_feu.mp4" in page
    r = owner.post("/assistant/question", json={"question": "Combien de véhicules ont été comptés ?",
                                                "context": f"camera:{sid}", "model": "extractif"})
    assert r.status_code == 200 and '"n_run"' in r.get_data(as_text=True)


def test_missing_webcam_is_reported(app):
    from web.models import LiveSession
    from web.services.live import engine
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/camera/demarrer", data={"source": "webcam:9", "scene": "ligne",
                                              "x1": .1, "y1": .5, "x2": .9, "y2": .5})
    assert r.status_code == 200
    engine.wait(timeout=60)
    st = client.get("/camera/etat").get_json()
    assert st["running"] is False and "webcam 9" in st["error"]
    with app.app_context():
        s = db.session.get(LiveSession, r.get_json()["session_id"])
        assert s.status == "erreur" and "webcam 9" in s.error_message


# ----------------------------------------------------------------------------- assistant IA (RAG)
def _ndjson(response):
    return [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]


def test_assistant_page_lists_only_own_contexts(app, tmp_path):
    mine = make_analysis(app, username="ingenieur", out_dir=write_results(tmp_path / "a"))
    other = make_analysis(app, username="autre", out_dir=write_results(tmp_path / "b"))
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    page = text(client.get("/assistant/"))
    assert "Sans modèle de langage" in page and f"analyse:{mine}" in page and f"analyse:{other}" not in page


def test_assistant_answers_from_analysis_results(app, tmp_path):
    aid = make_analysis(app, out_dir=write_results(tmp_path / "res"))
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/assistant/question", json={"question": "Combien de véhicules ont été comptés, par classe ?",
                                                 "context": f"analyse:{aid}", "model": "extractif", "k": 4})
    assert r.status_code == 200 and r.mimetype == "application/x-ndjson"
    msgs = _ndjson(r)
    assert msgs[0]["type"] == "meta" and msgs[0]["n_run"] >= 3
    answer = "".join(m["text"] for m in msgs if m["type"] == "token")
    assert "3" in answer and "voiture" in answer
    sources = next(m for m in msgs if m["type"] == "sources")["items"]
    assert sources[0]["rank"] == 0 and sources[0]["kind"] == "run"


def test_assistant_documentation_only_and_llm_fallback(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/assistant/question", json={"question": "Comment la vitesse est-elle calculée ?",
                                                 "context": "", "model": "ollama:modele-absent", "k": 3})
    msgs = _ndjson(r)
    assert any(m["type"] == "notice" for m in msgs)             # Ollama absent : réponse par extraits
    assert any(m["type"] == "token" and m["text"] for m in msgs)


def test_assistant_refuses_other_users_analysis_and_empty_question(app, tmp_path):
    other = make_analysis(app, username="autre", out_dir=write_results(tmp_path / "b"))
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    assert client.post("/assistant/question", json={"question": "Combien ?", "context": f"analyse:{other}"}
                       ).status_code == 403
    assert client.post("/assistant/question", json={"question": "  "}).status_code == 400


# ------------------------------------------------------------------ comptage sans ligne
def _tiny_video(path: Path, n: int = 12) -> Path:
    import cv2
    import numpy as np
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    for i in range(n):
        frame = np.full((64, 96, 3), 40, np.uint8)
        cv2.rectangle(frame, (5 + 5 * i, 20), (25 + 5 * i, 40), (200, 200, 200), -1)
        wr.write(frame)
    wr.release()
    return path


def test_unknown_video_falls_back_to_counting_without_line(app, tmp_path):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    vid = _tiny_video(tmp_path / "ma_rue.mp4")
    r = client.post("/analyses/nouvelle", data={"source": "import", "scene": "auto", "methode": "yolo", "modele": "auto",
                                                "pas": "1", "video": (io.BytesIO(vid.read_bytes()), "ma rue du quartier.mp4")},
                    content_type="multipart/form-data", follow_redirects=True)
    assert "comptage sans ligne" in text(r)
    with app.app_context():
        a = Analysis.query.one()
        assert a.scene.key == "image_entiere" and a.scene.is_generic
        assert a.scene.label.startswith("Sans ligne")
    page = text(client.get(f"/analyses/{a.id}"))
    assert "Sans ligne : toute l'image" in page


def test_generic_scene_can_be_chosen_for_any_video(app):
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    with app.app_context():
        generic = Scene.query.filter_by(key="image_entiere").one().id
    page = text(client.get("/analyses/nouvelle"))
    assert "Sans ligne : toute l'image" in page
    # pas de refus « autre caméra » : la scène générique n'a ni ligne ni calibration
    client.post("/analyses/nouvelle", data={"source": "demo", "demo": "demo_carrefour_feu.mp4", "scene": str(generic),
                                            "methode": "yolo", "modele": "auto", "pas": "2"})
    with app.app_context():
        assert Analysis.query.one().scene_id == generic


def test_stats_label_for_counting_without_line(app, tmp_path):
    from web.services.stats import analysis_charts
    out = tmp_path / "res"
    out.mkdir()
    pd.DataFrame([{"video": "v", "frame": 1, "timestamp_s": 1.0, "track_id": 1, "line_id": "image",
                   "direction": "vers la droite", "direction_sign": 0, "class_name": "voiture", "confidence": 0.9,
                   "speed_kmh": None}]).to_csv(out / "events.csv", index=False)
    aid = make_analysis(app, out_dir=out)
    with app.app_context():
        charts = analysis_charts(db.session.get(Analysis, aid))
        assert charts["directions"]["labels"] == ["vers la droite"]


def test_live_session_without_line(app):
    pytest.importorskip("ultralytics")
    from web.models import LiveSession
    from web.services.live import engine
    app.config.update(LIVE_REALTIME=False, LIVE_MAX_FRAMES=40)
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    assert "Sans ligne : tous les véhicules en mouvement" in text(client.get("/camera/"))
    r = client.post("/camera/demarrer", data={"source": "demo:demo_carrefour_feu.mp4", "scene": "sans_ligne",
                                              "modele": "yolo26n.pt"})
    assert r.status_code == 200, r.get_json()
    sid = r.get_json()["session_id"]
    engine.wait(timeout=120)
    with app.app_context():
        s = db.session.get(LiveSession, sid)
        assert s.status == "terminee", s.error_message
        assert s.scene_name.startswith("Sans ligne") and s.frames == 40


# ------------------------------------------------------------------ vitesse : calibration en 4 clics
CALIB = {"c_x1": "0.30", "c_y1": "0.80", "c_x2": "0.62", "c_y2": "0.80", "c_x3": "0.58", "c_y3": "0.55",
         "c_x4": "0.36", "c_y4": "0.55", "c_largeur": "3.5", "c_longueur": "10"}


def test_calibration_page_rights_and_image(app, tmp_path):
    aid = make_analysis(app, out_dir=write_results(tmp_path / "res"))
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    page = text(client.get(f"/analyses/{aid}"))
    assert "Calibrer la vitesse" in page
    assert "Cliquez ses 4 coins" in text(client.get(f"/analyses/{aid}/calibration"))
    img = client.get(f"/analyses/{aid}/calibration/image")
    assert img.status_code == 200 and img.data[:2] == b"\xff\xd8"
    admin = app.test_client()
    login(admin, "admin", "Admin@2026")                # l'administrateur peut aussi calibrer
    assert admin.get(f"/analyses/{aid}/calibration").status_code == 200
    other = app.test_client()
    login(other, "autre", "Autre2026")                 # un autre utilisateur, non
    assert other.get(f"/analyses/{aid}/calibration").status_code == 403
    assert other.get(f"/analyses/{aid}/calibration/image").status_code == 403


def test_calibration_creates_a_new_analysis_that_uses_it(app, tmp_path):
    from web.services.analysis_runner import run_analysis
    from web.services.calibration import load_video_calibration
    aid = make_analysis(app, out_dir=write_results(tmp_path / "res"))
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post(f"/analyses/{aid}/calibration", data=CALIB)
    assert r.status_code == 302
    with app.app_context():
        old = db.session.get(Analysis, aid)
        new = Analysis.query.filter(Analysis.id != aid).one()
        assert new.video_id == old.video_id and new.scene_id == old.scene_id and new.status == AnalysisStatus.PENDING
        assert load_video_calibration(old.video_id)["largeur_m"] == 3.5
        from web.models import ActivityLog
        assert ActivityLog.query.filter_by(action="calibration_enregistree").count() == 1
        seen = {}

        def fake_run_video(video, scene, cfg, out_dir, method, save_video, stride, progress_cb):
            seen["homography"] = scene.homography
            write_results(Path(out_dir))

            class R:
                meta = {"speed_mode": "calibree"}
            return R()

        run_analysis(new.id, run_video=fake_run_video)
        assert seen["homography"].world_points[2] == (3.5, 10.0) or list(seen["homography"].world_points[2]) == [3.5, 10.0]


def test_bad_calibration_is_refused_and_can_be_deleted(app, tmp_path):
    from web.services.calibration import load_video_calibration, save_video_calibration
    aid = make_analysis(app, out_dir=write_results(tmp_path / "res"))
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    bad = dict(CALIB, c_x2="0.58", c_y2="0.55", c_x3="0.62", c_y3="0.80")     # côtés croisés
    r = client.post(f"/analyses/{aid}/calibration", data=bad,
                    follow_redirects=True)
    assert "en faisant le tour" in text(r)
    with app.app_context():
        assert Analysis.query.count() == 1
        vid = db.session.get(Analysis, aid).video_id
        save_video_calibration(vid, {"image_points": [], "world_points": [], "largeur_m": 3.5, "longueur_m": 10})
    client.post(f"/analyses/{aid}/calibration/supprimer", data={})
    with app.app_context():
        assert load_video_calibration(vid) is None


def test_speed_banner_depends_on_calibration(app, tmp_path):
    out = write_results(tmp_path / "res")
    (out / "run_meta.json").write_text(json.dumps({"speed_mode": "approximative"}), encoding="utf-8")
    aid = make_analysis(app, out_dir=out)
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    page = text(client.get(f"/analyses/{aid}"))
    assert "Vitesses approximatives" in page and "≈" in page
    (out / "run_meta.json").write_text(json.dumps({"speed_mode": "calibree"}), encoding="utf-8")
    assert "Vitesses approximatives" not in text(client.get(f"/analyses/{aid}"))


def test_live_session_with_calibration(app):
    pytest.importorskip("ultralytics")
    from web.models import LiveSession
    from web.services.live import engine
    app.config.update(LIVE_REALTIME=False, LIVE_MAX_FRAMES=30)
    client = app.test_client()
    login(client, "ingenieur", "Trafic2026")
    r = client.post("/camera/demarrer", data={"source": "demo:demo_carrefour_feu.mp4", "scene": "sans_ligne",
                                              "modele": "yolo26n.pt", **CALIB})
    assert r.status_code == 200, r.get_json()
    sid = r.get_json()["session_id"]
    engine.wait(timeout=120)
    with app.app_context():
        s = db.session.get(LiveSession, sid)
        assert s.status == "terminee", s.error_message
        meta = json.loads((Path(s.out_dir) / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["speed_mode"] == "calibree" and meta["scene"]["homography"]["world_points"][2] == [3.5, 10.0]


def test_trop_d_essais_de_connexion_bloques(app):
    client = app.test_client()
    for _ in range(5):
        assert client.post("/connexion", data={"identifiant": "admin", "mot_de_passe": "faux"}).status_code == 200
    r = client.post("/connexion", data={"identifiant": "admin", "mot_de_passe": "Admin@2026"})
    assert r.status_code == 429 and "Trop d'essais" in text(r)

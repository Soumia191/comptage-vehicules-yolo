"""Caméra en direct : webcam, caméra IP ou vidéo de démonstration rejouée comme une caméra."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required

from ..extensions import db
from ..main.routes import available_weights, demo_videos
from ..models import LiveSession, Scene, log_activity
from ..security import client_ip
from ..services.analysis_runner import _resolve_weights
from ..services.calibration import parse_calibration
from ..services.live import (
    LiveSource,
    build_live_config,
    drawn_line_scene,
    engine,
    no_line_scene,
    parse_source,
    scene_for_live,
    snapshot,
)
from ..services.scenes import detect_scene

bp = Blueprint("camera", __name__, url_prefix="/camera")

SESSION_FILES = {"evenements": "events.csv", "comptages": "counts_15min.csv"}


def _error(message: str, status: int = 400):
    return jsonify(ok=False, error=message), status


def _source_from(raw: str) -> LiveSource:
    return parse_source(raw, demo_videos(), allow_url=current_user.is_admin)


def _scene_lines(scene: Scene) -> list[dict]:
    try:
        data = json.loads(Path(scene.json_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [{"id": ln.get("id"), "p1": ln.get("p1"), "p2": ln.get("p2")} for ln in data.get("counting_lines", [])]


def _session_or_403(session_id: int) -> LiveSession:
    s = db.session.get(LiveSession, session_id) or abort(404)
    if s.user_id != current_user.id and not current_user.is_admin:
        abort(403)
    return s


@bp.route("/")
@login_required
def index():
    scenes = Scene.query.filter_by(is_enabled=True).order_by(Scene.name).all()
    q = LiveSession.query if current_user.is_admin else LiveSession.query.filter_by(user_id=current_user.id)
    sessions = q.order_by(LiveSession.started_at.desc()).limit(12).all()
    demos = demo_videos()
    demo_scenes = {}
    for p in demos:
        sc = detect_scene(p.name)
        if sc is not None:
            demo_scenes[p.name] = sc.id
    return render_template("camera/index.html", scenes=scenes, demos=demos, sessions=sessions,
                           weights=available_weights(), state=engine.status(),
                           scene_lines={s.id: _scene_lines(s) for s in scenes}, demo_scenes=demo_scenes)


@bp.route("/apercu")
@login_required
def preview():
    if engine.running:
        jpg = engine.latest_jpeg()
        if not jpg:
            return _error("La caméra démarre, réessayez dans un instant.", 409)
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    try:
        src = _source_from(request.args.get("source", ""))
        jpg = snapshot(src)
    except PermissionError as e:
        return _error(str(e), 403)
    except (ValueError, RuntimeError) as e:
        return _error(str(e))
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/demarrer", methods=["POST"])
@login_required
def start():
    from vehicle_counter.config import load_config

    if engine.running:
        st = engine.status()
        return _error(f"La caméra est déjà utilisée par {st.get('user_name', 'un autre utilisateur')}.", 409)
    f = request.form
    try:
        src = _source_from(f.get("source", ""))
        choice = f.get("scene", "ligne")
        if choice == "ligne":
            pts = [float(f.get(k, "")) for k in ("x1", "y1", "x2", "y2")]
            scene_dict = drawn_line_scene((pts[0], pts[1]), (pts[2], pts[3]), top_view=bool(f.get("vue_dessus")))
        elif choice == "sans_ligne":
            scene_dict = no_line_scene(top_view=bool(f.get("vue_dessus")))
            if src.kind == "demo":      # vidéo rejouée d'une caméra connue : on garde sa calibration
                known = detect_scene(Path(src.value).name)
                if known is not None:
                    hom = scene_for_live(known.json_path).get("homography")
                    if hom:
                        scene_dict["homography"] = hom
        else:
            scene = Scene.query.filter_by(id=int(choice) if choice.isdigit() else -1, is_enabled=True).first()
            if scene is None:
                raise ValueError("Scène introuvable.")
            scene_dict = scene_for_live(scene.json_path)
        calib = parse_calibration(f)          # calibration en 4 clics : vitesse exacte
        if calib:
            scene_dict["homography"] = {"image_points": calib["image_points"], "world_points": calib["world_points"]}
    except PermissionError as e:
        return _error(str(e), 403)
    except (ValueError, TypeError) as e:
        return _error(str(e) if str(e) and "could not convert" not in str(e)
                      else "Placez la ligne de comptage sur l'image.")
    weights = f.get("modele", "auto")
    if weights not in available_weights() and weights != "auto":
        return _error("Modèle inconnu.")
    root = Path(current_app.config["PIPELINE_CONFIG"]).resolve().parents[1]
    base = load_config(current_app.config["PIPELINE_CONFIG"])
    chosen = None if weights == "auto" else weights
    if chosen is None and choice.isdigit():
        chosen = db.session.get(Scene, int(choice)).recommended_weights
    cfg = build_live_config(base, _resolve_weights(chosen, root) if chosen else
                            _resolve_weights(base["model"]["weights"], root), bool(f.get("personnes")))

    session = LiveSession(user_id=current_user.id, source_kind=src.kind, source_label=src.label[:255],
                          scene_name=scene_dict.get("name", "scène")[:120],
                          weights=Path(cfg["model"]["weights"]).name)
    db.session.add(session)
    db.session.flush()
    out_dir = Path(current_app.config["RESULTS_DIR"]) / f"camera_{session.id:05d}"
    session.out_dir = str(out_dir)
    log_activity(current_user, "camera_demarree", f"Session #{session.id} : {src.label}", client_ip())
    db.session.commit()
    try:
        engine.start(session_id=session.id, user_id=current_user.id, user_name=current_user.full_name,
                     source=src, scene_dict=scene_dict, cfg=cfg, out_dir=out_dir,
                     realtime=current_app.config.get("LIVE_REALTIME", True),
                     max_frames=current_app.config.get("LIVE_MAX_FRAMES"))
    except RuntimeError as e:
        session.status, session.error_message = "erreur", str(e)
        db.session.commit()
        return _error(str(e), 409)
    return jsonify(ok=True, session_id=session.id)


@bp.route("/arreter", methods=["POST"])
@login_required
def stop():
    st = engine.status()
    if not st.get("running"):
        return jsonify(ok=True, session_id=st.get("session_id"))
    if st.get("user_id") != current_user.id and not current_user.is_admin:
        return _error("Seul l'utilisateur qui a démarré la caméra (ou un administrateur) peut l'arrêter.", 403)
    engine.stop(wait=True)
    return jsonify(ok=True, session_id=st.get("session_id"))


@bp.route("/flux")
@login_required
def stream():
    if not engine.running:
        abort(404)
    return Response(engine.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@bp.route("/etat")
@login_required
def state():
    st = engine.status()
    st["can_stop"] = bool(st.get("running")) and (st.get("user_id") == current_user.id or current_user.is_admin)
    return jsonify(st)


@bp.route("/sessions/<int:session_id>/fichier/<kind>")
@login_required
def session_file(session_id: int, kind: str):
    s = _session_or_403(session_id)
    if kind not in SESSION_FILES or not s.out_dir:
        abort(404)
    path = Path(s.out_dir) / SESSION_FILES[kind]
    if not path.exists():
        abort(404)
    return send_file(path, as_attachment=True, download_name=f"camera{s.id}_{path.name}")


@bp.route("/sessions/<int:session_id>/supprimer", methods=["POST"])
@login_required
def session_delete(session_id: int):
    s = _session_or_403(session_id)
    if engine.running and engine.status().get("session_id") == s.id:
        flash("Arrêtez la caméra avant de supprimer cette session.", "warning")
        return redirect(url_for("camera.index"))
    if s.out_dir:
        root = Path(current_app.config["RESULTS_DIR"]).resolve()
        target = Path(s.out_dir).resolve()
        if root in target.parents and target.exists():
            shutil.rmtree(target, ignore_errors=True)
    db.session.delete(s)
    db.session.commit()
    flash("Session supprimée.", "success")
    return redirect(url_for("camera.index"))

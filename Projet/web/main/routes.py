"""Espace utilisateur : tableau de bord, analyses, résultats, alertes, fichiers."""
from __future__ import annotations

import uuid
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from vehicle_counter.config import GENERIC_SCENE

from ..extensions import db
from ..models import Alert, AlertStatus, Analysis, AnalysisStatus, Scene, Video, log_activity, now
from ..security import client_ip, safe_back
from ..services import stats
from ..services.analysis_runner import browser_version, runner
from ..services.calibration import (
    calibration_frame,
    delete_video_calibration,
    load_video_calibration,
    parse_calibration,
    save_video_calibration,
)
from ..services.scenes import detect_scene, scene_mismatch

bp = Blueprint("main", __name__)
RESULT_FILES = {"evenements": "events.csv", "comptages": "counts_15min.csv", "alertes": "violations.csv"}


# ----------------------------------------------------------------------------- utilitaires
def get_analysis_or_403(analysis_id: int) -> Analysis:
    analysis = db.session.get(Analysis, analysis_id) or abort(404)
    if not analysis.can_be_viewed_by(current_user):
        abort(403)
    return analysis


def demo_videos() -> list[Path]:
    d = Path(current_app.config["DEMO_VIDEOS_DIR"])
    exts = current_app.config["ALLOWED_VIDEO_EXT"]
    return sorted(p for p in d.glob("*") if p.suffix.lower() in exts and not p.stem.endswith("_h264")) \
        if d.exists() else []


def available_weights() -> list[str]:
    root = Path(current_app.config["PIPELINE_CONFIG"]).resolve().parents[1]
    found = {p.name for p in list(root.glob("*.pt")) + list((root / "models").glob("*.pt"))}
    return sorted(found | {"yolo26n.pt", "yolo26s.pt"})


def read_video_info(path: Path) -> dict | None:
    from vehicle_counter.video_io import video_info
    try:
        info = video_info(path)
    except Exception:
        return None
    return info if info.get("width") and info.get("frames") else None


# ----------------------------------------------------------------------------- pages
@bp.route("/")
def home():
    """Page d'accueil publique ; un utilisateur connecté va directement à son tableau de bord."""
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return render_template("main/home.html")


@bp.route("/tableau-de-bord")
@login_required
def dashboard():
    recent = (Analysis.query.filter_by(user_id=current_user.id)
              .order_by(Analysis.created_at.desc()).limit(6).all())
    pending = (Alert.query.join(Analysis).filter(Analysis.user_id == current_user.id,
                                                 Alert.status == AlertStatus.PENDING)
               .order_by(Alert.id.desc()).limit(5).all())
    return render_template("main/dashboard.html", overview=stats.user_overview(current_user),
                           recent=recent, pending=pending)


@bp.route("/analyses")
@login_required
def analyses():
    status = request.args.get("statut", "")
    q = Analysis.query.filter_by(user_id=current_user.id)
    if status in AnalysisStatus.LABELS:
        q = q.filter_by(status=status)
    page = request.args.get("page", 1, type=int)
    pagination = q.order_by(Analysis.created_at.desc()).paginate(page=page, per_page=12, error_out=False)
    return render_template("main/analyses.html", pagination=pagination, status=status)


@bp.route("/analyses/nouvelle", methods=["GET", "POST"])
@login_required
def new_analysis():
    scenes = Scene.query.filter_by(is_enabled=True).order_by(Scene.name).all()
    demos = demo_videos()
    if request.method == "POST":
        source = request.form.get("source", "import")
        method = request.form.get("methode", "yolo")
        stride = request.form.get("pas", 1, type=int)
        weights = request.form.get("modele", "auto")
        save_video = bool(request.form.get("video_annotee"))
        if method not in ("yolo", "baseline") or stride not in (1, 2, 3, 4):
            abort(400)
        # 1. la vidéo : importée ou de démonstration
        if source == "demo":
            name = request.form.get("demo", "")
            match = next((p for p in demos if p.name == name), None)
            if match is None:
                flash("Choisissez une vidéo de démonstration.", "danger")
                return redirect(url_for("main.new_analysis"))
            info = read_video_info(match)
            video = Video(owner_id=current_user.id, original_name=match.name, stored_path=str(match), is_demo=True,
                          size_bytes=match.stat().st_size)
        else:
            file = request.files.get("video")
            if file is None or not file.filename:
                flash("Sélectionnez un fichier vidéo à importer.", "danger")
                return redirect(url_for("main.new_analysis"))
            original = file.filename
            ext = Path(original).suffix.lower()
            if ext not in current_app.config["ALLOWED_VIDEO_EXT"]:
                flash("Format non pris en charge (MP4, AVI, MOV, MKV, M4V).", "danger")
                return redirect(url_for("main.new_analysis"))
            dest = Path(current_app.config["UPLOAD_DIR"]) / f"{uuid.uuid4().hex}{ext}"
            file.save(dest)
            info = read_video_info(dest)
            if info is None:
                dest.unlink(missing_ok=True)
                flash("Cette vidéo est illisible ou vide.", "danger")
                return redirect(url_for("main.new_analysis"))
            # nom d'origine conservé pour l'affichage et la détection de la scène ; fichier stocké sous un nom neutre
            display_name = Path(original.replace("\\", "/")).name[:255] or secure_filename(original)
            video = Video(owner_id=current_user.id, original_name=display_name, stored_path=str(dest),
                          size_bytes=dest.stat().st_size)
        if info:
            video.fps, video.width, video.height = round(info["fps"], 2), info["width"], info["height"]
            video.duration_s = round(info["duration_s"], 1)
        # 2. la scène : celle de la caméra, retrouvée automatiquement sauf choix explicite
        scene_choice = request.form.get("scene", "auto")
        fallback = False
        if scene_choice == "auto":
            scene = detect_scene(video.original_name)
            if scene is None:
                # vidéo d'une caméra inconnue : comptage sans ligne sur toute l'image
                scene = Scene.query.filter_by(key=GENERIC_SCENE, is_enabled=True).first()
                fallback = scene is not None
            if scene is None:
                _discard_upload(video)
                flash("Aucune scène ne correspond à cette vidéo. Choisissez la scène de la caméra "
                      "ou demandez à un administrateur d'en ajouter une.", "warning")
                return redirect(url_for("main.new_analysis"))
        else:
            scene = Scene.query.filter_by(id=int(scene_choice) if scene_choice.isdigit() else -1,
                                          is_enabled=True).first()
            if scene is None:
                _discard_upload(video)
                abort(400)
            if not scene.is_generic and scene_mismatch(scene, video.original_name) and not request.form.get("forcer"):
                _discard_upload(video)
                flash(f"La scène « {scene.name} » décrit une autre caméra : les lignes et la calibration "
                      "seraient fausses. Gardez « Détection automatique » ou cochez « Forcer ».", "warning")
                return redirect(url_for("main.new_analysis"))
        analysis = Analysis(user_id=current_user.id, video=video, scene=scene, method=method, stride=stride,
                            weights=None if weights == "auto" or method == "baseline" else weights,
                            save_video=save_video)
        db.session.add_all([video, analysis])
        db.session.flush()
        log_activity(current_user, "analyse_lancee",
                     f"Analyse #{analysis.id} : {video.original_name} (scène {scene.name}, {method})", client_ip())
        db.session.commit()
        runner.submit(analysis.id)
        if fallback:
            flash("Aucune scène connue pour cette vidéo : comptage sans ligne sur toute l'image (chaque véhicule "
                  "en mouvement est compté une fois ; pas de vitesse ni de feu rouge).", "info")
        flash("Analyse ajoutée à la file d'attente. La page se met à jour automatiquement.", "success")
        return redirect(url_for("main.analysis_detail", analysis_id=analysis.id))
    return render_template("main/new_analysis.html", scenes=scenes, demos=demos, weights=available_weights())


def _discard_upload(video: Video) -> None:
    if not video.is_demo:
        Path(video.stored_path).unlink(missing_ok=True)


@bp.route("/analyses/<int:analysis_id>")
@login_required
def analysis_detail(analysis_id: int):
    analysis = get_analysis_or_403(analysis_id)
    ctx = {"analysis": analysis, "counts": [], "intervals": [], "charts": None, "has_video": False}
    if analysis.status == AnalysisStatus.DONE:
        ctx["counts"] = stats.counts_table(analysis)
        ctx["intervals"] = stats.intervals_table(analysis)
        ctx["charts"] = stats.analysis_charts(analysis)
        ctx["has_video"] = browser_version(Path(analysis.out_dir or "") / "annotated.mp4") is not None
        ctx["files"] = {k: (Path(analysis.out_dir) / v).exists() for k, v in RESULT_FILES.items()}
    return render_template("main/analysis_detail.html", **ctx)


@bp.route("/analyses/<int:analysis_id>/relancer", methods=["POST"])
@login_required
def rerun_analysis(analysis_id: int):
    analysis = get_analysis_or_403(analysis_id)
    if analysis.status != AnalysisStatus.FAILED:
        abort(400)
    analysis.status, analysis.progress, analysis.error_message = AnalysisStatus.PENDING, 0, None
    analysis.started_at = analysis.finished_at = None
    log_activity(current_user, "analyse_relancee", f"Analyse #{analysis.id}", client_ip())
    db.session.commit()
    runner.submit(analysis.id)
    flash("Analyse relancée.", "success")
    return redirect(url_for("main.analysis_detail", analysis_id=analysis.id))


@bp.route("/analyses/<int:analysis_id>/calibration", methods=["GET", "POST"])
@login_required
def calibrate_analysis(analysis_id: int):
    """Calibration de la vitesse en 4 clics ; enregistrée pour la vidéo, puis nouvelle analyse."""
    analysis = get_analysis_or_403(analysis_id)
    current = load_video_calibration(analysis.video_id)
    if request.method == "POST":
        try:
            data = parse_calibration(request.form)
            if data is None:
                raise ValueError("Calibration incomplète : cliquez les 4 coins et donnez les deux longueurs.")
        except ValueError as exc:
            flash(str(exc), "warning")
            return redirect(url_for("main.calibrate_analysis", analysis_id=analysis.id))
        save_video_calibration(analysis.video_id, data)
        new = Analysis(user_id=current_user.id, video=analysis.video, scene=analysis.scene, method=analysis.method,
                       stride=analysis.stride, weights=analysis.weights if analysis.method == "yolo" else None,
                       save_video=analysis.save_video)
        db.session.add(new)
        db.session.flush()
        log_activity(current_user, "calibration_enregistree",
                     f"Vidéo {analysis.video.original_name} : {data['largeur_m']:g} m × {data['longueur_m']:g} m ; "
                     f"analyse #{new.id}", client_ip())
        db.session.commit()
        runner.submit(new.id)
        flash("Calibration enregistrée : une nouvelle analyse de la vidéo est lancée avec la vitesse calibrée.",
              "success")
        return redirect(url_for("main.analysis_detail", analysis_id=new.id))
    return render_template("main/calibration.html", analysis=analysis, current=current)


@bp.route("/analyses/<int:analysis_id>/calibration/image")
@login_required
def calibration_image(analysis_id: int):
    analysis = get_analysis_or_403(analysis_id)
    jpeg = calibration_frame(analysis.video.stored_path)
    if jpeg is None:
        abort(404)
    resp = make_response(jpeg)
    resp.headers["Content-Type"] = "image/jpeg"
    resp.headers["Cache-Control"] = "private, max-age=300"
    return resp


@bp.route("/analyses/<int:analysis_id>/calibration/supprimer", methods=["POST"])
@login_required
def delete_calibration(analysis_id: int):
    analysis = get_analysis_or_403(analysis_id)
    if delete_video_calibration(analysis.video_id):
        log_activity(current_user, "calibration_supprimee", f"Vidéo {analysis.video.original_name}", client_ip())
        db.session.commit()
        flash("Calibration supprimée : les prochaines analyses de cette vidéo n'auront plus de vitesse calibrée "
              "(sauf si la scène en a une).", "info")
    return redirect(url_for("main.calibrate_analysis", analysis_id=analysis.id))


@bp.route("/analyses/<int:analysis_id>/supprimer", methods=["POST"])
@login_required
def delete_analysis(analysis_id: int):
    analysis = get_analysis_or_403(analysis_id)
    if analysis.status == AnalysisStatus.RUNNING:
        flash("Impossible de supprimer une analyse en cours.", "warning")
        return redirect(url_for("main.analysis_detail", analysis_id=analysis.id))
    delete_analysis_files(analysis)
    log_activity(current_user, "analyse_supprimee", f"Analyse #{analysis.id} ({analysis.video.original_name})",
                 client_ip())
    video = analysis.video
    db.session.delete(analysis)
    db.session.flush()
    if not video.analyses:
        if not video.is_demo:
            Path(video.stored_path).unlink(missing_ok=True)
        db.session.delete(video)
    db.session.commit()
    flash("Analyse supprimée.", "success")
    return redirect(safe_back(request.form.get("retour"), url_for("main.analyses")))


def delete_analysis_files(analysis: Analysis) -> None:
    import shutil
    out = Path(analysis.out_dir or "")
    results_root = Path(current_app.config["RESULTS_DIR"]).resolve()
    if out.exists() and results_root in out.resolve().parents:      # ne supprime que dans instance/resultats
        shutil.rmtree(out, ignore_errors=True)


@bp.route("/analyses/<int:analysis_id>/fichier/<kind>")
@login_required
def download_file(analysis_id: int, kind: str):
    analysis = get_analysis_or_403(analysis_id)
    if kind not in RESULT_FILES or not analysis.out_dir:
        abort(404)
    path = Path(analysis.out_dir) / RESULT_FILES[kind]
    if not path.exists():
        abort(404)
    stem = Path(analysis.video.original_name).stem
    return send_file(path, as_attachment=True, download_name=f"analyse{analysis.id}_{stem}_{path.name}")


@bp.route("/analyses/<int:analysis_id>/video")
@login_required
def annotated_video(analysis_id: int):
    analysis = get_analysis_or_403(analysis_id)
    path = browser_version(Path(analysis.out_dir or "") / "annotated.mp4") or abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True)


# ----------------------------------------------------------------------------- alertes
@bp.route("/alertes")
@login_required
def alerts():
    status = request.args.get("statut", AlertStatus.PENDING)
    q = Alert.query.join(Analysis).filter(Analysis.user_id == current_user.id)
    if status in AlertStatus.LABELS:
        q = q.filter(Alert.status == status)
    return render_template("main/alerts.html", alerts=q.order_by(Alert.id.desc()).all(), status=status,
                           scope="mine")


@bp.route("/alertes/<int:alert_id>/clip")
@login_required
def alert_clip(alert_id: int):
    alert = db.session.get(Alert, alert_id) or abort(404)
    if not alert.analysis.can_be_viewed_by(current_user):
        abort(403)
    path = browser_version(alert.clip_path) or abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True)


@bp.route("/alertes/<int:alert_id>/decision", methods=["POST"])
@login_required
def alert_decision(alert_id: int):
    alert = db.session.get(Alert, alert_id) or abort(404)
    if not alert.analysis.can_be_viewed_by(current_user):
        abort(403)
    decision = request.form.get("decision")
    if decision not in (AlertStatus.CONFIRMED, AlertStatus.REJECTED, AlertStatus.PENDING):
        abort(400)
    alert.status = decision
    alert.review_comment = request.form.get("commentaire", "").strip()[:500]
    alert.reviewed_by_id = None if decision == AlertStatus.PENDING else current_user.id
    alert.reviewed_at = None if decision == AlertStatus.PENDING else now()
    log_activity(current_user, "alerte_" + decision,
                 f"Alerte #{alert.id} ({alert.type_label}, analyse #{alert.analysis_id})", client_ip())
    db.session.commit()
    flash(f"Alerte #{alert.id} : {alert.status_label.lower()}.", "success")
    return redirect(safe_back(request.form.get("retour"),
                                  url_for("main.analysis_detail", analysis_id=alert.analysis_id)))


# ----------------------------------------------------------------------------- API JSON
@bp.route("/api/analyses/<int:analysis_id>/etat")
@login_required
def api_status(analysis_id: int):
    a = get_analysis_or_403(analysis_id)
    return jsonify(status=a.status, label=a.status_label, progress=a.progress, finished=a.is_finished,
                   error=a.error_message)


@bp.route("/api/analyses/<int:analysis_id>/graphiques")
@login_required
def api_charts(analysis_id: int):
    a = get_analysis_or_403(analysis_id)
    return jsonify(stats.analysis_charts(a) if a.status == AnalysisStatus.DONE else {})


@bp.route("/api/tableau-de-bord")
@login_required
def api_dashboard():
    return jsonify(stats.user_overview(current_user))

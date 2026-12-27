"""Espace administrateur : statistiques, utilisateurs, analyses, alertes, scènes, journal."""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user
from sqlalchemy import or_

from ..extensions import db
from ..models import (ActivityLog, Alert, AlertStatus, Analysis, AnalysisStatus, Role, Scene, User,
                      log_activity)
from ..security import admin_required, client_ip, password_problem, safe_back
from ..services import stats
from ..services.scenes import scene_summary, sync_scenes, validate_scene_json

bp = Blueprint("admin", __name__)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


@bp.route("/")
@admin_required
def dashboard():
    recent_logs = ActivityLog.query.order_by(ActivityLog.created_at.desc()).limit(8).all()
    pending_users = User.query.filter_by(is_active_account=False).order_by(User.created_at.desc()).all()
    running = (Analysis.query.filter(Analysis.status.in_([AnalysisStatus.PENDING, AnalysisStatus.RUNNING]))
               .order_by(Analysis.created_at).all())
    return render_template("admin/dashboard.html", overview=stats.admin_overview(), recent_logs=recent_logs,
                           pending_users=pending_users, running=running)


# ----------------------------------------------------------------------------- utilisateurs
@bp.route("/utilisateurs")
@admin_required
def users():
    q = User.query
    search = request.args.get("q", "").strip()
    role = request.args.get("role", "")
    state = request.args.get("etat", "")
    if search:
        like = f"%{search}%"
        q = q.filter(or_(User.username.ilike(like), User.email.ilike(like), User.full_name.ilike(like)))
    if role in Role.LABELS:
        q = q.filter_by(role=role)
    if state == "actif":
        q = q.filter_by(is_active_account=True)
    elif state == "inactif":
        q = q.filter_by(is_active_account=False)
    return render_template("admin/users.html", users=q.order_by(User.created_at.desc()).all(),
                           search=search, role=role, state=state)


def _user_form_errors(form: dict, user: User | None = None, password: str | None = None) -> list[str]:
    errors = []
    if not USERNAME_RE.match(form["username"]):
        errors.append("Identifiant invalide (3 à 32 caractères : lettres, chiffres, . _ -).")
    if not EMAIL_RE.match(form["email"]):
        errors.append("Adresse e-mail invalide.")
    if not form["full_name"]:
        errors.append("Le nom complet est obligatoire.")
    if form["role"] not in Role.LABELS:
        errors.append("Rôle invalide.")
    other = User.query.filter(or_(User.username == form["username"], User.email == form["email"]))
    if user is not None:
        other = other.filter(User.id != user.id)
    if other.first():
        errors.append("Cet identifiant ou cet e-mail est déjà utilisé.")
    if password is not None and (problem := password_problem(password)):
        errors.append(problem)
    return errors


@bp.route("/utilisateurs/nouveau", methods=["GET", "POST"])
@admin_required
def user_create():
    form = {"username": "", "email": "", "full_name": "", "role": Role.USER}
    if request.method == "POST":
        form = {k: request.form.get(k, "").strip() for k in form}
        form["email"] = form["email"].lower()
        password = request.form.get("mot_de_passe", "")
        errors = _user_form_errors(form, password=password)
        if errors:
            for e in errors:
                flash(e, "danger")
        else:
            u = User(**form, is_active_account=True, must_change_password=bool(request.form.get("changer_mdp")))
            u.set_password(password)
            db.session.add(u)
            log_activity(current_user, "utilisateur_cree", f"{u.username} ({u.role_label})", client_ip())
            db.session.commit()
            flash(f"Compte « {u.username} » créé.", "success")
            return redirect(url_for("admin.users"))
    return render_template("admin/user_form.html", form=form, user=None)


@bp.route("/utilisateurs/<int:user_id>/modifier", methods=["GET", "POST"])
@admin_required
def user_edit(user_id: int):
    user = db.session.get(User, user_id) or abort(404)
    form = {"username": user.username, "email": user.email, "full_name": user.full_name, "role": user.role}
    if request.method == "POST":
        form = {k: request.form.get(k, "").strip() for k in form}
        form["email"] = form["email"].lower()
        errors = _user_form_errors(form, user=user)
        if user.id == current_user.id and form["role"] != Role.ADMIN:
            errors.append("Vous ne pouvez pas retirer votre propre rôle d'administrateur.")
        if user.is_admin and form["role"] != Role.ADMIN and _admin_count() <= 1:
            errors.append("Il doit rester au moins un administrateur.")
        if errors:
            for e in errors:
                flash(e, "danger")
        else:
            for k, v in form.items():
                setattr(user, k, v)
            log_activity(current_user, "utilisateur_modifie", f"{user.username} ({user.role_label})", client_ip())
            db.session.commit()
            flash("Compte mis à jour.", "success")
            return redirect(url_for("admin.users"))
    n_analyses = Analysis.query.filter_by(user_id=user.id).count()
    return render_template("admin/user_form.html", form=form, user=user, n_analyses=n_analyses)


def _admin_count() -> int:
    return User.query.filter_by(role=Role.ADMIN, is_active_account=True).count()


@bp.route("/utilisateurs/<int:user_id>/etat", methods=["POST"])
@admin_required
def user_toggle(user_id: int):
    user = db.session.get(User, user_id) or abort(404)
    if user.id == current_user.id:
        flash("Vous ne pouvez pas désactiver votre propre compte.", "warning")
    elif user.is_admin and user.is_active_account and _admin_count() <= 1:
        flash("Il doit rester au moins un administrateur actif.", "warning")
    else:
        user.is_active_account = not user.is_active_account
        log_activity(current_user, "utilisateur_active" if user.is_active_account else "utilisateur_desactive",
                     user.username, client_ip())
        db.session.commit()
        flash(f"Compte « {user.username} » {'activé' if user.is_active_account else 'désactivé'}.", "success")
    return redirect(safe_back(request.form.get("retour"), url_for("admin.users")))


@bp.route("/utilisateurs/<int:user_id>/reinitialiser", methods=["POST"])
@admin_required
def user_reset_password(user_id: int):
    user = db.session.get(User, user_id) or abort(404)
    temp = "Tv-" + secrets.token_urlsafe(6) + "9"
    user.set_password(temp)
    user.must_change_password = True
    log_activity(current_user, "mot_de_passe_reinitialise", user.username, client_ip())
    db.session.commit()
    flash(f"Mot de passe provisoire de « {user.username} » : {temp} — communiquez-le-lui ; "
          "il devra le changer à sa prochaine connexion.", "info")
    return redirect(url_for("admin.user_edit", user_id=user.id))


@bp.route("/utilisateurs/<int:user_id>/supprimer", methods=["POST"])
@admin_required
def user_delete(user_id: int):
    from ..main.routes import delete_analysis_files

    user = db.session.get(User, user_id) or abort(404)
    if user.id == current_user.id:
        flash("Vous ne pouvez pas supprimer votre propre compte.", "warning")
        return redirect(url_for("admin.users"))
    if user.is_admin and _admin_count() <= 1:
        flash("Il doit rester au moins un administrateur.", "warning")
        return redirect(url_for("admin.users"))
    if any(a.status == AnalysisStatus.RUNNING for a in user.analyses):
        flash("Ce compte a une analyse en cours : attendez la fin avant de le supprimer.", "warning")
        return redirect(url_for("admin.users"))
    for a in user.analyses:
        delete_analysis_files(a)
    for v in user.videos:
        if not v.is_demo:
            Path(v.stored_path).unlink(missing_ok=True)
    Alert.query.filter_by(reviewed_by_id=user.id).update({"reviewed_by_id": None})
    ActivityLog.query.filter_by(user_id=user.id).update({"user_id": None})
    name = user.username
    db.session.delete(user)
    log_activity(current_user, "utilisateur_supprime", name, client_ip())
    db.session.commit()
    flash(f"Compte « {name} » et ses analyses supprimés.", "success")
    return redirect(url_for("admin.users"))


# ----------------------------------------------------------------------------- analyses et alertes
@bp.route("/analyses")
@admin_required
def analyses():
    q = Analysis.query.join(User, Analysis.user_id == User.id)
    status = request.args.get("statut", "")
    owner = request.args.get("utilisateur", type=int)
    if status in AnalysisStatus.LABELS:
        q = q.filter(Analysis.status == status)
    if owner:
        q = q.filter(Analysis.user_id == owner)
    page = request.args.get("page", 1, type=int)
    pagination = q.order_by(Analysis.created_at.desc()).paginate(page=page, per_page=15, error_out=False)
    return render_template("admin/analyses.html", pagination=pagination, status=status, owner=owner,
                           users=User.query.order_by(User.username).all())


@bp.route("/alertes")
@admin_required
def alerts():
    status = request.args.get("statut", AlertStatus.PENDING)
    q = Alert.query
    if status in AlertStatus.LABELS:
        q = q.filter(Alert.status == status)
    return render_template("main/alerts.html", alerts=q.order_by(Alert.id.desc()).all(), status=status,
                           scope="all")


# ----------------------------------------------------------------------------- scènes
@bp.route("/scenes", methods=["GET", "POST"])
@admin_required
def scenes():
    if request.method == "POST":
        file = request.files.get("scene")
        if file is None or not file.filename.lower().endswith(".json"):
            flash("Sélectionnez un fichier de scène .json.", "danger")
            return redirect(url_for("admin.scenes"))
        try:
            data = validate_scene_json(file.read())
        except ValueError as e:
            flash(f"Scène refusée : {e}", "danger")
            return redirect(url_for("admin.scenes"))
        key = re.sub(r"[^a-z0-9_]+", "_", (data.get("name") or Path(file.filename).stem).lower()).strip("_")
        if not key:
            flash("Nom de scène invalide.", "danger")
            return redirect(url_for("admin.scenes"))
        path = Path(current_app.config["SCENES_DIR"]) / f"{key}.json"
        if path.exists() and not request.form.get("remplacer"):
            flash(f"La scène « {key} » existe déjà. Cochez « Remplacer » pour la mettre à jour.", "warning")
            return redirect(url_for("admin.scenes"))
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        sync_scenes()
        scene = Scene.query.filter_by(key=key).first()
        if scene and scene.added_by_id is None:
            scene.added_by_id = current_user.id
        log_activity(current_user, "scene_importee", key, client_ip())
        db.session.commit()
        flash(f"Scène « {key} » enregistrée ({scene_summary(data)['n_lines']} ligne(s) de comptage).", "success")
        return redirect(url_for("admin.scenes"))
    usage = dict(db.session.query(Analysis.scene_id, db.func.count(Analysis.id)).group_by(Analysis.scene_id).all())
    return render_template("admin/scenes.html", scenes=Scene.query.order_by(Scene.name).all(), usage=usage)


@bp.route("/scenes/<int:scene_id>/etat", methods=["POST"])
@admin_required
def scene_toggle(scene_id: int):
    scene = db.session.get(Scene, scene_id) or abort(404)
    scene.is_enabled = not scene.is_enabled
    log_activity(current_user, "scene_activee" if scene.is_enabled else "scene_desactivee", scene.key, client_ip())
    db.session.commit()
    flash(f"Scène « {scene.name} » {'activée' if scene.is_enabled else 'désactivée'}.", "success")
    return redirect(url_for("admin.scenes"))


@bp.route("/scenes/synchroniser", methods=["POST"])
@admin_required
def scenes_sync():
    n = sync_scenes()
    flash(f"{n} scènes rechargées depuis config/scenes.", "success")
    return redirect(url_for("admin.scenes"))


# ----------------------------------------------------------------------------- journal
@bp.route("/journal")
@admin_required
def logs():
    page = request.args.get("page", 1, type=int)
    action = request.args.get("action", "")
    q = ActivityLog.query
    if action:
        q = q.filter(ActivityLog.action.like(f"{action}%"))
    pagination = q.order_by(ActivityLog.created_at.desc(), ActivityLog.id.desc()).paginate(
        page=page, per_page=25, error_out=False)
    actions = [a for (a,) in db.session.query(ActivityLog.action).distinct().order_by(ActivityLog.action)]
    return render_template("admin/logs.html", pagination=pagination, action=action, actions=actions)

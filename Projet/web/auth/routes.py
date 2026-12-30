"""Connexion, inscription, déconnexion et profil."""
from __future__ import annotations

import re
from datetime import timedelta
from urllib.parse import urlparse

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from ..extensions import db
from ..models import ActivityLog, Role, User, log_activity, now
from ..security import client_ip, password_problem

MAX_FAILED_LOGINS = 5

bp = Blueprint("auth", __name__)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def _safe_next(target: str | None) -> str | None:
    if target and not urlparse(target).netloc and target.startswith("/"):
        return target
    return None


@bp.before_app_request
def force_password_change():
    """Un compte créé avec un mot de passe provisoire doit le changer avant tout le reste."""
    if (current_user.is_authenticated and current_user.must_change_password
            and request.endpoint not in ("auth.change_password", "auth.logout", "static")):
        return redirect(url_for("auth.change_password"))


@bp.route("/connexion", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        # limite les essais de mot de passe : 5 échecs en 10 minutes depuis la même adresse -> 429
        recent = ActivityLog.query.filter(ActivityLog.action == "connexion_echouee",
                                          ActivityLog.ip_address == client_ip(),
                                          ActivityLog.created_at >= now() - timedelta(minutes=10)).count()
        if recent >= MAX_FAILED_LOGINS:
            flash("Trop d'essais de connexion depuis cette adresse : réessayez dans 10 minutes.", "danger")
            return render_template("auth/login.html"), 429
        ident = request.form.get("identifiant", "").strip()
        password = request.form.get("mot_de_passe", "")
        user = User.query.filter((User.username == ident) | (User.email == ident.lower())).first()
        if user is None or not user.check_password(password):
            log_activity(user, "connexion_echouee", f"Identifiant : {ident[:64]}", client_ip())
            db.session.commit()
            flash("Identifiant ou mot de passe incorrect.", "danger")
        elif not user.is_active_account:
            flash("Votre compte n'est pas encore activé par un administrateur.", "warning")
        else:
            login_user(user, remember=bool(request.form.get("se_souvenir")))
            user.last_login = now()
            log_activity(user, "connexion", "", client_ip())
            db.session.commit()
            return redirect(_safe_next(request.args.get("next")) or
                            url_for("admin.dashboard" if user.is_admin else "main.dashboard"))
    return render_template("auth/login.html")


@bp.route("/inscription", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    form = {"username": "", "email": "", "full_name": ""}
    if request.method == "POST":
        form = {k: request.form.get(k, "").strip() for k in form}
        form["email"] = form["email"].lower()
        password = request.form.get("mot_de_passe", "")
        errors = []
        if not USERNAME_RE.match(form["username"]):
            errors.append("L'identifiant doit faire 3 à 32 caractères (lettres, chiffres, . _ -).")
        if not EMAIL_RE.match(form["email"]):
            errors.append("Adresse e-mail invalide.")
        if not form["full_name"]:
            errors.append("Indiquez votre nom complet.")
        if problem := password_problem(password):
            errors.append(problem)
        if password != request.form.get("confirmation", ""):
            errors.append("Les deux mots de passe ne correspondent pas.")
        if User.query.filter_by(username=form["username"]).first():
            errors.append("Cet identifiant est déjà utilisé.")
        if User.query.filter_by(email=form["email"]).first():
            errors.append("Cette adresse e-mail est déjà utilisée.")
        if errors:
            for e in errors:
                flash(e, "danger")
        else:
            approval = current_app.config.get("REGISTRATION_REQUIRES_APPROVAL", True)
            user = User(username=form["username"], email=form["email"], full_name=form["full_name"],
                        role=Role.USER, is_active_account=not approval)
            user.set_password(password)
            db.session.add(user)
            db.session.flush()
            log_activity(user, "inscription", "En attente de validation" if approval else "", client_ip())
            db.session.commit()
            if approval:
                flash("Compte créé. Un administrateur doit l'activer avant votre première connexion.", "info")
            else:
                flash("Compte créé. Vous pouvez vous connecter.", "success")
            return redirect(url_for("auth.login"))
    return render_template("auth/register.html", form=form)


@bp.route("/deconnexion", methods=["POST"])
@login_required
def logout():
    log_activity(current_user, "deconnexion", "", client_ip())
    db.session.commit()
    logout_user()
    flash("Vous êtes déconnecté.", "info")
    return redirect(url_for("auth.login"))


@bp.route("/profil", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        if not full_name or not EMAIL_RE.match(email):
            flash("Nom ou adresse e-mail invalide.", "danger")
        elif User.query.filter(User.email == email, User.id != current_user.id).first():
            flash("Cette adresse e-mail est déjà utilisée.", "danger")
        else:
            current_user.full_name, current_user.email = full_name, email
            log_activity(current_user, "profil_modifie", "", client_ip())
            db.session.commit()
            flash("Profil mis à jour.", "success")
        return redirect(url_for("auth.profile"))
    return render_template("auth/profile.html")


@bp.route("/profil/mot-de-passe", methods=["GET", "POST"])
@login_required
def change_password():
    if request.method == "POST":
        current = request.form.get("actuel", "")
        new = request.form.get("nouveau", "")
        if not current_user.check_password(current):
            flash("Le mot de passe actuel est incorrect.", "danger")
        elif problem := password_problem(new):
            flash(problem, "danger")
        elif new != request.form.get("confirmation", ""):
            flash("Les deux nouveaux mots de passe ne correspondent pas.", "danger")
        elif current_user.check_password(new):
            flash("Choisissez un mot de passe différent de l'actuel.", "danger")
        else:
            current_user.set_password(new)
            current_user.must_change_password = False
            log_activity(current_user, "mot_de_passe_modifie", "", client_ip())
            db.session.commit()
            flash("Mot de passe modifié.", "success")
            return redirect(url_for("admin.dashboard" if current_user.is_admin else "main.dashboard"))
    return render_template("auth/change_password.html")

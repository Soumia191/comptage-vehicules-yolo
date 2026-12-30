"""Application web TrafficVision AI (Flask + SQLite) : utilisateurs, administrateurs, analyses vidéo.

Lancement :  python run_web.py      (http://127.0.0.1:5000)
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
from flask import Flask, render_template

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:            # paquet vehicle_counter (pipeline de comptage)
    sys.path.insert(0, str(ROOT / "src"))

from .config import Config, _secret_key  # noqa: E402
from .extensions import db, login_manager  # noqa: E402
from .models import Role, User, action_label, log_activity  # noqa: E402
from .security import check_csrf, csrf_token  # noqa: E402


def create_web_app() -> Flask:
    """Application servie aux navigateurs : avec la file d'analyses (run_web.py, waitress, gunicorn)."""
    return create_app(START_WORKER=True)


def create_app(config_object: type[Config] = Config, **overrides) -> Flask:
    app = Flask(__name__, instance_path=str(ROOT / "instance"), instance_relative_config=False)
    app.config.from_object(config_object)
    app.config.update(overrides)
    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = _secret_key()
    for key in ("UPLOAD_DIR", "RESULTS_DIR"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")

    db.init_app(app)
    login_manager.init_app(app)

    from .admin.routes import bp as admin_bp
    from .assistant.routes import bp as assistant_bp
    from .auth.routes import bp as auth_bp
    from .camera.routes import bp as camera_bp
    from .main.routes import bp as main_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(admin_bp, url_prefix="/admin")
    app.register_blueprint(camera_bp)
    app.register_blueprint(assistant_bp)

    app.before_request(check_csrf)
    _register_template_helpers(app)
    _register_error_pages(app)
    _register_cli(app)

    with app.app_context():
        _enable_sqlite_wal()
        db.create_all()
        _ensure_admin(app)
        from .services.scenes import sync_scenes
        sync_scenes()

    from .services.analysis_runner import runner
    runner.init_app(app)
    from .services.live import engine as live_engine
    live_engine.init_app(app)
    if app.config.get("START_WORKER"):
        with app.app_context():
            from .models import LiveSession
            for s in LiveSession.query.filter_by(status="en_cours").all():
                s.status, s.error_message = "erreur", "Session interrompue par l'arrêt du serveur."
            db.session.commit()
    return app


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))


def _enable_sqlite_wal() -> None:
    if db.engine.url.get_backend_name() == "sqlite" and db.engine.url.database not in (None, "", ":memory:"):
        with db.engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA journal_mode=WAL")


def _ensure_admin(app: Flask) -> None:
    """Premier démarrage : crée un administrateur, qui devra changer son mot de passe."""
    if User.query.count():
        return
    import secrets

    from_env = bool(app.config.get("DEFAULT_ADMIN_PASSWORD"))
    password = app.config.get("DEFAULT_ADMIN_PASSWORD") or secrets.token_urlsafe(9)
    admin = User(username=app.config["DEFAULT_ADMIN_USERNAME"], email="admin@trafficvision.local",
                 full_name="Administrateur", role=Role.ADMIN, must_change_password=True)
    admin.set_password(password)
    db.session.add(admin)
    log_activity(None, "initialisation", "Création du compte administrateur par défaut")
    db.session.commit()
    if app.testing:
        return
    if from_env:
        app.logger.warning("Compte administrateur créé : %s, mot de passe de TRAFFICVISION_ADMIN_PASSWORD "
                           "(à changer à la première connexion)", admin.username)
    else:
        # tiré au hasard : affiché une seule fois, il doit être changé à la première connexion
        app.logger.warning("Compte administrateur créé : %s / %s (à changer à la première connexion)",
                           admin.username, password)


def _register_template_helpers(app: Flask) -> None:
    from .models import AlertStatus, AnalysisStatus

    # globals : visibles aussi dans les macros importées (imports Jinja sans contexte)
    app.jinja_env.globals.update(csrf_token=csrf_token, AnalysisStatus=AnalysisStatus, AlertStatus=AlertStatus,
                                 Role=Role)

    @app.context_processor
    def inject():
        from .services.live import engine as live_engine
        return {"live_running": live_engine.running, "csrf_token": csrf_token, "AnalysisStatus": AnalysisStatus, "AlertStatus": AlertStatus,
                "Role": Role, "app_name": "TrafficVision AI"}

    app.add_template_filter(action_label, "action")

    @app.template_filter("dt")
    def fmt_dt(value, fmt="%d/%m/%Y %H:%M"):
        return value.strftime(fmt) if value else "—"

    @app.template_filter("duree")
    def fmt_duration(seconds):
        if seconds is None:
            return "—"
        seconds = int(round(seconds))
        m, s = divmod(seconds, 60)
        return f"{m} min {s:02d} s" if m else f"{s} s"

    @app.template_filter("taille")
    def fmt_size(n):
        n = float(n or 0)
        for unit in ("o", "Ko", "Mo", "Go"):
            if n < 1024 or unit == "Go":
                return f"{n:.0f} {unit}" if unit == "o" else f"{n:.1f} {unit}".replace(".", ",")
            n /= 1024

    @app.template_filter("nombre")
    def fmt_number(n):
        return f"{int(n or 0):,}".replace(",", "\u202f")


def _register_error_pages(app: Flask) -> None:
    for code, title, text in (
        (400, "Requête invalide", "La requête n'a pas pu être traitée."),
        (403, "Accès refusé", "Cette page est réservée aux administrateurs ou au propriétaire de l'analyse."),
        (404, "Page introuvable", "La page ou la ressource demandée n'existe pas."),
        (413, "Fichier trop volumineux", "La vidéo dépasse la taille maximale autorisée (600 Mo)."),
    ):
        def handler(e, code=code, title=title, text=text):
            desc = getattr(e, "description", None)
            if code == 400 and desc:
                text = desc
            return render_template("errors/error.html", code=code, title=title, text=text), code
        app.register_error_handler(code, handler)


def _register_cli(app: Flask) -> None:
    @app.cli.command("create-admin")
    @click.option("--username", prompt="Identifiant")
    @click.option("--email", prompt="Adresse e-mail")
    @click.option("--password", prompt="Mot de passe", hide_input=True, confirmation_prompt=True)
    def create_admin(username, email, password):
        """Crée un compte administrateur."""
        from .security import password_problem
        if problem := password_problem(password):
            raise click.ClickException(problem)
        if User.query.filter((User.username == username) | (User.email == email)).first():
            raise click.ClickException("Cet identifiant ou cet e-mail existe déjà.")
        u = User(username=username, email=email, full_name=username, role=Role.ADMIN)
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        click.echo(f"Administrateur « {username} » créé.")

    @app.cli.command("sync-scenes")
    def sync_scenes_cmd():
        """Recharge les scènes de config/scenes dans la base."""
        from .services.scenes import sync_scenes
        click.echo(f"{sync_scenes()} scènes synchronisées.")

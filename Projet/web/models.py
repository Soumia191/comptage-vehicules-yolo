"""Modèle de données (SQLite) : utilisateurs, scènes, vidéos, analyses, comptages, alertes, journal."""
from __future__ import annotations

from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db


def now() -> datetime:
    return datetime.now().replace(microsecond=0)


class Role:
    ADMIN = "admin"
    USER = "utilisateur"
    LABELS = {ADMIN: "Administrateur", USER: "Utilisateur"}


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(120), nullable=False, default="")
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default=Role.USER)
    is_active_account = db.Column(db.Boolean, nullable=False, default=True)
    must_change_password = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime, nullable=False, default=now)
    last_login = db.Column(db.DateTime)

    videos = db.relationship("Video", back_populates="owner", cascade="all, delete-orphan")
    analyses = db.relationship("Analysis", back_populates="owner", cascade="all, delete-orphan",
                               foreign_keys="Analysis.user_id")

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    @property
    def is_admin(self) -> bool:
        return self.role == Role.ADMIN

    @property
    def is_active(self) -> bool:                       # utilisé par Flask-Login
        return bool(self.is_active_account)

    @property
    def role_label(self) -> str:
        return Role.LABELS.get(self.role, self.role)

    @property
    def initials(self) -> str:
        parts = (self.full_name or self.username).split()
        return "".join(p[0] for p in parts[:2]).upper() or "?"


class Scene(db.Model):
    """Description d'une caméra (fichier JSON de config/scenes) : lignes, feu, homographie."""
    __tablename__ = "scenes"
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(80), unique=True, nullable=False)      # nom du fichier sans .json
    name = db.Column(db.String(120), nullable=False)
    description = db.Column(db.Text, default="")
    json_path = db.Column(db.String(400), nullable=False)
    n_lines = db.Column(db.Integer, default=0)
    has_stop_line = db.Column(db.Boolean, default=False)
    has_homography = db.Column(db.Boolean, default=False)
    recommended_weights = db.Column(db.String(80))
    is_enabled = db.Column(db.Boolean, nullable=False, default=True)
    added_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, nullable=False, default=now)

    analyses = db.relationship("Analysis", back_populates="scene")

    @property
    def is_generic(self) -> bool:
        """Scène sans ligne (image_entiere) : chaque véhicule en mouvement est compté, pour toute vidéo."""
        return not self.n_lines

    @property
    def label(self) -> str:
        return "Sans ligne : toute l'image (n'importe quelle vidéo)" if self.is_generic else self.name


class Video(db.Model):
    __tablename__ = "videos"
    id = db.Column(db.Integer, primary_key=True)
    owner_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    original_name = db.Column(db.String(255), nullable=False)
    stored_path = db.Column(db.String(500), nullable=False)
    is_demo = db.Column(db.Boolean, default=False)
    size_bytes = db.Column(db.Integer, default=0)
    duration_s = db.Column(db.Float)
    fps = db.Column(db.Float)
    width = db.Column(db.Integer)
    height = db.Column(db.Integer)
    uploaded_at = db.Column(db.DateTime, nullable=False, default=now)

    owner = db.relationship("User", back_populates="videos")
    analyses = db.relationship("Analysis", back_populates="video", cascade="all, delete-orphan")


class AnalysisStatus:
    PENDING = "en_attente"
    RUNNING = "en_cours"
    DONE = "terminee"
    FAILED = "erreur"
    LABELS = {PENDING: "En attente", RUNNING: "En cours", DONE: "Terminée", FAILED: "Erreur"}


class Analysis(db.Model):
    __tablename__ = "analyses"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    video_id = db.Column(db.Integer, db.ForeignKey("videos.id"), nullable=False)
    scene_id = db.Column(db.Integer, db.ForeignKey("scenes.id"), nullable=False)
    method = db.Column(db.String(20), nullable=False, default="yolo")       # yolo | baseline
    weights = db.Column(db.String(80))
    stride = db.Column(db.Integer, nullable=False, default=1)
    save_video = db.Column(db.Boolean, nullable=False, default=True)
    status = db.Column(db.String(20), nullable=False, default=AnalysisStatus.PENDING, index=True)
    progress = db.Column(db.Integer, nullable=False, default=0)
    out_dir = db.Column(db.String(500))
    n_events = db.Column(db.Integer, default=0)
    n_violations = db.Column(db.Integer, default=0)
    processing_fps = db.Column(db.Float)
    error_message = db.Column(db.Text)
    created_at = db.Column(db.DateTime, nullable=False, default=now)
    started_at = db.Column(db.DateTime)
    finished_at = db.Column(db.DateTime)

    owner = db.relationship("User", back_populates="analyses", foreign_keys=[user_id])
    video = db.relationship("Video", back_populates="analyses")
    scene = db.relationship("Scene", back_populates="analyses")
    counts = db.relationship("VehicleCount", back_populates="analysis", cascade="all, delete-orphan")
    alerts = db.relationship("Alert", back_populates="analysis", cascade="all, delete-orphan",
                             order_by="Alert.timestamp_s")

    @property
    def status_label(self) -> str:
        return AnalysisStatus.LABELS.get(self.status, self.status)

    @property
    def is_finished(self) -> bool:
        return self.status in (AnalysisStatus.DONE, AnalysisStatus.FAILED)

    @property
    def duration_s(self) -> float | None:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None

    def can_be_viewed_by(self, user) -> bool:
        return user.is_authenticated and (user.is_admin or user.id == self.user_id)


class VehicleCount(db.Model):
    """Nombre de véhicules par ligne, sens et classe pour une analyse."""
    __tablename__ = "vehicle_counts"
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analyses.id"), nullable=False, index=True)
    line_id = db.Column(db.String(60), nullable=False)
    direction = db.Column(db.String(60), nullable=False)
    class_name = db.Column(db.String(40), nullable=False)
    count = db.Column(db.Integer, nullable=False, default=0)

    analysis = db.relationship("Analysis", back_populates="counts")


class AlertStatus:
    PENDING = "a_verifier"
    CONFIRMED = "confirmee"
    REJECTED = "rejetee"
    LABELS = {PENDING: "À vérifier", CONFIRMED: "Confirmée", REJECTED: "Rejetée"}


class Alert(db.Model):
    """Alerte produite par le système (feu rouge, vitesse), validée ou rejetée par un humain."""
    __tablename__ = "alerts"
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analyses.id"), nullable=False, index=True)
    type = db.Column(db.String(30), nullable=False)              # feu_rouge | exces_vitesse
    timestamp_s = db.Column(db.Float, nullable=False)
    track_id = db.Column(db.Integer)
    class_name = db.Column(db.String(40))
    speed_kmh = db.Column(db.Float)
    clip_path = db.Column(db.String(500))
    note = db.Column(db.Text, default="")
    status = db.Column(db.String(20), nullable=False, default=AlertStatus.PENDING, index=True)
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    reviewed_at = db.Column(db.DateTime)
    review_comment = db.Column(db.Text, default="")

    analysis = db.relationship("Analysis", back_populates="alerts")
    reviewed_by = db.relationship("User", foreign_keys=[reviewed_by_id])

    @property
    def status_label(self) -> str:
        return AlertStatus.LABELS.get(self.status, self.status)

    @property
    def type_label(self) -> str:
        return {"feu_rouge": "Feu rouge", "exces_vitesse": "Excès de vitesse"}.get(self.type, self.type)


class LiveSession(db.Model):
    """Une session de comptage en direct (webcam, caméra IP ou vidéo rejouée comme une caméra)."""
    __tablename__ = "live_sessions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    source_kind = db.Column(db.String(20), nullable=False)          # webcam | demo | url
    source_label = db.Column(db.String(255), nullable=False)
    scene_name = db.Column(db.String(120), nullable=False)
    weights = db.Column(db.String(80))
    status = db.Column(db.String(20), nullable=False, default="en_cours")   # en_cours | terminee | erreur
    started_at = db.Column(db.DateTime, nullable=False, default=now)
    ended_at = db.Column(db.DateTime)
    frames = db.Column(db.Integer, default=0)
    avg_fps = db.Column(db.Float)
    n_events = db.Column(db.Integer, default=0)
    counts_json = db.Column(db.Text, default="{}")    # {"par_sens": {...}, "par_classe": {...}}
    out_dir = db.Column(db.String(500))
    error_message = db.Column(db.Text)

    owner = db.relationship("User")

    @property
    def counts(self) -> dict:
        import json
        try:
            return json.loads(self.counts_json or "{}")
        except ValueError:
            return {}

    @property
    def duration_s(self) -> float | None:
        if self.started_at and self.ended_at:
            return (self.ended_at - self.started_at).total_seconds()
        return None

    @property
    def source_icon(self) -> str:
        return {"webcam": "webcam", "demo": "film", "url": "broadcast"}.get(self.source_kind, "camera-video")


class ActivityLog(db.Model):
    """Journal des actions (connexions, analyses, décisions, administration)."""
    __tablename__ = "activity_logs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    action = db.Column(db.String(60), nullable=False)
    details = db.Column(db.Text, default="")
    ip_address = db.Column(db.String(64))
    created_at = db.Column(db.DateTime, nullable=False, default=now, index=True)

    user = db.relationship("User")


ACTION_LABELS = {
    "initialisation": "Initialisation", "inscription": "Inscription", "connexion": "Connexion",
    "connexion_echouee": "Connexion échouée", "deconnexion": "Déconnexion", "profil_modifie": "Profil modifié",
    "mot_de_passe_modifie": "Mot de passe modifié", "mot_de_passe_reinitialise": "Mot de passe réinitialisé",
    "utilisateur_cree": "Compte créé", "utilisateur_modifie": "Compte modifié", "utilisateur_active": "Compte activé",
    "utilisateur_desactive": "Compte désactivé", "utilisateur_supprime": "Compte supprimé",
    "analyse_lancee": "Analyse lancée", "analyse_relancee": "Analyse relancée", "analyse_terminee": "Analyse terminée",
    "analyse_erreur": "Analyse en erreur", "analyse_supprimee": "Analyse supprimée",
    "alerte_confirmee": "Alerte confirmée", "alerte_rejetee": "Alerte rejetée", "alerte_a_verifier": "Alerte rouverte",
    "camera_demarree": "Caméra démarrée", "camera_arretee": "Caméra arrêtée",
    "scene_importee": "Scène importée", "scene_activee": "Scène activée", "scene_desactivee": "Scène désactivée",
    "calibration_enregistree": "Calibration enregistrée", "calibration_supprimee": "Calibration supprimée",
}


def action_label(action: str) -> str:
    return ACTION_LABELS.get(action, action.replace("_", " ").capitalize())


def log_activity(user, action: str, details: str = "", ip: str | None = None) -> None:
    db.session.add(ActivityLog(user_id=getattr(user, "id", None), action=action, details=details,
                               ip_address=ip))

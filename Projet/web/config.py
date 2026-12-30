"""Configuration de l'application web TrafficVision AI."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from vehicle_counter.api.settings import secret_or_none

ROOT = Path(__file__).resolve().parents[1]          # racine du projet comptage-vehicules-yolo
INSTANCE_DIR = ROOT / "instance"                      # base SQLite, vidéos importées, résultats web


def _secret_key() -> str:
    """Clé de session : variable d'environnement, sinon fichier local généré une fois (jamais versionné)."""
    env = secret_or_none(os.environ.get("TRAFFICVISION_SECRET_KEY"))
    if env:
        return env
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    key_file = INSTANCE_DIR / "secret_key.txt"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32), encoding="utf-8")
    return key_file.read_text(encoding="utf-8").strip()


class Config:
    SECRET_KEY = None                                 # rempli par create_app (fichier local)
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "TRAFFICVISION_DATABASE_URL", f"sqlite:///{(INSTANCE_DIR / 'trafficvision.db').as_posix()}")
    SQLALCHEMY_ENGINE_OPTIONS = {"connect_args": {"timeout": 30}}
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_DIR = INSTANCE_DIR / "uploads"             # vidéos importées par les utilisateurs
    RESULTS_DIR = INSTANCE_DIR / "resultats"          # une analyse = un dossier
    CALIBRATION_DIR = INSTANCE_DIR / "calibrations"   # calibrations de la vitesse (4 clics), une par vidéo
    DEMO_VIDEOS_DIR = ROOT / "data" / "videos"        # vidéos de démonstration proposées
    SCENES_DIR = ROOT / "config" / "scenes"
    PIPELINE_CONFIG = ROOT / "config" / "default.yaml"
    ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    MAX_CONTENT_LENGTH = 600 * 1024 * 1024            # 600 Mo par vidéo

    # Les comptes créés depuis la page d'inscription attendent la validation d'un administrateur
    REGISTRATION_REQUIRES_APPROVAL = True
    # Administrateur créé au premier démarrage s'il n'existe aucun compte
    DEFAULT_ADMIN_USERNAME = os.environ.get("TRAFFICVISION_ADMIN_USER", "admin")
    # mot de passe initial : variable d'environnement (.env), sinon tiré au hasard au premier démarrage
    # et affiché une seule fois dans la console (jamais écrit dans le code ni dans Git)
    DEFAULT_ADMIN_PASSWORD = secret_or_none(os.environ.get("TRAFFICVISION_ADMIN_PASSWORD"))

    # file d'analyses en arrière-plan : démarrée par create_web_app() (run_web.py, serveur WSGI),
    # pas par les commandes « flask ... » qui ne doivent pas reprendre les analyses en attente
    START_WORKER = False
    WTF_CSRF_ENABLED = True                           # jeton anti-CSRF sur tous les formulaires
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"


class TestConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite://"
    SQLALCHEMY_ENGINE_OPTIONS = {}
    START_WORKER = False
    WTF_CSRF_ENABLED = False
    SECRET_KEY = "test"
    DEFAULT_ADMIN_PASSWORD = "Admin@2026"             # mot de passe connu des tests seulement

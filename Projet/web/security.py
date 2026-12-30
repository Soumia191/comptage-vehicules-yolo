"""Sécurité : jeton anti-CSRF, contrôle des rôles."""
from __future__ import annotations

import hmac
import secrets
from functools import wraps

from flask import abort, current_app, request, session
from flask_login import current_user, login_required


def csrf_token() -> str:
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(32)
    return session["_csrf"]


def check_csrf() -> None:
    """Refuse tout POST sans le jeton de la session (formulaire forgé depuis un autre site)."""
    if request.method != "POST" or not current_app.config.get("WTF_CSRF_ENABLED", True):
        return
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    expected = session.get("_csrf", "")
    if not expected or not hmac.compare_digest(sent, expected):
        abort(400, description="Jeton de sécurité invalide ou expiré. Rechargez la page.")


def admin_required(view):
    """Réservé aux administrateurs (403 pour un utilisateur connecté, connexion sinon)."""
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if not current_user.is_admin:
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def client_ip() -> str:
    return (request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip())[:64]


def password_problem(password: str) -> str | None:
    """Règle simple : 8 caractères, au moins une lettre et un chiffre."""
    if len(password) < 8:
        return "Le mot de passe doit contenir au moins 8 caractères."
    if not any(c.isalpha() for c in password) or not any(c.isdigit() for c in password):
        return "Le mot de passe doit contenir au moins une lettre et un chiffre."
    return None


def safe_back(target: str | None, fallback: str) -> str:
    """Adresse de retour d'un formulaire : uniquement un chemin interne (pas de redirection externe)."""
    from urllib.parse import urlparse
    if target and target.startswith("/") and not target.startswith("//") and not urlparse(target).netloc:
        return target
    return fallback

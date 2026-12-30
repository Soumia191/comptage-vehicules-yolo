"""Authentification par clé API (en-tête X-API-Key) et autorisation par rôle.

401 : clé absente ou fausse. 403 : clé valide mais rôle insuffisant. 500 : serveur sans clé configurée.
La clé voyage dans un en-tête, jamais dans l'URL (une URL est enregistrée dans les journaux).
"""
from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

# déclaré comme schéma de sécurité : /docs affiche un bouton « Authorize » pour saisir la clé une fois
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                              description="Valeur de TRAFFICVISION_API_KEY (ou de la clé d'administration) du .env")


def require_api_key(request: Request, x_api_key: Annotated[str | None, Depends(api_key_header)] = None) -> str:
    """Renvoie le rôle de l'appelant : « admin » ou « utilisateur »."""
    st = request.app.state.settings
    if not st.api_key and not st.admin_api_key:
        raise HTTPException(status_code=500, detail="Aucune clé API n'est configurée sur le serveur (.env).")
    if x_api_key and st.admin_api_key and secrets.compare_digest(x_api_key, st.admin_api_key):
        return "admin"
    if x_api_key and st.api_key and secrets.compare_digest(x_api_key, st.api_key):
        return "utilisateur"
    raise HTTPException(status_code=401, detail="Clé API absente ou invalide (en-tête X-API-Key).")


Role = Annotated[str, Depends(require_api_key)]


def require_admin(role: Role) -> str:
    if role != "admin":
        raise HTTPException(status_code=403, detail="Réservé à la clé d'administration.")
    return role

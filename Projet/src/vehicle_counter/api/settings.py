"""Réglages de l'API, lus dans l'environnement (.env lu par trafficvision-api, ou env_file de Docker)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ROOT


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Lit un fichier .env simple (CLE=valeur), sans écraser les variables déjà définies."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def secret_or_none(value: str | None) -> str | None:
    """Une valeur vide ou laissée à « changez-moi » (copie brute de .env.example) compte comme absente."""
    if not value or value.strip().lower().startswith("changez-moi"):
        return None
    return value


@dataclass
class Settings:
    api_key: str | None = None            # clé d'un programme client (rôle « utilisateur »)
    admin_api_key: str | None = None      # clé d'administration (réindexer l'assistant)
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5000"])
    weights: str | None = None            # None = celui de config/default.yaml
    log_dir: Path = ROOT / "logs"
    max_image_mb: int = 10
    max_video_mb: int = 200
    llm: str = "aucun"                    # « aucun » (extraits), « openai », « ollama:<modèle> »
    rate_limit_per_min: int = 120         # par adresse IP ; 0 = sans limite

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        return cls(
            api_key=secret_or_none(e("TRAFFICVISION_API_KEY")),
            admin_api_key=secret_or_none(e("TRAFFICVISION_ADMIN_API_KEY")),
            cors_origins=_list(e("TRAFFICVISION_CORS_ORIGINS", "http://localhost:5000")),
            weights=e("TRAFFICVISION_WEIGHTS") or None,
            log_dir=Path(e("TRAFFICVISION_LOG_DIR", str(ROOT / "logs"))),
            max_image_mb=int(e("TRAFFICVISION_MAX_IMAGE_MB", "10")),
            max_video_mb=int(e("TRAFFICVISION_MAX_VIDEO_MB", "200")),
            llm=e("TRAFFICVISION_LLM", "aucun"),
            rate_limit_per_min=int(e("TRAFFICVISION_RATE_LIMIT", "120")),
        )

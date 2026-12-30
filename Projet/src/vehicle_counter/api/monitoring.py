"""Surveillance du service : journal des requêtes, statistiques (/stats), relevés pour la dérive."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

logger = logging.getLogger("trafficvision.api")


class RequestStats:
    """Compteurs en mémoire : requêtes par route et par code, durée moyenne."""

    def __init__(self):
        self._lock = threading.Lock()
        self.started = time.time()
        self.by_route: dict[str, int] = defaultdict(int)
        self.by_code: dict[int, int] = defaultdict(int)
        self.total_ms = 0.0
        self.n = 0
        self.predictions = 0

    def add(self, path: str, code: int, ms: float) -> None:
        with self._lock:
            self.by_route[path] += 1
            self.by_code[code] += 1
            self.total_ms += ms
            self.n += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {"uptime_s": round(time.time() - self.started, 1), "requetes": self.n,
                    "par_route": dict(self.by_route), "par_code": {str(k): v for k, v in self.by_code.items()},
                    "duree_moyenne_ms": round(self.total_ms / self.n, 1) if self.n else 0.0,
                    "predictions": self.predictions}


class PredictionLog:
    """Une ligne JSON par image analysée : statistiques d'image et de détection, sans l'image elle-même
    (aucune donnée personnelle : ni pixels, ni plaque, ni visage)."""

    def __init__(self, log_dir: Path):
        self.path = Path(log_dir) / "predictions.jsonl"
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **record}, ensure_ascii=False) + "\n")


class RateLimiter:
    """Fenêtre glissante d'une minute par adresse IP : au-delà, 429."""

    def __init__(self, per_min: int):
        self.per_min = per_min
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        if self.per_min <= 0:
            return True
        now = time.time()
        with self._lock:
            q = self._hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_min:
                return False
            q.append(now)
            return True

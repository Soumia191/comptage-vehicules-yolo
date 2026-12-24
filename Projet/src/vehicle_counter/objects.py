"""Structures de données partagées entre détecteurs, compteur et sorties."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np


@dataclass
class TrackedObject:
    """Un véhicule suivi dans l'image courante."""

    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 en pixels
    class_name: str
    confidence: float


@dataclass
class CrossingEvent:
    """Un franchissement de ligne de comptage (une ligne du fichier events.csv)."""

    video: str
    frame: int
    timestamp_s: float
    track_id: int
    line_id: str
    direction: str
    direction_sign: int
    class_name: str
    confidence: float
    speed_kmh: float | None = None

    def to_row(self) -> dict:
        row = asdict(self)
        row["timestamp_s"] = round(self.timestamp_s, 3)
        row["confidence"] = round(self.confidence, 3)
        row["speed_kmh"] = None if self.speed_kmh is None else round(self.speed_kmh, 1)
        return row


@dataclass
class ViolationEvent:
    """Une alerte d'infraction (feu rouge ou excès de vitesse), à valider par un humain."""

    video: str
    type: str  # "feu_rouge" | "exces_vitesse"
    frame: int
    timestamp_s: float
    track_id: int
    class_name: str
    speed_kmh: float | None = None
    light_state: str = ""
    red_elapsed_s: float | None = None
    clip_path: str = ""
    note: str = ""  # ex. « franchissement reconstitué (occultation) »

    def to_row(self) -> dict:
        row = asdict(self)
        row["timestamp_s"] = round(self.timestamp_s, 3)
        row["speed_kmh"] = None if self.speed_kmh is None else round(self.speed_kmh, 1)
        row["red_elapsed_s"] = None if self.red_elapsed_s is None else round(self.red_elapsed_s, 2)
        return row


class VehicleTracker(Protocol):
    """Interface commune au système YOLO et à la baseline MOG2."""

    name: str

    def update(self, frame: np.ndarray) -> tuple[list[TrackedObject], list[tuple[float, float, float, float]]]:
        """Retourne (véhicules suivis, boîtes de personnes à flouter)."""
        ...

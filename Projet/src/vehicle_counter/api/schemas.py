"""Schémas Pydantic : le contrat de l'API. FastAPI s'en sert pour valider (422), documenter (/docs)
et donner des objets typés aux fonctions."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Health(BaseModel):
    status: str = "ok"
    version: str
    model_loaded: bool
    index_loaded: bool


class Detection(BaseModel):
    class_name: str = Field(description="voiture, moto, bus ou camion")
    confidence: float = Field(ge=0, le=1)
    bbox: list[float] = Field(min_length=4, max_length=4, description="x1, y1, x2, y2 en pixels")


class DetectOut(BaseModel):
    width: int
    height: int
    n_vehicules: int
    par_classe: dict[str, int]
    detections: list[Detection]
    luminosite: float = Field(description="moyenne des niveaux de gris, 0 à 1 (surveillance de la dérive)")
    contraste: float


class SensCount(BaseModel):
    ligne: str
    sens: str
    nombre: int


class CountOut(BaseModel):
    video: str
    scene: str
    counting_mode: str = Field(description="lines (par ligne) ou tracks (sans ligne)")
    n_vehicules: int
    n_alertes: int
    par_sens: list[SensCount]
    par_classe: dict[str, int]
    speed_mode: str
    processing_fps: float


class SceneOut(BaseModel):
    key: str
    name: str
    n_lines: int
    has_stop_line: bool
    has_homography: bool


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=1000, description="question en langage naturel")
    k: int = Field(default=5, ge=1, le=10, description="nombre de passages donnés au modèle")


class AnswerOut(BaseModel):
    reponse: str
    sources: list[str]
    mode: str
    citations_retirees: list[int] = []


class ReindexOut(BaseModel):
    n_passages: int
    phrases_retirees: list[str]

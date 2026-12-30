"""Chargement de la configuration globale (YAML) et de la description d'une scène (JSON).

Toutes les coordonnées d'une scène sont **normalisées** entre 0 et 1 (x / largeur, y / hauteur),
ce qui permet de réutiliser la même scène quelle que soit la résolution de la vidéo.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "default.yaml"

_FALLBACK_CONFIG: dict[str, Any] = {
    "model": {"weights": "yolo26n.pt", "imgsz": 640, "conf": 0.10, "iou": 0.5,
              "device": None, "tracker": "bytetrack.yaml"},
    "classes": {2: "voiture", 3: "moto", 5: "bus", 7: "camion"},
    "counting": {"min_track_hits": 3, "forget_after_s": 10.0, "duplicate_iou": 0.7,
                 "duplicate_containment": 0.8},
    "speed": {"window_s": 0.6, "smoothing": 7},
    "aggregation": {"interval_s": 900},
    "violations": {
        "red_light": {"enabled": True, "grace_s": 0.5, "clip_pre_s": 2.0, "clip_post_s": 2.0,
                      "heading_window_s": 0.6, "min_normal_ratio": 0.35},
        "speeding": {"enabled": True, "min_speed_samples": 5},
    },
    "privacy": {"blur_persons": True},
    "output": {"save_video": True, "video_max_width": 1280, "fallback_fps": 25.0},
    "baseline": {"history": 500, "var_threshold": 16, "min_area_ratio": 0.002,
                 "max_match_distance_ratio": 0.08, "max_missed_frames": 8, "warmup_frames": 25},
    "acceptance": {"wape_max": 0.10, "night_wape_max": 0.20, "f1_min": 0.90,
                   "baseline_ratio_min": 2.0, "fps_min": 25.0, "redlight_precision_min": 0.90,
                   "redlight_recall_min": 0.70, "speed_mae_max_kmh": 5.0, "tolerance_s": 1.0},
}


def deep_merge(base: dict, override: dict | None) -> dict:
    """Fusion récursive : les valeurs de ``override`` remplacent celles de ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge le YAML global (``config/default.yaml`` par défaut) complété par les valeurs par défaut."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    user_cfg: dict = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
    cfg = deep_merge(_FALLBACK_CONFIG, user_cfg)
    # « classes: auto » : toutes les classes du modèle (modèle fine-tuné). Sinon, les clés peuvent être
    # lues comme chaînes : on force des entiers.
    if isinstance(cfg["classes"], str):
        if cfg["classes"].strip().lower() != "auto":
            raise ValueError("classes doit être un dictionnaire {id: nom} ou « auto »")
        cfg["classes"] = "auto"
    else:
        cfg["classes"] = {int(k): str(v) for k, v in cfg["classes"].items()}
    return cfg


# --------------------------------------------------------------------------- scène


@dataclass
class LineSpec:
    """Segment orienté. Le sens « pos » est indiqué par la flèche dessinée sur la vidéo :
    il correspond au passage du côté gauche vers le côté droit du vecteur p1 → p2
    (repère image, y vers le bas)."""

    id: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    pos_name: str = "pos"
    neg_name: str = "neg"

    def to_pixels(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        a = np.array([self.p1[0] * width, self.p1[1] * height], dtype=float)
        b = np.array([self.p2[0] * width, self.p2[1] * height], dtype=float)
        return a, b

    def direction_name(self, sign: int) -> str:
        return self.pos_name if sign > 0 else self.neg_name

    @classmethod
    def from_dict(cls, d: dict) -> "LineSpec":
        return cls(id=str(d["id"]), p1=tuple(d["p1"]), p2=tuple(d["p2"]),
                   pos_name=d.get("pos_name", "pos"), neg_name=d.get("neg_name", "neg"))


@dataclass
class StopLineSpec(LineSpec):
    """Ligne d'arrêt du feu. ``violation_direction`` : 'pos', 'neg' ou 'both'."""

    violation_direction: str = "pos"

    @classmethod
    def from_dict(cls, d: dict) -> "StopLineSpec":
        base = LineSpec.from_dict(d)
        return cls(**asdict(base), violation_direction=d.get("violation_direction", "pos"))

    def is_violation_sign(self, sign: int) -> bool:
        if self.violation_direction == "both":
            return True
        return (sign > 0) == (self.violation_direction == "pos")


@dataclass
class TrafficLightSpec:
    """État du feu.

    * ``none``      : pas de feu (module infraction désactivé) ;
    * ``hsv``       : lecture de la couleur dans une zone (ROI) de l'image ;
    * ``cycle``     : cycle fixe connu (durée du cycle, début et durée du rouge) ;
    * ``intervals`` : intervalles de rouge annotés à la main, en secondes.
    """

    mode: str = "none"
    roi: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2 normalisés
    cycle_s: float = 90.0
    red_start_s: float = 0.0
    red_duration_s: float = 45.0
    yellow_duration_s: float = 0.0
    offset_s: float = 0.0
    red_intervals: list[tuple[float, float]] = field(default_factory=list)
    smoothing_frames: int = 5
    lit_ratio_min: float = 0.04

    @classmethod
    def from_dict(cls, d: dict | None) -> "TrafficLightSpec":
        if not d:
            return cls()
        d = dict(d)
        if d.get("roi") is not None:
            d["roi"] = tuple(d["roi"])
        d["red_intervals"] = [tuple(x) for x in d.get("red_intervals", [])]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class HomographySpec:
    """4 points de l'image (normalisés) et leurs coordonnées au sol en mètres.
    Ordre conseillé : haut-gauche, haut-droite, bas-droite, bas-gauche d'un rectangle au sol."""

    image_points: list[tuple[float, float]]
    world_points: list[tuple[float, float]]

    @classmethod
    def from_dict(cls, d: dict | None) -> "HomographySpec | None":
        if not d:
            return None
        if len(d["image_points"]) != 4 or len(d["world_points"]) != 4:
            raise ValueError("L'homographie demande exactement 4 points image et 4 points monde.")
        return cls(image_points=[tuple(p) for p in d["image_points"]],
                   world_points=[tuple(p) for p in d["world_points"]])


@dataclass
class SceneConfig:
    name: str
    counting_lines: list[LineSpec]
    anchor: str = "bottom_center"  # "bottom_center" (perspective) ou "center" (vue de dessus)
    stop_line: StopLineSpec | None = None
    traffic_light: TrafficLightSpec = field(default_factory=TrafficLightSpec)
    homography: HomographySpec | None = None
    speed_limit_kmh: float | None = None
    description: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "SceneConfig":
        lines = [LineSpec.from_dict(x) for x in d.get("counting_lines", [])]
        ids = [ln.id for ln in lines]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Identifiants de lignes dupliqués : {ids}")
        anchor = d.get("anchor", "bottom_center")
        if anchor not in ("bottom_center", "center"):
            raise ValueError("anchor doit valoir 'bottom_center' ou 'center'")
        return cls(
            name=d.get("name", "scene"),
            description=d.get("description", ""),
            anchor=anchor,
            counting_lines=lines,
            stop_line=StopLineSpec.from_dict(d["stop_line"]) if d.get("stop_line") else None,
            traffic_light=TrafficLightSpec.from_dict(d.get("traffic_light")),
            homography=HomographySpec.from_dict(d.get("homography")),
            speed_limit_kmh=d.get("speed_limit_kmh"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SceneConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        d = asdict(self)
        # Tuples -> listes pour un JSON propre
        return json.loads(json.dumps(d))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------------- vidéo ↔ scène
SCENES_DIR = ROOT / "config" / "scenes"
GENERIC_SCENE = "image_entiere"      # scène sans ligne, utilisable pour n'importe quelle vidéo


def generic_scene_path(scenes_dir: str | Path = SCENES_DIR) -> Path:
    return Path(scenes_dir) / f"{GENERIC_SCENE}.json"


def _norm_name(text: str) -> str:
    import re
    import unicodedata
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def find_scene_for_video(video: str | Path, scenes_dir: str | Path = SCENES_DIR) -> Path | None:
    """Retrouve la scène (lignes, feu, calibration) qui correspond à une vidéo.

    Une scène décrit UNE caméra : l'analyser avec la scène d'une autre caméra donne des
    comptages et des vitesses faux (lignes mal placées, mauvaise homographie). Ordre de recherche :

    1. la liste ``"videos"`` du JSON de la scène (noms de fichiers sans extension, insensible à la casse) ;
    2. le nom du fichier de scène (ou son champ ``name``) identique au nom de la vidéo ;
    3. tous les mots du nom de la scène présents dans le nom de la vidéo
       (``road_traffic`` ↔ « Road traffic video for object recognition »).

    Retourne ``None`` si aucune scène ne correspond : il faut alors en créer une
    (``scripts/calibrate_scene.py``).
    """
    vpath = Path(str(video).replace("\\", "/"))
    own = vpath.with_name(vpath.stem + "_scene.json")     # scène livrée à côté de la vidéo (ex. synthétique)
    if own.exists():
        return own
    stem = _norm_name(vpath.stem)
    words = set(stem.split())
    scenes = sorted(Path(scenes_dir).glob("*.json"))
    loaded = []
    for p in scenes:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(d, dict) and not d.get("generique"):   # la scène générique n'est jamais devinée
            loaded.append((p, d))
    for p, d in loaded:
        if any(_norm_name(v) == stem for v in d.get("videos", [])):
            return p
    for p, d in loaded:
        if stem in (_norm_name(p.stem), _norm_name(d.get("name", ""))):
            return p
    best, best_len = None, 0
    for p, d in loaded:
        sw = set(_norm_name(p.stem).split())
        if sw and sw <= words and len(sw) > best_len:
            best, best_len = p, len(sw)
    return best


def scene_matches_video(scene_name: str, video: str | Path, scenes_dir: str | Path = SCENES_DIR) -> bool | None:
    """True / False si l'on sait dire si la scène est la bonne pour la vidéo, None si aucune scène connue."""
    expected = find_scene_for_video(video, scenes_dir)
    if expected is None:
        return None
    try:
        name = json.loads(expected.read_text(encoding="utf-8")).get("name", expected.stem)
    except (OSError, json.JSONDecodeError):
        name = expected.stem
    return _norm_name(scene_name) in (_norm_name(name), _norm_name(expected.stem))

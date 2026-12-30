"""Synchronisation des scènes (config/scenes/*.json) avec la base, et choix de la scène d'une vidéo."""
from __future__ import annotations

import json
from pathlib import Path

from flask import current_app

from ..extensions import db
from ..models import Scene


def scene_summary(data: dict) -> dict:
    return {
        "name": data.get("name", ""),
        "description": data.get("description", ""),
        "n_lines": len(data.get("counting_lines", [])),
        "has_stop_line": bool(data.get("stop_line")),
        "has_homography": bool(data.get("homography")),
        "recommended_weights": data.get("weights"),
    }


def validate_scene_json(raw: bytes) -> dict:
    """Vérifie un fichier de scène avec le même code que le pipeline ; lève ValueError sinon."""
    from vehicle_counter.config import SceneConfig

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"JSON invalide : {e}") from e
    if not isinstance(data, dict) or not data.get("counting_lines"):
        raise ValueError("La scène doit contenir au moins une ligne de comptage (counting_lines).")
    try:
        SceneConfig.from_dict(data)        # même lecture que le pipeline
    except KeyError as e:
        raise ValueError(f"champ obligatoire manquant : {e.args[0]}") from e
    except (TypeError, ValueError, IndexError) as e:
        raise ValueError(str(e) or e.__class__.__name__) from e
    return data


def sync_scenes() -> int:
    """Ajoute ou met à jour en base chaque fichier de config/scenes. Retourne le nombre de scènes."""
    scenes_dir = Path(current_app.config["SCENES_DIR"])
    n = 0
    for path in sorted(scenes_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        info = scene_summary(data)
        scene = Scene.query.filter_by(key=path.stem).first()
        if scene is None:
            scene = Scene(key=path.stem, json_path=str(path), name=info["name"] or path.stem)
            db.session.add(scene)
        scene.json_path = str(path)
        scene.name = info["name"] or path.stem
        scene.description = info["description"]
        scene.n_lines = info["n_lines"]
        scene.has_stop_line = info["has_stop_line"]
        scene.has_homography = info["has_homography"]
        scene.recommended_weights = info["recommended_weights"]
        n += 1
    db.session.commit()
    return n


def detect_scene(video_name: str) -> Scene | None:
    """Scène de la caméra qui a filmé la vidéo (même règle que la ligne de commande)."""
    from vehicle_counter.config import find_scene_for_video

    path = find_scene_for_video(Path(video_name), current_app.config["SCENES_DIR"])
    if path is None:
        return None
    return Scene.query.filter_by(key=path.stem, is_enabled=True).first()


def scene_mismatch(scene: Scene, video_name: str) -> bool:
    from vehicle_counter.config import scene_matches_video

    return scene_matches_video(scene.name, Path(video_name), current_app.config["SCENES_DIR"]) is False

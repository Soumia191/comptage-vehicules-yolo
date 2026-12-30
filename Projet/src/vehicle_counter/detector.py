"""Détection YOLO pré-entraînée (COCO) + suivi multi-objets ByteTrack (Ultralytics)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ROOT
from .objects import TrackedObject

PERSON_CLASS_ID = 0
COCO_DEFAULT = {2: "voiture", 3: "moto", 5: "bus", 7: "camion"}


def resolve_weights(weights: str) -> str:
    """Cherche d'abord dans models/, sinon laisse Ultralytics télécharger les poids officiels."""
    p = Path(weights)
    if p.exists():
        return str(p)
    local = ROOT / "models" / p.name
    if local.exists():
        return str(local)
    return weights


def resolve_classes(model_names: dict, classes: dict[int, str] | str) -> dict[int, str]:
    """Classes suivies : celles de la config, ou toutes celles du modèle (« auto »).

    Garde-fou pour les modèles fine-tunés : si la config garde les identifiants COCO (2, 3, 5, 7)
    alors que le modèle a ses propres classes, on prend les classes du modèle (sinon « 2 » désignerait
    « bus » au lieu de « voiture » et le comptage par classe serait faux sans aucune erreur visible).
    """
    names = {int(k): str(v) for k, v in dict(model_names).items()}
    if classes == "auto":
        return names
    classes = {int(k): str(v) for k, v in classes.items()}
    if len(names) == 80:  # modèle COCO officiel
        return classes
    from .finetune import norm_name

    same = all(i in names and norm_name(names[i]) == norm_name(n) for i, n in classes.items())
    if same:
        return classes
    import warnings

    warnings.warn(f"Les classes de la config {classes} ne correspondent pas à celles du modèle {names} : "
                  "utilisation des classes du modèle (mettez « classes: auto » ou utilisez la config "
                  "générée config/finetuned_<nom>.yaml).", stacklevel=2)
    return names


class YoloTracker:
    """Une instance par vidéo : l'état du tracker (identifiants) est propre à la vidéo."""

    name = "yolo"

    def __init__(self, weights: str, classes: dict[int, str] | str, conf: float = 0.1, iou: float = 0.5,
                 imgsz: int = 640, device: str | None = None, tracker: str = "bytetrack.yaml",
                 detect_persons: bool = False):
        from ultralytics import YOLO  # import local : la baseline n'a pas besoin de torch

        self.weights = resolve_weights(weights)
        self.model = YOLO(self.weights)
        self.classes = resolve_classes(self.model.names, classes)
        # un modèle fine-tuné n'a en général pas de classe « person » : pas de floutage dans ce cas
        is_coco = len(self.model.names) == 80
        self.detect_persons = detect_persons and is_coco
        self._class_ids = sorted(self.classes) + ([PERSON_CLASS_ID] if self.detect_persons
                                                  and PERSON_CLASS_ID not in self.classes else [])
        self.kwargs = dict(conf=conf, iou=iou, imgsz=imgsz, tracker=tracker, classes=self._class_ids,
                           persist=True, verbose=False)
        if device not in (None, "", "auto"):
            self.kwargs["device"] = device
        self.name = f"yolo:{Path(self.weights).stem}"

    def update(self, frame: np.ndarray):
        result = self.model.track(frame, **self.kwargs)[0]
        vehicles: list[TrackedObject] = []
        persons: list[tuple[float, float, float, float]] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return vehicles, persons
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.int().cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else None
        for i in range(len(xyxy)):
            bbox = tuple(float(v) for v in xyxy[i])
            c = int(cls[i])
            if c == PERSON_CLASS_ID and c not in self.classes:
                persons.append(bbox)
                continue
            if ids is None or c not in self.classes:
                continue  # détection non encore confirmée par le tracker
            vehicles.append(TrackedObject(track_id=int(ids[i]), bbox=bbox,
                                          class_name=self.classes[c], confidence=float(confs[i])))
        return vehicles, persons


class YoloImageDetector:
    """Détection sur une seule image, sans suivi : utilisée par l'API (POST /v1/detect)."""

    def __init__(self, weights: str, classes: dict[int, str] | str, conf: float = 0.1, iou: float = 0.5,
                 imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO

        self.weights = resolve_weights(weights)
        self.model = YOLO(self.weights)
        self.classes = resolve_classes(self.model.names, classes)
        self.kwargs = dict(conf=conf, iou=iou, imgsz=imgsz, classes=sorted(self.classes), verbose=False)
        if device not in (None, "", "auto"):
            self.kwargs["device"] = device
        self.name = Path(self.weights).stem

    def detect(self, image: np.ndarray) -> list[dict]:
        boxes = self.model.predict(image, **self.kwargs)[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.int().cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        return [{"class_name": self.classes[int(c)], "confidence": round(float(s), 3),
                 "bbox": [round(float(v), 1) for v in b]}
                for b, c, s in zip(xyxy, cls, confs) if int(c) in self.classes]

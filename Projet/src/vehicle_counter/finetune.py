"""Fine-tuning de YOLO : extraction d'images, pré-annotation, conversion de jeux publics
(YOLO/Roboflow/CVAT, UA-DETRAC, MIO-TCD, VisDrone),
construction d'un jeu de données YOLO sans fuite, entraînement.

Règle d'or : on découpe entraînement / validation PAR GROUPE (vidéo, séquence), jamais par image,
et les vidéos marquées « test » dans annotations/manifest.csv ne servent jamais à l'entraînement.
Sinon des images quasi identiques se retrouvent des deux côtés et les scores sont faussement bons.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd
import yaml

from .config import ROOT, load_config

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
NAMES_FILES = ("classes.txt", "obj.names", "_darknet.labels")

_FALLBACK = {
    "classes": ["voiture", "moto", "bus", "camion", "triporteur"],
    "mapping": {"car": "voiture", "motorcycle": "moto", "bus": "bus", "truck": "camion"},
    "dataset": {"val_ratio": 0.2, "seed": 42, "every_s": 1.0, "ua_detrac_stride": 10,
                "manifest": "annotations/manifest.csv"},
    "train": {"model": "yolo26n.pt", "epochs": 50, "imgsz": 640, "batch": 16, "patience": 15,
              "device": "auto", "workers": 4, "project": "runs/finetune"},
}


# ----------------------------------------------------------------------------- configuration


def load_finetune_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "finetune.yaml"
    cfg = json.loads(json.dumps(_FALLBACK))
    if path.exists():
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def norm_name(name: str) -> str:
    """« Three wheelers (CNG) » -> « three_wheelers_(cng) »."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def slug(name: str) -> str:
    """Nom de fichier sûr : « Road traffic (cutter).mp4 » -> « road_traffic_cutter »."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", Path(str(name)).stem if "." in str(name)[-6:] else str(name))
    return s.strip("_").lower() or "video"


class ClassMapper:
    """Convertit les noms de classes des différentes sources vers les classes du projet."""

    def __init__(self, classes: list[str], mapping: dict[str, str | None]):
        self.classes = list(classes)
        self.index = {norm_name(c): i for i, c in enumerate(self.classes)}
        self.mapping = {norm_name(k): (None if v is None else norm_name(v)) for k, v in mapping.items()}
        self.unknown: Counter = Counter()
        self.dropped: Counter = Counter()

    def __call__(self, source_name: str) -> int | None:
        n = norm_name(source_name)
        if n in self.mapping:
            target = self.mapping[n]
            if target is None:
                self.dropped[n] += 1
                return None
            if target not in self.index:
                raise ValueError(f"La classe cible « {target} » (pour « {source_name} ») n'est pas "
                                 f"dans la liste classes : {self.classes}")
            return self.index[target]
        if n in self.index:
            return self.index[n]
        self.unknown[n] += 1
        return None


# ----------------------------------------------------------------------------- échantillons


@dataclass
class Sample:
    """Une image et ses boîtes au format YOLO (classe projet, xc, yc, w, h normalisés)."""

    image: Path
    boxes: list[tuple[int, float, float, float, float]]
    group: str                       # vidéo / séquence : l'unité de découpage
    source: str
    ignore_regions: list[tuple[float, float, float, float]] = field(default_factory=list)  # pixels
    split: str | None = None         # « train » / « val » imposé par le jeu (découpage officiel), sinon tirage


def group_from_stem(stem: str) -> str:
    """Devine la vidéo d'origine d'une image.

    « carrefour_01__f000123 » -> « carrefour_01 » (images extraites par ce projet) ;
    « MVI_20011_img00031_jpg.rf.8a3… » (export Roboflow) -> « mvi_0_img0_jpg ».
    """
    base = stem.split(".rf.")[0]
    if "__f" in base:
        return slug(base.split("__f")[0])
    return slug(re.sub(r"\d+", "0", base))


def read_names_file(root: Path) -> list[str] | None:
    """Noms de classes d'un export YOLO : data.yaml (Roboflow, Ultralytics) ou classes.txt / obj.names."""
    for p in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        names = d.get("names") if isinstance(d, dict) else None
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=int)]
        if isinstance(names, list):
            return [str(n) for n in names]
    for fname in NAMES_FILES:
        for p in sorted(root.rglob(fname)):
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines
    return None


def _find_image(label: Path, images_by_stem: dict[str, Path]) -> Path | None:
    cands = []
    parts = list(label.parts)
    if "labels" in parts:
        i = len(parts) - 1 - parts[::-1].index("labels")
        cands.append(Path(*parts[:i], "images", *parts[i + 1:]).with_suffix(""))
    cands.append(label.with_suffix(""))
    for c in cands:
        for ext in IMAGE_EXT:
            p = c.with_suffix(ext)
            if p.exists():
                return p
    return images_by_stem.get(label.stem)


def read_yolo_dir(root: str | Path, mapper: ClassMapper, source: str | None = None,
                  names: list[str] | None = None,
                  group_fn: Callable[[str], str] = group_from_stem) -> list[Sample]:
    """Lit un dossier au format YOLO (Roboflow, CVAT « YOLO 1.1 », Label Studio, pré-annotation)."""
    root = Path(root)
    names = names or read_names_file(root)
    if not names:
        raise FileNotFoundError(f"{root} : noms de classes introuvables (data.yaml, classes.txt ou obj.names)")
    images_by_stem = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT}
    samples = []
    for label in sorted(root.rglob("*.txt")):
        if label.name in NAMES_FILES or label.name in ("train.txt", "valid.txt", "test.txt", "README.txt"):
            continue
        image = _find_image(label, images_by_stem)
        if image is None:
            continue
        boxes = []
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if cid >= len(names):
                continue
            target = mapper(names[cid])
            if target is None:
                continue
            xc, yc, w, h = (float(v) for v in parts[1:5])
            boxes.append((target, xc, yc, w, h))
        samples.append(Sample(image=image, boxes=boxes, group=group_fn(image.stem), source=source or slug(root.name)))
    return samples


def read_ua_detrac(xml_dir: str | Path, images_root: str | Path, mapper: ClassMapper,
                   stride: int = 10, source: str = "ua_detrac") -> list[Sample]:
    """UA-DETRAC : un XML par séquence (DETRAC-Train-Annotations-XML) et les images
    Insight-MVI_Data/<séquence>/img00001.jpg. Les « ignored_region » sont masquées à l'écriture."""
    xml_dir, images_root = Path(xml_dir), Path(images_root)
    samples = []
    for xml_path in sorted(xml_dir.glob("*.xml")):
        seq = xml_path.stem.replace("_v3", "")
        tree = ET.parse(xml_path).getroot()
        ignore = []
        reg = tree.find("ignored_region")
        if reg is not None:
            for b in reg.findall("box"):
                x0, t = float(b.get("left")), float(b.get("top"))
                ignore.append((x0, t, x0 + float(b.get("width")), t + float(b.get("height"))))
        size = None
        for frame in tree.findall("frame"):
            num = int(frame.get("num"))
            if (num - 1) % max(1, stride):
                continue
            img = images_root / seq / f"img{num:05d}.jpg"
            if not img.exists():
                continue
            if size is None:
                h, w = cv2.imread(str(img)).shape[:2]
                size = (w, h)
            W, H = size
            boxes = []
            tl = frame.find("target_list")
            for t in (tl.findall("target") if tl is not None else []):
                b, a = t.find("box"), t.find("attribute")
                cid = mapper(a.get("vehicle_type", "car") if a is not None else "car")
                if cid is None:
                    continue
                x0, tp, bw, bh = (float(b.get(k)) for k in ("left", "top", "width", "height"))
                boxes.append((cid, (x0 + bw / 2) / W, (tp + bh / 2) / H, bw / W, bh / H))
            samples.append(Sample(image=img, boxes=boxes, group=slug(seq), source=source, ignore_regions=ignore))
    return samples


def read_mio_tcd(csv_path: str | Path, images_dir: str | Path, mapper: ClassMapper,
                 source: str = "mio_tcd", limit: int | None = None) -> list[Sample]:
    """MIO-TCD localisation : gt_train.csv (image_id, label, x1, y1, x2, y2) + images train/<id>.jpg.
    Les images sont indépendantes (pas de vidéo connue) : chaque image est son propre groupe."""
    from PIL import Image

    df = pd.read_csv(csv_path, header=None, names=["image_id", "label", "x1", "y1", "x2", "y2"],
                     dtype={"image_id": str})
    samples = []
    for image_id, rows in df.groupby("image_id", sort=True):
        img = Path(images_dir) / f"{image_id}.jpg"
        if not img.exists():
            continue
        with Image.open(img) as im:
            W, H = im.size
        boxes = []
        for r in rows.itertuples():
            cid = mapper(r.label)
            if cid is None:
                continue
            boxes.append((cid, (r.x1 + r.x2) / 2 / W, (r.y1 + r.y2) / 2 / H, (r.x2 - r.x1) / W, (r.y2 - r.y1) / H))
        samples.append(Sample(image=img, boxes=boxes, group=f"mio_{image_id}", source=source))
        if limit and len(samples) >= limit:
            break
    return samples


VISDRONE_CLASSES = {1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van", 6: "truck",
                    7: "tricycle", 8: "awning_tricycle", 9: "bus", 10: "motor"}


def read_visdrone(root: str | Path, mapper: ClassMapper, split: str | None = "auto",
                  source: str = "visdrone") -> list[Sample]:
    """VisDrone2019-DET : <root>/images/*.jpg et <root>/annotations/*.txt, une ligne par objet :
    gauche, haut, largeur, hauteur, score, catégorie, troncature, occlusion (pixels).

    Catégorie 0 (« ignored regions ») et 11 (« others ») : zones masquées à l'écriture.
    Le groupe est l'identifiant de la séquence d'origine (« 0000001 » dans 0000001_02999_d_0000005.jpg).
    ``split="auto"`` : découpage officiel déduit du nom du dossier (…-DET-train / …-DET-val).
    """
    from PIL import Image

    root = Path(root)
    if split == "auto":
        name = root.name.lower()
        split = "val" if name.endswith("val") else "train" if name.endswith("train") else None
    samples = []
    for ann in sorted((root / "annotations").glob("*.txt")):
        img = root / "images" / f"{ann.stem}.jpg"
        if not img.exists():
            continue
        with Image.open(img) as im:
            W, H = im.size
        boxes, ignore = [], []
        for line in ann.read_text(encoding="utf-8").splitlines():
            parts = [p for p in line.strip().split(",") if p != ""]
            if len(parts) < 6:
                continue
            x0, t, w, h = (float(v) for v in parts[:4])
            score, cat = int(float(parts[4])), int(float(parts[5]))
            if cat not in VISDRONE_CLASSES or score == 0:  # zone ignorée, « others » : ni objet, ni fond
                ignore.append((x0, t, x0 + w, t + h))
                continue
            cid = mapper(VISDRONE_CLASSES[cat])
            if cid is None or w <= 0 or h <= 0:
                continue
            boxes.append((cid, (x0 + w / 2) / W, (t + h / 2) / H, w / W, h / H))
        samples.append(Sample(image=img, boxes=boxes, group=f"vd_{ann.stem.split('_')[0]}", source=source,
                              ignore_regions=ignore, split=split))
    return samples


# ----------------------------------------------------------------------------- vidéos -> images


def read_manifest_test_groups(manifest: str | Path | None) -> set[str]:
    """Vidéos réservées au test (split = test) : elles ne doivent jamais servir à l'entraînement."""
    if not manifest or not Path(manifest).exists():
        return set()
    df = pd.read_csv(manifest)
    if "split" not in df.columns:
        return set()
    return {slug(v) for v in df.loc[df["split"].astype(str).str.lower() == "test", "video"]}


def extract_frames(video: str | Path, out_dir: str | Path, every_s: float = 1.0,
                   max_frames: int | None = None, start_s: float = 0.0) -> list[Path]:
    """Une image toutes les ``every_s`` secondes, nommée <vidéo>__f<index>.jpg."""
    video, out_dir = Path(video), Path(out_dir)
    name = slug(video.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(every_s * fps)))
    first = int(round(start_s * fps))
    written, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i >= first and (i - first) % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                p = out_dir / f"{name}__f{i:06d}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                written.append(p)
                if max_frames and len(written) >= max_frames:
                    break
        i += 1
    cap.release()
    return written


# ----------------------------------------------------------------------------- pré-annotation


def write_yolo_labels(path: Path, boxes: Iterable[tuple[int, float, float, float, float]]) -> None:
    lines = [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def autolabel(images: list[Path], weights: str, mapper: ClassMapper, conf: float = 0.35,
              imgsz: int = 960, device: str | None = None) -> dict:
    """Pré-annote des images avec un grand modèle pré-entraîné (COCO), au format YOLO du projet.

    Ces étiquettes sont un BROUILLON : il faut les corriger à la main (CVAT, Label Studio),
    sinon le modèle fine-tuné apprend les erreurs du modèle qui a pré-annoté. Les classes
    absentes de COCO (triporteur…) sont toujours à ajouter à la main.
    """
    from ultralytics import YOLO

    from .detector import resolve_weights

    model = YOLO(resolve_weights(weights))
    names = model.names
    stats = Counter()
    kwargs = dict(conf=conf, imgsz=imgsz, verbose=False)
    if device not in (None, "", "auto"):
        kwargs["device"] = device
    for img in images:
        r = model.predict(str(img), **kwargs)[0]
        boxes = []
        if r.boxes is not None and len(r.boxes):
            for (xc, yc, w, h), c in zip(r.boxes.xywhn.cpu().numpy(), r.boxes.cls.int().cpu().numpy()):
                cid = mapper(names[int(c)])
                if cid is not None:
                    boxes.append((cid, float(xc), float(yc), float(w), float(h)))
                    stats[mapper.classes[cid]] += 1
        write_yolo_labels(img.with_suffix(".txt"), boxes)
    for folder in {img.parent for img in images}:
        (folder / "classes.txt").write_text("\n".join(mapper.classes) + "\n", encoding="utf-8")
    return dict(stats)


def export_cvat_yolo_zip(images_dir: str | Path, classes: list[str], zip_path: str | Path) -> Path:
    """Archive d'annotations « YOLO 1.1 » à importer dans une tâche CVAT contenant les mêmes images."""
    images_dir, zip_path = Path(images_dir), Path(zip_path)
    imgs = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "\n".join(classes) + "\n")
        z.writestr("obj.data", f"classes = {len(classes)}\nnames = data/obj.names\n"
                               "train = data/train.txt\n")
        z.writestr("train.txt", "\n".join(f"data/obj_train_data/{p.name}" for p in imgs) + "\n")
        for p in imgs:
            lab = p.with_suffix(".txt")
            z.writestr(f"obj_train_data/{p.stem}.txt", lab.read_text(encoding="utf-8") if lab.exists() else "")
    return zip_path


# ----------------------------------------------------------------------------- jeu de données


def split_groups(groups: list[str], val_ratio: float, seed: int) -> set[str]:
    """Choisit les groupes de validation (au moins 1 dès qu'il y a 2 groupes)."""
    uniq = sorted(set(groups))
    if len(uniq) < 2 or val_ratio <= 0:
        return set()
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n_val = min(len(uniq) - 1, max(1, int(round(val_ratio * len(uniq)))))
    return set(uniq[:n_val])


def _clip_box(xc, yc, w, h):
    x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
    x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def build_dataset(samples: list[Sample], out_dir: str | Path, classes: list[str], val_ratio: float = 0.2,
                  seed: int = 42, test_groups: set[str] | None = None,
                  max_per_source: int | None = None, min_box_px: float = 4.0,
                  keep_empty: bool = True, max_side: int | None = None) -> dict:
    """Écrit out_dir/images/{train,val}, out_dir/labels/{train,val}, data.yaml et stats.json.

    ``max_side`` : réduit les images dont le grand côté dépasse cette taille (les étiquettes YOLO sont
    normalisées, donc inchangées) — utile pour les photos de drone de 2000 px quand on entraîne en 640-1024.
    """
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    test_groups = test_groups or set()
    stats: dict = {"excluded_test_images": 0, "sources": {}, "classes": classes,
                   "boxes": {"train": Counter(), "val": Counter()}, "images": Counter(),
                   "groups": {"train": [], "val": []}}

    by_source: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.group in test_groups:
            stats["excluded_test_images"] += 1
            continue
        by_source[s.source].append(s)

    for source, items in by_source.items():
        if max_per_source and len(items) > max_per_source:
            rng = random.Random(seed)
            items = sorted(rng.sample(items, max_per_source), key=lambda s: str(s.image))
        free = [s.group for s in items if s.split is None]
        val_groups = split_groups(free, val_ratio, seed)
        fixed_val = {s.group for s in items if s.split == "val"}
        leak = fixed_val & {s.group for s in items if s.split == "train"}
        if leak:
            # le découpage officiel (ex. VisDrone) partage quelques séquences entre train et val :
            # on remet ces images de validation en entraînement pour qu'aucune séquence ne soit des deux côtés
            moved = 0
            for s in items:
                if s.group in leak and s.split == "val":
                    s.split = "train"
                    moved += 1
            fixed_val -= leak
            stats.setdefault("notes", []).append(
                f"{source} : {moved} images de validation officielle passées en entraînement "
                f"({len(leak)} séquences présentes des deux côtés)")
        n_written = 0
        for s in items:
            split = s.split or ("val" if s.group in val_groups else "train")
            img = cv2.imread(str(s.image))
            if img is None:
                continue
            H, W = img.shape[:2]
            for x1, y1, x2, y2 in s.ignore_regions:  # zones non annotées : masquées pour ne pas apprendre « fond »
                img[int(max(0, y1)):int(min(H, y2)), int(max(0, x1)):int(min(W, x2))] = 114
            resized = bool(max_side) and max(H, W) > max_side
            if resized:
                k = max_side / max(H, W)
                img = cv2.resize(img, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
                H, W = img.shape[:2]
            boxes = []
            for c, xc, yc, w, h in s.boxes:
                cb = _clip_box(xc, yc, w, h)
                if cb is None or cb[2] * W < min_box_px or cb[3] * H < min_box_px:
                    continue
                boxes.append((c, *cb))
            if not boxes and not keep_empty:
                continue
            stem = slug(s.image.stem)
            # UA-DETRAC : chaque séquence a son img00001.jpg -> on préfixe par le groupe s'il n'y est pas déjà
            name = f"{slug(source)}__{stem}" if stem.startswith(s.group) else f"{slug(source)}__{s.group}__{stem}"
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            if s.ignore_regions or resized:
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                shutil.copy2(s.image, out / "images" / split / f"{name}{s.image.suffix.lower()}")
            write_yolo_labels(out / "labels" / split / f"{name}.txt", boxes)
            for b in boxes:
                stats["boxes"][split][classes[b[0]]] += 1
            stats["images"][split] += 1
            n_written += 1
        all_val = val_groups | fixed_val
        stats["sources"][source] = {"images": n_written, "groups": len({s.group for s in items}),
                                    "val_groups": sorted(all_val)}
        stats["groups"]["val"] += sorted(all_val)
        stats["groups"]["train"] += sorted({s.group for s in items} - all_val)

    if not stats["images"]["train"]:
        raise ValueError("Aucune image d'entraînement : vérifiez les sources et le manifeste.")
    if not stats["images"]["val"]:
        # une seule vidéo : on prend ses dernières images en validation (fuite possible, signalée)
        stats["warning"] = ("Une seule vidéo/séquence : validation tirée de la même vidéo, les scores "
                            "de validation seront optimistes. Ajoutez une deuxième vidéo.")
        train_imgs = sorted((out / "images" / "train").iterdir())
        for p in train_imgs[-max(1, len(train_imgs) // 5):]:
            for sub, ext in (("images", p.suffix), ("labels", ".txt")):
                src = out / sub / "train" / f"{p.stem}{ext}"
                (out / sub / "val").mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), out / sub / "val" / src.name)
            stats["images"]["train"] -= 1
            stats["images"]["val"] += 1

    # pas de clé « path » : Ultralytics prend alors le dossier du data.yaml, donc le jeu reste valable
    # s'il est déplacé ou copié sur une autre machine (Windows ↔ Linux)
    data = {"train": "images/train", "val": "images/val", "names": {i: c for i, c in enumerate(classes)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    js = json.loads(json.dumps(stats, default=lambda o: dict(o)))
    (out / "stats.json").write_text(json.dumps(js, indent=2, ensure_ascii=False), encoding="utf-8")
    return js


# ----------------------------------------------------------------------------- entraînement


def resolve_device(device) -> str:
    if device not in (None, "", "auto"):
        return str(device)
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def write_finetuned_config(weights: Path, classes: list[str], out_path: Path,
                           base_config: str | Path | None = None, imgsz: int | None = None) -> Path:
    """Config prête pour scripts/run.py : la config par défaut avec les poids et les classes du modèle fine-tuné."""
    cfg = load_config(base_config)
    try:
        rel = weights.resolve().relative_to(ROOT.resolve())
    except ValueError:
        rel = weights.resolve()
    cfg["model"]["weights"] = rel.as_posix()
    if imgsz:
        cfg["model"]["imgsz"] = int(imgsz)  # même taille d'entrée qu'à l'entraînement
    cfg["classes"] = {i: c for i, c in enumerate(classes)}
    try:
        shown = out_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        shown = out_path.as_posix()
    header = ("# Généré par scripts/train_finetune.py : modèle fine-tuné.\n"
              f"# Utilisation : python scripts/run.py --config {shown} --name yolo_finetune ...\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_path


def train(data_yaml: str | Path, name: str, tcfg: dict, classes: list[str]) -> dict:
    """Lance l'entraînement Ultralytics puis enregistre models/<name>.pt, ses métriques et sa config."""
    from ultralytics import YOLO

    from .detector import resolve_weights

    device = resolve_device(tcfg.get("device"))
    model = YOLO(resolve_weights(tcfg["model"]))
    results = model.train(
        data=str(data_yaml), epochs=int(tcfg["epochs"]), imgsz=int(tcfg["imgsz"]), batch=int(tcfg["batch"]),
        patience=int(tcfg["patience"]), device=device, workers=int(tcfg.get("workers", 4)),
        project=str(ROOT / tcfg.get("project", "runs/finetune")), name=name, exist_ok=True,
        seed=42, deterministic=True, plots=True, verbose=False,
    )
    save_dir = Path(getattr(results, "save_dir", None) or model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        best = save_dir / "weights" / "last.pt"
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    final = models_dir / f"{name}.pt"
    shutil.copy2(best, final)

    val = YOLO(str(final)).val(data=str(data_yaml), imgsz=int(tcfg["imgsz"]), device=device,
                               plots=False, verbose=False, project=str(save_dir), name="val_final",
                               exist_ok=True)
    # mAP par classe, seulement pour les classes présentes en validation (sinon Ultralytics renvoie la moyenne)
    per_class = {}
    try:
        for j, i in enumerate(val.box.ap_class_index):
            per_class[classes[int(i)]] = round(float(val.box.ap[j]), 4)
    except Exception:
        pass
    absent = [c for c in classes if c not in per_class]
    metrics = {
        "name": name, "base_model": tcfg["model"], "device": device, "epochs": int(tcfg["epochs"]),
        "imgsz": int(tcfg["imgsz"]), "weights": final.relative_to(ROOT).as_posix(),
        "map50": round(float(val.box.map50), 4), "map50_95": round(float(val.box.map), 4),
        "precision": round(float(val.box.mp), 4), "recall": round(float(val.box.mr), 4),
        "map50_95_par_classe": per_class, "classes_absentes_en_validation": absent,
        "run_dir": str(save_dir),
    }
    (models_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    cfg_path = write_finetuned_config(final, classes, ROOT / "config" / f"finetuned_{name}.yaml",
                                      imgsz=int(tcfg["imgsz"]))
    metrics["config"] = cfg_path.relative_to(ROOT).as_posix()
    return metrics


def yolo_names_ok(model_names: dict, cfg_classes: dict) -> tuple[bool, str]:
    """Vérifie que les identifiants de la config existent dans le modèle et désignent les mêmes classes
    (pour un modèle fine-tuné ; un modèle COCO a 80 classes aux noms anglais)."""
    if len(model_names) == 80:
        return True, ""
    bad = [(i, n) for i, n in cfg_classes.items()
           if int(i) not in model_names or norm_name(model_names[int(i)]) != norm_name(n)]
    if bad:
        return False, (f"Les classes de la config {dict(cfg_classes)} ne correspondent pas à celles du modèle "
                       f"{dict(model_names)}. Utilisez la config générée (config/finetuned_<nom>.yaml) "
                       f"ou « classes: auto ».")
    return True, ""


def boxes_from_mask_like(_: np.ndarray) -> list:  # pragma: no cover - réservé à une extension future
    return []

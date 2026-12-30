"""Commande trafficvision-drift : les images reçues ressemblent-elles encore aux vidéos de référence ?

Un modèle peut se dégrader sans qu'on touche au code : une caméra salie, la nuit, la pluie, un autre
angle. On compare des statistiques simples des images récentes à celles des vidéos de test :

    luminosite   moyenne des niveaux de gris (0 à 1)
    contraste    écart-type des niveaux de gris (0 à 1)
    n_vehicules  véhicules détectés par image        (si la référence a été faite avec --detect)
    confiance    confiance moyenne des détections    (idem)

L'écart d'une variable vaut |moyenne récente − moyenne de référence| / écart-type de référence.
Au-delà de SEUIL_DERIVE, la variable est en DÉRIVE et la commande se termine avec le code 1.

    trafficvision-drift --reference data/videos/demo_parking.mp4 data/videos/demo_carrefour_feu.mp4
    trafficvision-drift                         # relevés de l'API (logs/predictions.jsonl)
    trafficvision-drift --videos nouvelles/     # des vidéos à analyser, avant de leur faire confiance
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT

REFERENCE = ROOT / "config" / "drift_reference.json"
PREDICTIONS = ROOT / "logs" / "predictions.jsonl"
SEUIL_DERIVE = 1.0
MIN_RELEVES = 30
VARIABLES = ("luminosite", "contraste", "n_vehicules", "confiance")


def image_stats(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    g = gray.astype(np.float32) / 255.0
    return {"luminosite": round(float(g.mean()), 4), "contraste": round(float(g.std()), 4)}


def detection_stats(detections: list[dict]) -> dict:
    confs = [d["confidence"] for d in detections]
    return {"n_vehicules": len(detections), "confiance": round(float(np.mean(confs)), 4) if confs else None}


def video_frames(path: Path, every_s: float = 1.0):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * every_s)))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield frame
        i += 1
    cap.release()


def mean_shift(reference: list[float], recent: list[float]) -> float:
    """Écart des moyennes, en écarts-types de la référence."""
    ref = np.asarray([v for v in reference if v is not None], dtype=float)
    rec = np.asarray([v for v in recent if v is not None], dtype=float)
    if len(ref) < 2 or len(rec) == 0:
        return float("nan")
    sd = float(ref.std(ddof=1)) or 1e-6
    return abs(float(rec.mean()) - float(ref.mean())) / sd


def compare(reference: dict, recent: list[dict], seuil: float = SEUIL_DERIVE) -> dict:
    out = {}
    for v in VARIABLES:
        ref = reference.get(v) or []
        rec = [r.get(v) for r in recent if r.get(v) is not None]
        if len(ref) < 2 or not rec:
            continue
        shift = mean_shift(ref, rec)
        out[v] = {"reference": round(float(np.mean(ref)), 4), "recent": round(float(np.mean(rec)), 4),
                  "ecart": round(shift, 2), "derive": bool(shift > seuil)}
    return out


def build_reference(videos: list[Path], detector=None, every_s: float = 1.0) -> dict:
    ref: dict[str, list] = {v: [] for v in VARIABLES}
    for path in videos:
        for frame in video_frames(path, every_s):
            st = image_stats(frame)
            if detector is not None:
                st.update(detection_stats(detector.detect(frame)))
            for k, val in st.items():
                if val is not None:
                    ref[k].append(val)
    ref = {k: v for k, v in ref.items() if v}
    ref["videos"] = [p.name for p in videos]
    return ref


def read_predictions(path: Path, n: int) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[-n:]


def report(res: dict) -> str:
    lines = [f"{'variable':<12} {'référence':>10} {'récent':>10} {'écart':>7}  état"]
    for v, r in res.items():
        lines.append(f"{v:<12} {r['reference']:>10.3f} {r['recent']:>10.3f} {r['ecart']:>7.2f}  "
                     f"{'DÉRIVE' if r['derive'] else 'ok'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", nargs="+", help="vidéos de référence : écrit le fichier de référence")
    ap.add_argument("--detect", action="store_true", help="avec --reference : ajoute n_vehicules et confiance")
    ap.add_argument("--ref-file", default=str(REFERENCE))
    ap.add_argument("--log", default=str(PREDICTIONS), help="relevés de l'API (une ligne JSON par image)")
    ap.add_argument("--videos", help="dossier ou fichier vidéo à comparer à la référence")
    ap.add_argument("--n", type=int, default=200, help="nombre de relevés récents à comparer")
    ap.add_argument("--seuil", type=float, default=SEUIL_DERIVE)
    args = ap.parse_args(argv)

    if args.reference:
        detector = None
        if args.detect:
            from .config import load_config
            from .detector import YoloImageDetector

            cfg = load_config()
            m = cfg["model"]
            detector = YoloImageDetector(m["weights"], cfg["classes"], conf=m["conf"], iou=m["iou"],
                                         imgsz=m["imgsz"], device=m.get("device"))
        ref = build_reference([Path(v) for v in args.reference], detector)
        Path(args.ref_file).write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
        n = len(ref.get("luminosite", []))
        print(f"Référence écrite : {args.ref_file} ({n} images de {len(args.reference)} vidéo(s))")
        return 0

    ref_path = Path(args.ref_file)
    if not ref_path.exists():
        print(f"Pas de référence ({ref_path}) : lancez d'abord --reference <vidéos de test>", file=sys.stderr)
        return 2
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    if args.videos:
        src = Path(args.videos)
        vids = sorted(p for p in src.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}) \
            if src.is_dir() else [src]
        recent = [image_stats(f) for v in vids for f in video_frames(v)]
    else:
        recent = read_predictions(Path(args.log), args.n)
    if len(recent) < MIN_RELEVES:
        print(f"{len(recent)} relevé(s) : il en faut au moins {MIN_RELEVES} pour conclure.", file=sys.stderr)
        return 2
    res = compare(reference, recent, args.seuil)
    print(f"{len(recent)} relevés récents comparés à la référence ({', '.join(reference.get('videos', []))})")
    print(report(res))
    return 1 if any(r["derive"] for r in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())

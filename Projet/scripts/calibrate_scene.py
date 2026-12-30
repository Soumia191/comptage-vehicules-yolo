"""Outil interactif pour décrire une scène (carrefour) sur la première image d'une vidéo.

    python scripts/calibrate_scene.py --video data/videos/carrefour.mp4 --out config/scenes/carrefour.json

Touches (fenêtre vidéo), puis clics gauche sur l'image :
    l   ligne de comptage      (2 clics) — la flèche jaune indique le sens « pos »
    s   ligne d'arrêt du feu   (2 clics)
    t   zone du feu tricolore  (2 clics : coins opposés) → mode « hsv »
    h   homographie            (4 clics : coins d'un rectangle au sol, ordre haut-g, haut-d, bas-d, bas-g)
    a   ancrage bottom_center / center
    v   limite de vitesse
    u   annuler le dernier élément      c   annuler les clics en cours
    w   enregistrer                      q   quitter
Les noms et dimensions sont demandés dans le terminal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from vehicle_counter.config import LineSpec
from vehicle_counter.video_io import read_frame, resize_max_width
from vehicle_counter.visualization import draw_line

HELP = ["l: ligne comptage  s: ligne arret  t: zone feu  h: homographie (4 pts)",
        "a: ancrage  v: vitesse max  u: annuler  c: effacer clics  w: enregistrer  q: quitter"]
NEEDED = {"l": 2, "s": 2, "t": 2, "h": 4}


def ask(prompt: str, default: str = "") -> str:
    val = input(f"{prompt} [{default}] : ").strip()
    return val or default


def render(base: np.ndarray, scene: dict, mode: str | None, clicks: list) -> np.ndarray:
    img = base.copy()
    h, w = img.shape[:2]
    for d in scene["counting_lines"]:
        draw_line(img, LineSpec.from_dict(d), (0, 255, 255))
    if scene.get("stop_line"):
        draw_line(img, LineSpec.from_dict(scene["stop_line"]), (0, 0, 255), thickness=3)
    roi = (scene.get("traffic_light") or {}).get("roi")
    if roi:
        cv2.rectangle(img, (int(roi[0] * w), int(roi[1] * h)), (int(roi[2] * w), int(roi[3] * h)), (0, 165, 255), 2)
    hom = scene.get("homography")
    if hom:
        pts = (np.array(hom["image_points"]) * [w, h]).astype(np.int32)
        cv2.polylines(img, [pts], True, (255, 0, 255), 2)
        for p, wp in zip(pts, hom["world_points"]):
            cv2.putText(img, f"({wp[0]:.1f},{wp[1]:.1f})m", tuple(int(v) for v in p), 0, 0.45, (255, 0, 255), 1)
    for p in clicks:
        cv2.circle(img, (int(p[0] * w), int(p[1] * h)), 5, (0, 255, 0), -1)
    y = 20
    status = f"mode: {mode or '-'}  ({len(clicks)}/{NEEDED.get(mode, 0)} clics)   ancrage: {scene['anchor']}"
    for txt in [status] + HELP:
        cv2.putText(img, txt, (10, y), 0, 0.5, (0, 0, 0), 3)
        cv2.putText(img, txt, (10, y), 0, 0.5, (255, 255, 255), 1)
        y += 20
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Vidéo (ou image) de la caméra")
    ap.add_argument("--out", required=True, help="Fichier JSON de scène à créer / modifier")
    ap.add_argument("--frame", type=int, default=0, help="Index de l'image à afficher")
    args = ap.parse_args()

    src = Path(args.video)
    frame = cv2.imread(str(src)) if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} else read_frame(src, args.frame)
    base = resize_max_width(frame, 1280)
    out = Path(args.out)
    if out.exists():
        scene = json.loads(out.read_text(encoding="utf-8"))
        print(f"Scène existante chargée : {out}")
    else:
        scene = {"name": out.stem, "description": "", "anchor": "bottom_center", "counting_lines": [],
                 "stop_line": None, "traffic_light": {"mode": "none"}, "homography": None, "speed_limit_kmh": None}
    history: list[str] = []
    state = {"mode": None, "clicks": []}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and state["mode"]:
            state["clicks"].append((round(x / base.shape[1], 4), round(y / base.shape[0], 4)))

    win = "Calibration de la scene"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print(__doc__)
    while True:
        mode, clicks = state["mode"], state["clicks"]
        if mode and len(clicks) >= NEEDED[mode]:
            cv2.imshow(win, render(base, scene, mode, clicks))
            cv2.waitKey(1)
            if mode == "l":
                d = {"id": ask("Identifiant de la ligne", f"L{len(scene['counting_lines']) + 1}"),
                     "p1": list(clicks[0]), "p2": list(clicks[1])}
                d["pos_name"] = d["neg_name"] = ""
                scene["counting_lines"].append(d)
                cv2.imshow(win, render(base, scene, None, []))
                cv2.waitKey(1)
                d["pos_name"] = ask("Nom du sens de la FLÈCHE (pos)", "entrant")
                d["neg_name"] = ask("Nom du sens opposé (neg)", "sortant")
                history.append("l")
            elif mode == "s":
                d = {"id": "arret", "p1": list(clicks[0]), "p2": list(clicks[1]),
                     "pos_name": "pos", "neg_name": "neg", "violation_direction": "pos"}
                scene["stop_line"] = d
                cv2.imshow(win, render(base, scene, None, []))
                cv2.waitKey(1)
                d["pos_name"] = ask("Nom du sens de la FLÈCHE (pos)", "entrant")
                d["neg_name"] = ask("Nom du sens opposé (neg)", "sortant")
                d["violation_direction"] = ask("Sens interdit au rouge (pos/neg/both)", "pos")
                if scene.get("traffic_light", {}).get("mode", "none") == "none":
                    print("Pensez à définir l'état du feu : touche t (lecture HSV) ou éditez le JSON "
                          "(mode 'cycle' ou 'intervals').")
                history.append("s")
            elif mode == "t":
                (x1, y1), (x2, y2) = clicks[:2]
                tl = scene.get("traffic_light") or {}
                tl.update({"mode": "hsv", "roi": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]})
                scene["traffic_light"] = tl
                history.append("t")
            elif mode == "h":
                width = float(ask("Largeur du rectangle au sol (m) — côté haut-g → haut-d", "3.5"))
                length = float(ask("Longueur du rectangle au sol (m) — côté haut-d → bas-d", "10"))
                scene["homography"] = {"image_points": [list(p) for p in clicks[:4]],
                                       "world_points": [[0, 0], [width, 0], [width, length], [0, length]]}
                history.append("h")
            state["mode"], state["clicks"] = None, []
            continue

        cv2.imshow(win, render(base, scene, state["mode"], state["clicks"]))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("l"), ord("s"), ord("t"), ord("h")):
            state["mode"], state["clicks"] = chr(key), []
        elif key == ord("c"):
            state["clicks"] = []
        elif key == ord("a"):
            scene["anchor"] = "center" if scene["anchor"] == "bottom_center" else "bottom_center"
        elif key == ord("v"):
            val = ask("Limite de vitesse en km/h (vide = aucune)", "")
            scene["speed_limit_kmh"] = float(val) if val else None
        elif key == ord("u") and history:
            last = history.pop()
            if last == "l":
                scene["counting_lines"].pop()
            elif last == "s":
                scene["stop_line"] = None
            elif last == "t":
                scene["traffic_light"] = {"mode": "none"}
            elif last == "h":
                scene["homography"] = None
        elif key == ord("w"):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Scène enregistrée : {out}")
        elif key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

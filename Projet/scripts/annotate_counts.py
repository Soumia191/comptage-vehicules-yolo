"""Annotation manuelle de la vérité terrain (comptages et infractions) en regardant la vidéo.

    python scripts/annotate_counts.py --video data/videos/carrefour_01.mp4 \
        --scene config/scenes/carrefour.json --out annotations/gt_counts.csv \
        --violations-out annotations/gt_violations.csv

Quand un véhicule franchit une ligne, appuyez sur le chiffre correspondant (ligne + sens,
voir la légende). La classe courante est choisie avec c / m / b / p.

    espace  lecture / pause          d / f  +1 / +10 images     a / s  -1 / -10 images
    + / -   vitesse de lecture       1..9   franchissement      c m b p  voiture moto bus camion
    v       infraction feu rouge     u      annuler la dernière annotation
    w       enregistrer              q      enregistrer et quitter

Conseil (étude de conception) : deux annotateurs indépendants, puis résolution des désaccords.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import pandas as pd

from vehicle_counter.config import SceneConfig
from vehicle_counter.video_io import resize_max_width, video_info
from vehicle_counter.visualization import ascii_text, draw_line

CLASSES = {ord("c"): "voiture", ord("m"): "moto", ord("b"): "bus", ord("p"): "camion"}
COUNT_COLS = ["video", "line_id", "direction", "class_name", "timestamp_s"]
VIOL_COLS = ["video", "type", "timestamp_s"]


def load_existing(path: Path | None, cols: list[str]) -> pd.DataFrame:
    if path and path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=cols)


def next_index(df: pd.DataFrame) -> int:
    return int(df.index.max()) + 1 if len(df) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True, help="CSV des comptages (complété s'il existe)")
    ap.add_argument("--violations-out", help="CSV des infractions (optionnel)")
    args = ap.parse_args()

    video = Path(args.video)
    name = video.stem
    scene = SceneConfig.load(args.scene)
    info = video_info(video)
    fps, n_frames = info["fps"], info["frames"]
    keymap: dict[int, tuple[str, str]] = {}
    k = 1
    for line in scene.counting_lines:
        for direction in (line.pos_name, line.neg_name):
            if k <= 9:
                keymap[ord(str(k))] = (line.id, direction)
                k += 1

    out, vout = Path(args.out), Path(args.violations_out) if args.violations_out else None
    counts = load_existing(out, COUNT_COLS)
    viols = load_existing(vout, VIOL_COLS)
    added: list[tuple[str, int]] = []  # ("count"|"viol", index) pour annuler

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        counts.sort_values(["video", "timestamp_s"]).to_csv(out, index=False)
        if vout is not None:
            viols.sort_values(["video", "timestamp_s"]).to_csv(vout, index=False)
        print(f"Enregistré : {len(counts[counts.video == name])} franchissements pour {name}")

    cap = cv2.VideoCapture(str(video))
    idx, playing, delay, cls = 0, False, int(1000 / fps), "voiture"
    ok, frame = cap.read()
    if not ok:
        print("Vidéo illisible", file=sys.stderr)
        return 1

    def seek(i: int):
        nonlocal idx, frame
        idx = max(0, min(n_frames - 1, i))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok2, fr = cap.read()
        if ok2:
            frame = fr

    print(__doc__)
    win = "Annotation verite terrain"
    while True:
        img = frame.copy()
        for line in scene.counting_lines:
            draw_line(img, line, (0, 255, 255))
        if scene.stop_line is not None:
            draw_line(img, scene.stop_line, (0, 0, 255), thickness=3)
        img = resize_max_width(img, 1280)
        t = idx / fps
        mine = counts[counts.video == name]
        txt = [f"{name}  image {idx}/{n_frames}  t={t:.2f}s  {'LECTURE' if playing else 'PAUSE'}  classe: {cls}",
               "  ".join(f"{chr(key)}={lab}:{d}" for key, (lab, d) in keymap.items()),
               f"annotes: {len(mine)}  infractions: {len(viols[viols.video == name])}"]
        for r in mine.tail(3).itertuples():
            txt.append(f"  {r.timestamp_s:.2f}s {r.line_id} {r.direction} {r.class_name}")
        y = 20
        for s in txt:
            s = ascii_text(s)
            cv2.putText(img, s, (10, y), 0, 0.5, (0, 0, 0), 3)
            cv2.putText(img, s, (10, y), 0, 0.5, (255, 255, 255), 1)
            y += 20
        cv2.imshow(win, img)
        key = cv2.waitKey(delay if playing else 30) & 0xFF

        if playing:
            ok, fr = cap.read()
            if ok:
                frame, idx = fr, idx + 1
            else:
                playing = False
        if key == 255:
            continue
        if key == ord(" "):
            playing = not playing
        elif key == ord("d"):
            seek(idx + 1)
        elif key == ord("f"):
            seek(idx + 10)
        elif key == ord("a"):
            seek(idx - 1)
        elif key == ord("s"):
            seek(idx - 10)
        elif key in (ord("+"), ord("=")):
            delay = max(1, delay // 2)
        elif key == ord("-"):
            delay = min(1000, delay * 2)
        elif key in CLASSES:
            cls = CLASSES[key]
        elif key in keymap:
            line_id, direction = keymap[key]
            counts.loc[next_index(counts)] = [name, line_id, direction, cls, round(t, 2)]
            added.append(("count", counts.index[-1]))
            print(f"+ {t:.2f}s {line_id} {direction} {cls}")
        elif key == ord("v"):
            viols.loc[next_index(viols)] = [name, "feu_rouge", round(t, 2)]
            added.append(("viol", viols.index[-1]))
            print(f"+ infraction feu rouge à {t:.2f}s")
        elif key == ord("u") and added:
            kind, i = added.pop()
            if kind == "count":
                counts = counts.drop(index=i)
            else:
                viols = viols.drop(index=i)
            print("Dernière annotation annulée")
        elif key == ord("w"):
            save()
        elif key in (ord("q"), 27):
            save()
            break
        if added and len(added) % 10 == 0 and key in keymap:
            save()  # sauvegarde automatique toutes les 10 annotations
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

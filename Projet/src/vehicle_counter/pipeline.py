"""Boucle principale : vidéo → suivi → comptage, vitesse, feu, infractions → fichiers de sortie.

Sorties dans ``out_dir`` :
* ``events.csv``        un franchissement de ligne par ligne (mode sans ligne : un véhicule par ligne) ;
* ``counts_15min.csv``  comptages agrégés par tranche, ligne, sens et classe ;
* ``violations.csv``    alertes (feu rouge, vitesse) avec le chemin du clip ;
* ``clips/*.mp4``       clips des alertes (2 s avant / 2 s après) ;
* ``annotated.mp4``     vidéo annotée (optionnelle) ;
* ``run_meta.json``     paramètres, durée, images/s de traitement.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from .aggregation import EVENT_COLUMNS, VIOLATION_COLUMNS, aggregate_counts
from .baseline import BackgroundSubtractionTracker
from .config import SceneConfig
from .counter import counting_mode, make_counter
from .geometry import anchor_point
from .objects import VehicleTracker
from .speed import make_speed_estimator, speed_mode
from .traffic_light import LightState, TrafficLightMonitor
from .video_io import open_writer, resize_max_width, video_info
from .violations import ClipRecorder, RedLightDetector, SpeedingDetector
from .visualization import draw_frame


@dataclass
class RunResult:
    out_dir: Path
    events: pd.DataFrame
    violations: pd.DataFrame
    counts: pd.DataFrame
    meta: dict


def build_tracker(method: str, cfg: dict, width: int, height: int, stride: int = 1) -> VehicleTracker:
    if method == "baseline":
        b = dict(cfg["baseline"])
        # paramètres exprimés en images de la vidéo : on les ramène aux images réellement analysées
        b["warmup_frames"] = max(1, int(b["warmup_frames"]) // stride)
        b["history"] = max(10, int(b["history"]) // stride)
        return BackgroundSubtractionTracker(width, height, **b)
    if method == "yolo":
        from .detector import YoloTracker

        m = cfg["model"]
        return YoloTracker(weights=m["weights"], classes=cfg["classes"], conf=m["conf"], iou=m["iou"],
                           imgsz=m["imgsz"], device=m.get("device"), tracker=m["tracker"],
                           detect_persons=bool(cfg["privacy"].get("blur_persons")))
    raise ValueError(f"Méthode inconnue : {method} (attendu : yolo | baseline)")


def run_video(video_path: str | Path, scene: SceneConfig, cfg: dict, out_dir: str | Path,
              method: str = "yolo", max_frames: int | None = None, show: bool = False,
              save_video: bool | None = None, start_datetime: str | None = None, stride: int = 1,
              progress_cb: Callable[[int, int], None] | None = None) -> RunResult:
    """``stride`` = traiter 1 image sur N (accélère sur CPU ; les horodatages restent exacts)."""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = video_info(video_path, cfg["output"]["fallback_fps"])
    fps, w, h = info["fps"], info["width"], info["height"]
    stride = max(1, int(stride))
    proc_fps = fps / stride
    total = info["frames"] if not max_frames else min(info["frames"] or max_frames, max_frames)
    video_name = video_path.stem
    save_video = cfg["output"]["save_video"] if save_video is None else save_video

    tracker = build_tracker(method, cfg, w, h, stride)
    ccfg = cfg["counting"]
    mode = counting_mode(scene, ccfg)
    counter = make_counter(scene, ccfg, w, h, video_name=video_name, mode=mode)
    # en mode sans ligne, les lignes de la scène ne sont pas utilisées : on ne les dessine pas
    draw_scene = replace(scene, counting_lines=[]) if mode == "tracks" else scene
    speed = make_speed_estimator(scene, cfg, w, h)
    light = TrafficLightMonitor(scene.traffic_light, w, h)

    vcfg = cfg["violations"]
    red_cfg = vcfg["red_light"]
    redlight = None
    if red_cfg.get("enabled") and scene.stop_line is not None and light.enabled:
        redlight = RedLightDetector(scene.stop_line, w, h, anchor=scene.anchor, grace_s=red_cfg["grace_s"],
                                    min_track_hits=ccfg["min_track_hits"], video_name=video_name,
                                    heading_window_s=red_cfg.get("heading_window_s", 0.6),
                                    min_normal_ratio=red_cfg.get("min_normal_ratio", 0.35))
    speeding = None
    if vcfg["speeding"].get("enabled") and scene.speed_limit_kmh and speed.enabled and not speed.approximate:
        speeding = SpeedingDetector(scene.speed_limit_kmh, vcfg["speeding"]["min_speed_samples"], video_name)
    clips = ClipRecorder(out_dir / "clips", proc_fps, red_cfg["clip_pre_s"], red_cfg["clip_post_s"],
                         max_width=min(960, cfg["output"]["video_max_width"]))

    writer = None
    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    n_processed = 0
    flagged_until: dict[int, float] = {}
    last_seen: dict[int, float] = {}
    violations = []
    blur = bool(cfg["privacy"].get("blur_persons"))
    t_start = time.perf_counter()
    try:
        while True:
            if max_frames and frame_idx >= max_frames:
                break
            if frame_idx % stride:
                if not cap.grab():
                    break
                frame_idx += 1
                if progress_cb:
                    progress_cb(frame_idx, total)
                continue
            ok, frame = cap.read()
            if not ok:
                break
            n_processed += 1
            t = frame_idx / fps
            objects, persons = tracker.update(frame)

            for obj in objects:
                speed.update(obj.track_id, anchor_point(obj.bbox, scene.anchor), t, box=obj.bbox,
                             class_name=obj.class_name)
                last_seen[obj.track_id] = t
            counter.update(objects, frame_idx, t, speed_of=speed.get)
            state = light.update(frame, t)
            red_elapsed = light.elapsed_in_state(t) if state == LightState.RED else 0.0

            new_viol = []
            if redlight:
                new_viol += redlight.update(objects, frame_idx, t, state, red_elapsed,
                                            class_of=counter.track_class, speed_of=speed.get)
            if speeding:
                new_viol += speeding.update(objects, frame_idx, t, class_of=counter.track_class,
                                            speed_of=speed.get, samples_of=speed.samples)
            for v in new_viol:
                flagged_until[v.track_id] = t + 2.0

            flagged = {tid for tid, until in flagged_until.items() if until >= t}
            annotated = draw_frame(frame, draw_scene, objects, counter.track_class, speed.get,
                                   counter.totals_by_line(), counter.totals_by_class(),
                                   light_state=state if light.enabled else None, light_roi_px=light.roi_px,
                                   flagged_ids=flagged, persons=persons, blur_persons=blur, t=t,
                                   method=tracker.name, approx_speed=speed.approximate)
            for v in new_viol:
                v.clip_path = clips.trigger(f"{v.type}_{video_name}_f{frame_idx:06d}_id{v.track_id}")
                violations.append(v)
            clips.push(annotated)

            if save_video:
                out_frame = resize_max_width(annotated, cfg["output"]["video_max_width"])
                if writer is None:
                    writer = open_writer(out_dir / "annotated.mp4", proc_fps,
                                         (out_frame.shape[1], out_frame.shape[0]))
                writer.write(out_frame)
            if show:
                cv2.imshow("Comptage de vehicules (q pour quitter)", resize_max_width(annotated, 1280))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if n_processed % 250 == 0:  # ménage des pistes disparues
                speed.forget({tid for tid, ts in last_seen.items() if t - ts <= ccfg["forget_after_s"]})
            frame_idx += 1
            if progress_cb:
                progress_cb(frame_idx, total)
    finally:
        cap.release()
        clips.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    events_df = pd.DataFrame([e.to_row() for e in counter.events], columns=EVENT_COLUMNS)
    viol_df = pd.DataFrame([v.to_row() for v in violations], columns=VIOLATION_COLUMNS)
    counts_df = aggregate_counts(events_df, cfg["aggregation"]["interval_s"], start_datetime)
    events_df.to_csv(out_dir / "events.csv", index=False)
    viol_df.to_csv(out_dir / "violations.csv", index=False)
    counts_df.to_csv(out_dir / "counts_15min.csv", index=False)

    meta = {
        "video": str(video_path),
        "video_name": video_name,
        "method": method,
        "tracker": tracker.name,
        "scene": scene.to_dict(),
        "video_info": info,
        "stride": stride,
        "frames_processed": frame_idx,          # images de la vidéo couvertes
        "frames_inferred": n_processed,         # images réellement analysées (= couvertes / stride)
        "processing_s": round(elapsed, 2),
        # débit effectif : images de vidéo traitées par seconde de calcul (critère temps réel)
        "processing_fps": round(frame_idx / elapsed, 2) if elapsed > 0 else None,
        "inference_fps": round(n_processed / elapsed, 2) if elapsed > 0 else None,
        "realtime_factor": round((frame_idx / elapsed) / fps, 2) if elapsed > 0 else None,
        "n_events": len(events_df),
        "n_violations": len(viol_df),
        "counting_mode": mode,
        "speed_mode": speed_mode(speed),
        "duplicates_suppressed": counter.suppressed_duplicates,
        "tracks_relinked": getattr(counter, "relinked", 0),
        "alerts_rejected_heading": redlight.rejected_heading if redlight else 0,
        "start_datetime": start_datetime,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {k: cfg[k] for k in ("model", "counting", "speed", "aggregation", "violations", "baseline")},
    }
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    return RunResult(out_dir=out_dir, events=events_df, violations=viol_df, counts=counts_df, meta=meta)

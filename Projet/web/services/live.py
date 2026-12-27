"""Comptage en direct : webcam du PC, caméra IP (RTSP/HTTP) ou vidéo de démonstration rejouée comme une caméra.

Le moteur réutilise les briques du pipeline (détecteur + ByteTrack, LineCounter ou comptage sans ligne, SpeedEstimator, draw_frame)
dans une boucle temps réel : chaque image annotée est encodée en JPEG et diffusée au navigateur en MJPEG ;
les compteurs sont lus par la page toutes les secondes. Une seule caméra tourne à la fois.

En direct, on ne fait que compter et estimer la vitesse (exacte si la scène est calibrée, sinon approximative
quand l'angle s'y prête) : les alertes de feu rouge,
qui demandent un clip et une scène complète, restent du ressort des analyses de vidéos enregistrées.
"""
from __future__ import annotations

import copy
import json
import logging
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

log = logging.getLogger(__name__)

MAX_WIDTH = 960                 # largeur de traitement : bon compromis vitesse / précision en direct
JPEG_QUALITY = 78
WEBCAM_MAX_INDEX = 9
URL_SCHEMES = {"rtsp", "rtsps", "http", "https"}


# ----------------------------------------------------------------------------- sources
@dataclass(frozen=True)
class LiveSource:
    kind: str          # webcam | demo | url
    value: str         # index de la webcam, chemin de la vidéo ou adresse du flux
    label: str

    @property
    def token(self) -> str:
        return f"{self.kind}:{self.value if self.kind != 'demo' else Path(self.value).name}"


def parse_source(raw: str, demo_videos: list[Path], allow_url: bool) -> LiveSource:
    """Lit « webcam:0 », « demo:demo_parking.mp4 » ou « url:rtsp://… » ; lève ValueError sinon."""
    kind, _, value = (raw or "").partition(":")
    value = value.strip()
    if kind == "webcam":
        if not value.isdigit() or not 0 <= int(value) <= WEBCAM_MAX_INDEX:
            raise ValueError("Numéro de webcam invalide (0 à 9).")
        return LiveSource("webcam", value, "Webcam" if value == "0" else f"Webcam {value}")
    if kind == "demo":
        match = next((p for p in demo_videos if p.name == value), None)
        if match is None:
            raise ValueError("Vidéo de démonstration introuvable.")
        return LiveSource("demo", str(match), match.name)
    if kind == "url":
        if not allow_url:
            raise PermissionError("Les caméras IP sont réservées aux administrateurs.")
        parsed = urlparse(value)
        if parsed.scheme.lower() not in URL_SCHEMES or not parsed.netloc:
            raise ValueError("Adresse de caméra invalide : rtsp://, http:// ou https:// attendu.")
        shown = f"{parsed.scheme}://{parsed.hostname or ''}{':' + str(parsed.port) if parsed.port else ''}"
        return LiveSource("url", value, f"Caméra IP {shown}")
    raise ValueError("Source inconnue.")


def open_capture(src: LiveSource) -> cv2.VideoCapture:
    if src.kind == "webcam":
        idx = int(src.value)
        cap = None
        if platform.system() == "Windows":          # DirectShow ouvre la webcam bien plus vite que MSMF
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = None
        cap = cap or cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(src.value)


def read_first_frame(cap: cv2.VideoCapture, attempts: int = 40) -> np.ndarray | None:
    """Les webcams renvoient souvent des images vides ou noires au démarrage : on insiste un peu."""
    frame = None
    for _ in range(attempts):
        ok, img = cap.read()
        if ok and img is not None and img.size:
            frame = img
            if float(img.mean()) > 8:                 # image non noire : la caméra a fini de s'ajuster
                break
        else:
            time.sleep(0.03)
    return frame


def fit_width(frame: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    if frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    return cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def snapshot(src: LiveSource) -> bytes:
    """Une image de la source, pour placer la ligne de comptage avant de démarrer."""
    cap = open_capture(src)
    try:
        if not cap.isOpened():
            raise RuntimeError(_open_error(src))
        if src.kind == "demo":                            # une image du début de la vidéo, pas la toute première
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if n > 30:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(n // 10, 150))
        frame = read_first_frame(cap, attempts=8 if src.kind == "demo" else 40)
    finally:
        cap.release()
    if frame is None:
        raise RuntimeError("La source n'a renvoyé aucune image.")
    ok, buf = cv2.imencode(".jpg", fit_width(frame), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def _open_error(src: LiveSource) -> str:
    if src.kind == "webcam":
        return (f"Impossible d'ouvrir la webcam {src.value}. Vérifiez qu'elle est branchée et qu'aucune "
                "autre application (Teams, Zoom, appareil photo) ne l'utilise.")
    if src.kind == "url":
        return "Impossible de joindre la caméra IP : vérifiez l'adresse, le réseau et l'identifiant."
    return "Impossible de lire la vidéo."


class LatestFrameReader:
    """Lit la caméra en continu et ne garde que la dernière image : pas de retard qui s'accumule
    quand le traitement est plus lent que la caméra."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._frame = None
        self._seq = 0
        self._failures = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="trafficvision-camera-reader", daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            with self._cond:
                if ok and frame is not None:
                    self._frame, self._seq, self._failures = frame, self._seq + 1, 0
                else:
                    self._failures += 1
                self._cond.notify_all()
            if not ok:
                time.sleep(0.05)

    def next(self, last_seq: int, timeout: float = 5.0):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self._failures > 60 or self._stop.is_set(),
                                timeout=timeout)
            if self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)


# ----------------------------------------------------------------------------- moteur
class LiveEngine:
    def __init__(self) -> None:
        self.app = None
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._jpeg: bytes | None = None
        self._frame_no = 0
        self._state: dict = {"running": False}

    def init_app(self, app) -> None:
        self.app = app
        app.extensions["live_engine"] = self

    # --- état
    @property
    def running(self) -> bool:
        return bool(self._state.get("running"))

    def status(self) -> dict:
        with self._lock:
            st = copy.deepcopy(self._state)
        if st.get("running") and st.get("started"):
            st["elapsed_s"] = round(time.time() - st["started"], 1)
        st.pop("started", None)
        return st

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg

    # --- démarrage / arrêt
    def start(self, *, session_id: int, user_id: int, user_name: str, source: LiveSource, scene_dict: dict,
              cfg: dict, method: str = "yolo", realtime: bool = True, max_frames: int | None = None,
              out_dir: Path) -> None:
        with self._lock:
            if self._state.get("running"):
                raise RuntimeError("Une caméra est déjà en cours d'analyse.")
            self._stop.clear()
            self._jpeg = None
            self._state = {
                "running": True, "phase": "ouverture", "session_id": session_id, "user_id": user_id,
                "user_name": user_name, "source": source.label, "source_kind": source.kind,
                "scene": scene_dict.get("name", "scène"), "started": time.time(), "frames": 0, "fps": 0.0,
                "total": 0, "by_line": [], "by_class": {}, "recent": [], "error": None, "speed_mode": None,
            }
        self._thread = threading.Thread(
            target=self._run, name="trafficvision-live", daemon=True,
            args=(session_id, source, scene_dict, cfg, method, realtime, max_frames, Path(out_dir)))
        self._thread.start()

    def stop(self, wait: bool = True, timeout: float = 20.0) -> None:
        self._stop.set()
        t = self._thread
        if wait and t is not None and t.is_alive():
            t.join(timeout=timeout)

    def wait(self, timeout: float | None = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)

    # --- flux MJPEG
    def mjpeg(self):
        last = -1
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._frame_no != last or not self.running, timeout=2.0)
                if self._frame_no == last:
                    if not self.running:
                        return
                    continue
                last, jpg = self._frame_no, self._jpeg
            if jpg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                       + b"\r\n\r\n" + jpg + b"\r\n")

    # --- boucle
    def _set(self, **kw):
        with self._lock:
            self._state.update(kw)

    def _run(self, session_id, source, scene_dict, cfg, method, realtime, max_frames, out_dir):
        from vehicle_counter.aggregation import EVENT_COLUMNS, aggregate_counts
        from vehicle_counter.config import SceneConfig
        from vehicle_counter.counter import make_counter
        from vehicle_counter.geometry import anchor_point
        from vehicle_counter.pipeline import build_tracker
        from vehicle_counter.speed import make_speed_estimator, speed_mode
        from vehicle_counter.visualization import draw_frame

        import pandas as pd

        cap = None
        reader = None
        counter = None
        n_frames = 0
        error = None
        t_wall0 = time.perf_counter()
        t_live0 = None
        started_at = datetime.now()
        try:
            scene = SceneConfig.from_dict(scene_dict)
            cap = open_capture(source)
            if not cap.isOpened():
                raise RuntimeError(_open_error(source))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
            if src_fps > 120:
                src_fps = 25.0
            frame = read_first_frame(cap)
            if frame is None:
                raise RuntimeError("La source n'a renvoyé aucune image.")
            frame = fit_width(frame)
            h, w = frame.shape[:2]
            self._set(phase="chargement du modèle", width=w, height=h)
            tracker = build_tracker(method, cfg, w, h)
            ccfg = cfg["counting"]
            name = "camera" if source.kind != "demo" else Path(source.value).stem
            counter = make_counter(scene, ccfg, w, h, video_name=name)
            speed = make_speed_estimator(scene, cfg, w, h)
            self._set(speed_mode=speed_mode(speed))
            blur = bool(cfg["privacy"].get("blur_persons"))
            if source.kind != "demo":
                reader = LatestFrameReader(cap)
            last_seq = 0
            frame_idx = 0                                   # numéro de l'image dans la source
            last_seen: dict[int, float] = {}
            fps_ema = None
            t_prev = time.perf_counter()
            t_play0 = time.perf_counter()
            n_events_seen = 0
            self._set(phase="en direct")
            t_live0 = time.perf_counter()
            while not self._stop.is_set():
                if max_frames and n_frames >= max_frames:
                    break
                # 1. image suivante
                if n_frames > 0:
                    if source.kind == "demo":
                        if realtime:                        # rythme réel : on saute des images si on est en retard
                            target = int((time.perf_counter() - t_play0) * src_fps)
                            if target <= frame_idx:
                                time.sleep(max(0.0, (frame_idx + 1) / src_fps - (time.perf_counter() - t_play0)))
                                target = frame_idx + 1
                            while frame_idx + 1 < target:
                                if not cap.grab():
                                    break
                                frame_idx += 1
                        ok, frame = cap.read()
                        if not ok:
                            break                           # fin de la vidéo
                        frame_idx += 1
                    else:
                        frame, seq = reader.next(last_seq)
                        if frame is None:
                            raise RuntimeError("La caméra ne renvoie plus d'image.")
                        last_seq = seq
                        frame_idx += 1
                    frame = fit_width(frame)
                    if frame.shape[:2] != (h, w):
                        frame = cv2.resize(frame, (w, h))
                t = frame_idx / src_fps if source.kind == "demo" else time.perf_counter() - t_wall0
                # 2. détection, suivi, comptage
                objects, persons = tracker.update(frame)
                for obj in objects:
                    speed.update(obj.track_id, anchor_point(obj.bbox, scene.anchor), t, box=obj.bbox,
                                 class_name=obj.class_name)
                    last_seen[obj.track_id] = t
                counter.update(objects, frame_idx, t, speed_of=speed.get)
                annotated = draw_frame(frame, scene, objects, counter.track_class, speed.get,
                                       counter.totals_by_line(), counter.totals_by_class(), persons=persons,
                                       blur_persons=blur, t=t, method=tracker.name,
                                       approx_speed=speed.approximate)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok:
                    with self._cond:
                        self._jpeg = buf.tobytes()
                        self._frame_no += 1
                        self._cond.notify_all()
                n_frames += 1
                # 3. compteurs pour la page
                now_t = time.perf_counter()
                inst = 1.0 / max(1e-3, now_t - t_prev)
                t_prev = now_t
                fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
                new = counter.events[n_events_seen:]
                n_events_seen = len(counter.events)
                with self._lock:
                    st = self._state
                    st["frames"] = n_frames
                    st["fps"] = round(fps_ema, 1)
                    st["total"] = len(counter.events)
                    st["by_line"] = [{"line": l, "direction": d, "count": c}
                                     for (l, d), c in sorted(counter.totals_by_line().items())]
                    st["by_class"] = dict(sorted(counter.totals_by_class().items(), key=lambda kv: -kv[1]))
                    for ev in new:
                        st["recent"].insert(0, {
                            "heure": (started_at.timestamp() + ev.timestamp_s if source.kind != "demo"
                                      else None),
                            "t": round(ev.timestamp_s, 1), "classe": ev.class_name, "ligne": ev.line_id,
                            "sens": ev.direction,
                            "vitesse": None if ev.speed_kmh is None else round(ev.speed_kmh)})
                    del st["recent"][15:]
                if n_frames % 250 == 0:
                    speed.forget({tid for tid, ts in last_seen.items() if t - ts <= ccfg["forget_after_s"]})
        except RuntimeError as e:                           # source absente ou coupée : message pour l'utilisateur
            log.warning("Caméra en direct : %s", e)
            error = str(e)
        except Exception as e:
            log.exception("Caméra en direct : erreur")
            error = str(e) or e.__class__.__name__
        finally:
            if reader is not None:
                reader.close()
            if cap is not None:
                cap.release()
            elapsed = time.perf_counter() - (t_live0 or t_wall0)
            events_df = pd.DataFrame([e.to_row() for e in (counter.events if counter else [])],
                                     columns=EVENT_COLUMNS)
            counts = {
                "par_sens": [{"ligne": l, "sens": d, "nombre": c}
                             for (l, d), c in sorted((counter.totals_by_line() if counter else {}).items())],
                "par_classe": dict(sorted((counter.totals_by_class() if counter else {}).items(),
                                          key=lambda kv: -kv[1])),
            }
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                events_df.to_csv(out_dir / "events.csv", index=False)
                meta = {                                     # fiche lue par l'assistant IA (RAG)
                    "video_name": source.label, "method": method, "tracker": f"{method} (direct)",
                    "scene": scene_dict, "source_kind": source.kind,
                    "video_info": {"duration_s": round(elapsed, 1),
                                   "fps": round(n_frames / elapsed, 1) if elapsed > 0 else None,
                                   "frames": n_frames},
                    "processing_fps": round(n_frames / elapsed, 1) if elapsed > 0 else None,
                    "speed_mode": self._state.get("speed_mode"),
                    "created_at": started_at.isoformat(timespec="seconds"), "error": error,
                    "config": {"model": {k: cfg["model"].get(k) for k in ("weights", "imgsz", "conf", "tracker")}},
                }
                (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                                                  default=str), encoding="utf-8")
                aggregate_counts(events_df, cfg["aggregation"]["interval_s"],
                                 started_at.isoformat(timespec="seconds") if source.kind != "demo" else None
                                 ).to_csv(out_dir / "counts_15min.csv", index=False)
            except Exception:
                log.exception("Caméra en direct : écriture des résultats")
            self._finish_session(session_id, n_frames, elapsed, len(events_df), counts, error, str(out_dir))
            with self._lock:
                self._state.update(running=False, phase="erreur" if error else "terminee", error=error)
            with self._cond:
                self._cond.notify_all()

    def _finish_session(self, session_id, n_frames, elapsed, n_events, counts, error, out_dir):
        from ..extensions import db
        from ..models import LiveSession, log_activity, now

        if self.app is None:
            return
        with self.app.app_context():
            try:
                s = db.session.get(LiveSession, session_id)
                if s is not None:
                    s.ended_at = now()
                    s.frames = n_frames
                    s.avg_fps = round(n_frames / elapsed, 1) if elapsed > 0 and n_frames else None
                    s.n_events = n_events
                    s.counts_json = json.dumps(counts, ensure_ascii=False)
                    s.status = "erreur" if error else "terminee"
                    s.error_message = error
                    s.out_dir = out_dir
                    log_activity(s.owner, "camera_arretee",
                                 f"Session #{s.id} : {n_events} véhicule(s) en {int(elapsed)} s"
                                 + (f" — erreur : {error}" if error else ""))
                    db.session.commit()
            finally:
                db.session.remove()


engine = LiveEngine()


def build_live_config(base_cfg: dict, weights: str | None, include_persons: bool) -> dict:
    cfg = copy.deepcopy(base_cfg)
    if weights:
        cfg["model"]["weights"] = weights
    if include_persons:
        # essai devant la webcam : les personnes sont comptées comme une classe (et donc pas floutées)
        cfg["classes"] = {0: "personne", **{int(k): v for k, v in cfg["classes"].items()}}
        cfg["privacy"]["blur_persons"] = False
    return cfg


def drawn_line_scene(p1: tuple[float, float], p2: tuple[float, float], top_view: bool = False) -> dict:
    """Scène d'une seule ligne tracée sur l'image (coordonnées relatives 0–1)."""
    for v in (*p1, *p2):
        if not 0.0 <= v <= 1.0:
            raise ValueError("La ligne doit rester dans l'image.")
    if float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) < 0.03:
        raise ValueError("La ligne est trop courte : cliquez deux points éloignés.")
    return {"name": "Ligne tracée sur l'image", "anchor": "center" if top_view else "bottom_center",
            "counting_lines": [{"id": "L1", "p1": [round(p1[0], 4), round(p1[1], 4)],
                                "p2": [round(p2[0], 4), round(p2[1], 4)],
                                "pos_name": "sens 1", "neg_name": "sens 2"}]}


def no_line_scene(top_view: bool = False) -> dict:
    """Comptage sans ligne : chaque véhicule suivi et en mouvement est compté une fois (toute l'image)."""
    return {"name": "Sans ligne (toute l'image)", "anchor": "center" if top_view else "bottom_center",
            "counting_lines": []}


def scene_for_live(json_path: str) -> dict:
    """Scène existante sans ligne d'arrêt ni feu : en direct, on compte (et on mesure la vitesse si calibrée)."""
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    return {k: v for k, v in d.items() if k in ("name", "description", "anchor", "counting_lines", "homography")}

"""Exécution des analyses vidéo en arrière-plan et import des résultats dans la base.

Une seule analyse tourne à la fois (file d'attente) : sur un processeur, en lancer plusieurs en
parallèle ralentirait tout le monde. La page de l'analyse affiche la progression en direct.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ..extensions import db
from ..models import Alert, Analysis, AnalysisStatus, VehicleCount, log_activity, now
from .calibration import homography_spec, load_video_calibration

log = logging.getLogger(__name__)


class AnalysisRunner:
    def __init__(self) -> None:
        self.app = None
        self._queue: queue.Queue[int] = queue.Queue()
        self._thread: threading.Thread | None = None

    def init_app(self, app) -> None:
        self.app = app
        app.extensions["analysis_runner"] = self
        if not app.config.get("START_WORKER", True):
            return
        with app.app_context():
            # analyses coupées par un arrêt du serveur : signalées, puis les analyses en attente reprennent
            for a in Analysis.query.filter_by(status=AnalysisStatus.RUNNING).all():
                a.status = AnalysisStatus.FAILED
                a.error_message = "Analyse interrompue par l'arrêt du serveur. Relancez-la."
                a.finished_at = now()
            db.session.commit()
            pending = [a.id for a in Analysis.query.filter_by(status=AnalysisStatus.PENDING)
                       .order_by(Analysis.created_at).all()]
        for aid in pending:
            self._queue.put(aid)
        self._thread = threading.Thread(target=self._loop, name="trafficvision-worker", daemon=True)
        self._thread.start()

    def submit(self, analysis_id: int) -> None:
        self._queue.put(analysis_id)

    def queue_position(self) -> int:
        return self._queue.qsize()

    def _loop(self) -> None:
        while True:
            aid = self._queue.get()
            with self.app.app_context():
                try:
                    run_analysis(aid)
                except Exception:                      # ne jamais arrêter le worker
                    log.exception("Analyse %s : erreur inattendue", aid)
                finally:
                    db.session.remove()


runner = AnalysisRunner()


def _resolve_weights(weights: str, root: Path) -> str:
    """Un fichier .pt présent à la racine du projet est utilisé tel quel (pas de téléchargement)."""
    for cand in (root / weights, root / "models" / weights):
        if cand.exists():
            return str(cand)
    return weights


def run_analysis(analysis_id: int, run_video=None) -> None:
    """Lance le pipeline sur la vidéo de l'analyse, puis importe les résultats."""
    from flask import current_app

    from vehicle_counter.config import SceneConfig, load_config

    if run_video is None:
        from vehicle_counter.pipeline import run_video
    analysis = db.session.get(Analysis, analysis_id)
    if analysis is None or analysis.status != AnalysisStatus.PENDING:
        return
    analysis.status = AnalysisStatus.RUNNING
    analysis.started_at = now()
    analysis.progress = 0
    db.session.commit()

    root = Path(current_app.config["PIPELINE_CONFIG"]).resolve().parents[1]
    out_dir = Path(current_app.config["RESULTS_DIR"]) / f"analyse_{analysis.id:05d}"
    try:
        cfg = load_config(current_app.config["PIPELINE_CONFIG"])
        if analysis.method == "yolo":
            weights = analysis.weights or analysis.scene.recommended_weights or cfg["model"]["weights"]
            analysis.weights = weights
            cfg["model"]["weights"] = _resolve_weights(weights, root)
        else:
            analysis.weights = None
        scene = SceneConfig.load(analysis.scene.json_path)
        calib = load_video_calibration(analysis.video_id)     # calibration en 4 clics de cette vidéo
        if calib:
            scene = replace(scene, homography=homography_spec(calib))
        analysis.out_dir = str(out_dir)
        db.session.commit()

        state = {"pct": -1, "t": 0.0}

        def progress(done: int, total: int) -> None:
            pct = min(99, int(100 * done / total)) if total else 0
            t = time.monotonic()
            if pct != state["pct"] and (t - state["t"] > 1.0 or pct - state["pct"] >= 5):
                state.update(pct=pct, t=t)
                Analysis.query.filter_by(id=analysis_id).update({"progress": pct})
                db.session.commit()

        res = run_video(analysis.video.stored_path, scene, cfg, out_dir, method=analysis.method,
                        save_video=analysis.save_video, stride=analysis.stride, progress_cb=progress)
        analysis = db.session.get(Analysis, analysis_id)
        import_results(analysis, out_dir, meta=getattr(res, "meta", None))
        prepare_browser_videos(analysis)
        analysis.status = AnalysisStatus.DONE
        analysis.progress = 100
        analysis.finished_at = now()
        log_activity(analysis.owner, "analyse_terminee",
                     f"Analyse #{analysis.id} : {analysis.n_events} véhicule(s), {analysis.n_violations} alerte(s)")
        db.session.commit()
    except Exception as e:                              # l'erreur est montrée à l'utilisateur
        db.session.rollback()
        analysis = db.session.get(Analysis, analysis_id)
        analysis.status = AnalysisStatus.FAILED
        analysis.error_message = f"{type(e).__name__} : {e}"[:2000]
        analysis.finished_at = now()
        log.error("Analyse %s échouée\n%s", analysis_id, traceback.format_exc())
        log_activity(analysis.owner, "analyse_erreur", f"Analyse #{analysis.id} : {analysis.error_message[:200]}")
        db.session.commit()


def import_results(analysis: Analysis, out_dir: str | Path, meta: dict | None = None) -> None:
    """Lit events.csv, violations.csv et run_meta.json et les enregistre en base (remplace l'existant)."""
    out_dir = Path(out_dir)
    VehicleCount.query.filter_by(analysis_id=analysis.id).delete()
    Alert.query.filter_by(analysis_id=analysis.id).delete()
    events = _read_csv(out_dir / "events.csv")
    if not events.empty:
        grouped = events.groupby(["line_id", "direction", "class_name"]).size().reset_index(name="n")
        for r in grouped.itertuples(index=False):
            db.session.add(VehicleCount(analysis_id=analysis.id, line_id=str(r.line_id),
                                        direction=str(r.direction), class_name=str(r.class_name),
                                        count=int(r.n)))
    viols = _read_csv(out_dir / "violations.csv")
    for r in viols.to_dict("records"):
        clip = _local_path(r.get("clip_path"), out_dir)
        db.session.add(Alert(
            analysis_id=analysis.id, type=str(r.get("type", "")),
            timestamp_s=float(r.get("timestamp_s") or 0.0),
            track_id=_int_or_none(r.get("track_id")), class_name=_str_or_none(r.get("class_name")),
            speed_kmh=_float_or_none(r.get("speed_kmh")), clip_path=str(clip) if clip else None,
            note=_str_or_none(r.get("note")) or ""))
    if meta is None and (out_dir / "run_meta.json").exists():
        meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    meta = meta or {}
    analysis.n_events = int(len(events))
    analysis.n_violations = int(len(viols))
    analysis.processing_fps = meta.get("processing_fps")
    info = meta.get("video_info") or {}
    v = analysis.video
    if v is not None and info:
        v.duration_s = round(float(info.get("duration_s") or 0), 1) or v.duration_s
        v.fps = round(float(info.get("fps") or 0), 2) or v.fps
        v.width = info.get("width", v.width)
        v.height = info.get("height", v.height)


def prepare_browser_videos(analysis: Analysis) -> None:
    """Convertit vidéo annotée et clips en H.264 pour la lecture dans le navigateur (si ffmpeg est là)."""
    from vehicle_counter.video_io import to_browser_mp4

    out = Path(analysis.out_dir or "")
    if (out / "annotated.mp4").exists():
        to_browser_mp4(out / "annotated.mp4")
    for alert in analysis.alerts:
        if alert.clip_path and Path(alert.clip_path).exists():
            to_browser_mp4(alert.clip_path)


def browser_version(path: str | Path | None) -> Path | None:
    """Version H.264 d'une vidéo si elle existe, sinon la vidéo d'origine."""
    if not path:
        return None
    p = Path(path)
    h264 = p.with_name(p.stem + "_h264.mp4")
    if h264.exists():
        return h264
    return p if p.exists() else None


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _local_path(value, out_dir: Path) -> Path | None:
    """Chemin d'un clip tel qu'écrit par le pipeline (absolu, relatif, ou chemin Windows)."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip():
        return None
    p = Path(str(value).replace("\\", "/"))
    for cand in (p, out_dir / "clips" / p.name, out_dir / p.name):
        if cand.exists():
            return cand.resolve()
    return out_dir / "clips" / p.name


def _int_or_none(v):
    try:
        return None if pd.isna(v) else int(v)
    except (TypeError, ValueError):
        return None


def _float_or_none(v):
    try:
        return None if pd.isna(v) else round(float(v), 1)
    except (TypeError, ValueError):
        return None


def _str_or_none(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)

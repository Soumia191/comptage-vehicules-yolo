"""Données des graphiques (Chart.js) calculées à partir des fichiers de résultats et de la base."""
from __future__ import annotations

import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import func

from ..extensions import db
from ..models import Alert, AlertStatus, Analysis, AnalysisStatus, User, VehicleCount, now

CLASS_ORDER = ["voiture", "moto", "bus", "camion", "triporteur", "blob"]


def _events(analysis: Analysis) -> pd.DataFrame:
    p = Path(analysis.out_dir or "") / "events.csv"
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _speed_mode(analysis: Analysis) -> str | None:
    """« calibree », « approximative » ou « aucune » (run_meta.json de l'analyse)."""
    mode = None
    if analysis.out_dir:
        try:
            mode = json.loads((Path(analysis.out_dir) / "run_meta.json").read_text(encoding="utf-8")).get("speed_mode")
        except (OSError, ValueError):
            mode = None
    if mode is None:          # analyses antérieures : vitesse calibrée seulement si la scène l'était
        mode = "calibree" if analysis.scene is not None and analysis.scene.has_homography else "aucune"
    return mode


def analysis_charts(analysis: Analysis) -> dict:
    """Classes, sens, chronologie (par tranche de 10 s) et distribution des vitesses d'une analyse."""
    ev = _events(analysis)
    out = {"classes": {"labels": [], "values": []}, "directions": {"labels": [], "values": []},
           "timeline": {"labels": [], "values": []}, "speeds": {"labels": [], "values": []},
           "speed_stats": None, "speed_mode": _speed_mode(analysis)}
    if ev.empty:
        return out
    cls = ev["class_name"].value_counts()
    order = [c for c in CLASS_ORDER if c in cls.index] + [c for c in cls.index if c not in CLASS_ORDER]
    out["classes"] = {"labels": order, "values": [int(cls[c]) for c in order]}
    # mode sans ligne (line_id « image ») : le sens seul ; sinon « sens (ligne) »
    ev["sens"] = ev["direction"].astype(str).where(
        ev["line_id"].astype(str) == "image", ev["direction"].astype(str) + " (" + ev["line_id"].astype(str) + ")")
    d = ev["sens"].value_counts().sort_index()
    out["directions"] = {"labels": list(d.index), "values": [int(x) for x in d.values]}
    step = 10
    duration = float(analysis.video.duration_s or ev["timestamp_s"].max() or 0)
    n_bins = max(1, int(duration // step) + 1)
    bins = Counter((ev["timestamp_s"] // step).astype(int))
    out["timeline"] = {"labels": [f"{i * step}s" for i in range(n_bins)],
                       "values": [int(bins.get(i, 0)) for i in range(n_bins)]}
    sp = pd.to_numeric(ev.get("speed_kmh"), errors="coerce").dropna()
    sp = sp[(sp > 0) & (sp < 250)]
    if not sp.empty:
        edges = list(range(0, int(min(250, sp.max())) + 11, 10))
        hist = pd.cut(sp, bins=edges, right=False).value_counts().sort_index()
        out["speeds"] = {"labels": [f"{int(i.left)}–{int(i.right)}" for i in hist.index],
                         "values": [int(x) for x in hist.values]}
        out["speed_stats"] = {"median": round(float(sp.median()), 1), "p10": round(float(sp.quantile(.1)), 1),
                              "p90": round(float(sp.quantile(.9)), 1), "n": int(len(sp))}
    return out


def counts_table(analysis: Analysis) -> list[dict]:
    rows = (VehicleCount.query.filter_by(analysis_id=analysis.id)
            .order_by(VehicleCount.line_id, VehicleCount.direction, VehicleCount.class_name).all())
    return [{"line": r.line_id, "direction": r.direction, "class_name": r.class_name, "count": r.count}
            for r in rows]


def intervals_table(analysis: Analysis) -> list[dict]:
    p = Path(analysis.out_dir or "") / "counts_15min.csv"
    if not p.exists() or p.stat().st_size == 0:
        return []
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return []
    if df.empty:
        return []
    piv = df.pivot_table(index=["interval_start_s", "line_id", "direction"], columns="class_name",
                         values="count", aggfunc="sum", fill_value=0).reset_index()
    classes = [c for c in piv.columns if c not in ("interval_start_s", "line_id", "direction")]
    rows = []
    for r in piv.to_dict("records"):
        start = int(r["interval_start_s"])
        rows.append({"tranche": f"{start // 60}–{start // 60 + 15} min",
                     "line": r["line_id"], "direction": r["direction"],
                     "classes": {c: int(r[c]) for c in classes}, "total": int(sum(r[c] for c in classes))})
    return rows


def user_overview(user: User) -> dict:
    q = Analysis.query.filter_by(user_id=user.id)
    done = q.filter_by(status=AnalysisStatus.DONE)
    vehicles = (db.session.query(func.coalesce(func.sum(VehicleCount.count), 0))
                .join(Analysis).filter(Analysis.user_id == user.id).scalar())
    pending_alerts = (Alert.query.join(Analysis).filter(Analysis.user_id == user.id,
                                                        Alert.status == AlertStatus.PENDING).count())
    by_class = dict(db.session.query(VehicleCount.class_name, func.sum(VehicleCount.count))
                    .join(Analysis).filter(Analysis.user_id == user.id)
                    .group_by(VehicleCount.class_name).all())
    order = [c for c in CLASS_ORDER if c in by_class] + [c for c in by_class if c not in CLASS_ORDER]
    return {"n_analyses": q.count(), "n_done": done.count(), "vehicles": int(vehicles or 0),
            "pending_alerts": pending_alerts,
            "running": q.filter(Analysis.status.in_([AnalysisStatus.PENDING, AnalysisStatus.RUNNING])).count(),
            "by_class": {"labels": order, "values": [int(by_class[c]) for c in order]}}


def admin_overview() -> dict:
    today = now().date()
    days = [today - timedelta(days=i) for i in range(13, -1, -1)]
    created = Counter(a.created_at.date() for a in
                      Analysis.query.filter(Analysis.created_at >= now() - timedelta(days=14)).all())
    by_class = dict(db.session.query(VehicleCount.class_name, func.sum(VehicleCount.count))
                    .group_by(VehicleCount.class_name).all())
    order = [c for c in CLASS_ORDER if c in by_class] + [c for c in by_class if c not in CLASS_ORDER]
    alert_status = dict(db.session.query(Alert.status, func.count(Alert.id)).group_by(Alert.status).all())
    n_done = Analysis.query.filter_by(status=AnalysisStatus.DONE).count()
    n_failed = Analysis.query.filter_by(status=AnalysisStatus.FAILED).count()
    return {
        "n_users": User.query.count(),
        "n_active": User.query.filter_by(is_active_account=True).count(),
        "n_pending_users": User.query.filter_by(is_active_account=False).count(),
        "n_analyses": Analysis.query.count(),
        "n_running": Analysis.query.filter(Analysis.status.in_([AnalysisStatus.PENDING,
                                                                AnalysisStatus.RUNNING])).count(),
        "success_rate": round(100 * n_done / (n_done + n_failed)) if (n_done + n_failed) else None,
        "vehicles": int(sum(by_class.values()) or 0),
        "pending_alerts": alert_status.get(AlertStatus.PENDING, 0),
        "per_day": {"labels": [d.strftime("%d/%m") for d in days], "values": [created.get(d, 0) for d in days]},
        "by_class": {"labels": order, "values": [int(by_class[c]) for c in order]},
        "alerts": {"labels": [AlertStatus.LABELS[s] for s in (AlertStatus.PENDING, AlertStatus.CONFIRMED,
                                                               AlertStatus.REJECTED)],
                   "values": [alert_status.get(s, 0) for s in (AlertStatus.PENDING, AlertStatus.CONFIRMED,
                                                               AlertStatus.REJECTED)]},
    }

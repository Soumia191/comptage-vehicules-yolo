"""Agrégation des franchissements en comptages par tranche de temps (15 min par défaut)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

EVENT_COLUMNS = ["video", "frame", "timestamp_s", "track_id", "line_id", "direction", "direction_sign",
                 "class_name", "confidence", "speed_kmh"]
VIOLATION_COLUMNS = ["video", "type", "frame", "timestamp_s", "track_id", "class_name", "speed_kmh",
                     "light_state", "red_elapsed_s", "clip_path", "note"]


def aggregate_counts(events: pd.DataFrame, interval_s: float = 900.0,
                     start_datetime: str | None = None) -> pd.DataFrame:
    """Une ligne par (vidéo, tranche, ligne, sens, classe) avec le nombre de véhicules.

    ``start_datetime`` (ISO, ex. "2026-11-20T08:00:00") permet d'afficher l'heure réelle de chaque tranche.
    """
    cols = ["video", "interval_index", "interval_start_s", "line_id", "direction", "class_name", "count"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols + (["interval_start"] if start_datetime else []))
    df = events.copy()
    df["interval_index"] = (df["timestamp_s"] // interval_s).astype(int)
    out = (df.groupby(["video", "interval_index", "line_id", "direction", "class_name"])
             .size().reset_index(name="count"))
    out["interval_start_s"] = out["interval_index"] * interval_s
    out = out[cols]
    if start_datetime:
        t0 = datetime.fromisoformat(start_datetime)
        out["interval_start"] = [(t0 + timedelta(seconds=float(s))).isoformat(timespec="minutes")
                                 for s in out["interval_start_s"]]
    return out.sort_values(["video", "interval_index", "line_id", "direction", "class_name"]).reset_index(drop=True)

"""Évaluation selon la section 5 de l'étude de conception.

Métrique principale : WAPE de comptage par tranche de 15 min
    WAPE = Σ |N̂ − N| / Σ N   (somme sur vidéo × ligne × sens × tranche)
Contrôle : F1 des franchissements appariés à ±tolérance (détecte les erreurs qui se compensent).
Secondaires : précision / rappel des alertes feu rouge, MAE de vitesse, images/s.

Formats attendus (CSV, en-têtes obligatoires) :
    vérité comptage   : video, line_id, direction, class_name, timestamp_s
    vérité infractions: video, type, timestamp_s            (type = feu_rouge | exces_vitesse)
    vérité vitesses   : video, line_id, timestamp_s, speed_kmh
    manifeste         : video, condition, split              (condition = jour | nuit ; split = reglage | test)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------- chargement


def _expand(paths, filename: str) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(p.rglob(filename))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def _video_key(v) -> str:
    return Path(str(v)).stem


def load_predictions(paths, filename: str = "events.csv") -> pd.DataFrame:
    files = _expand(paths, filename)
    if not files:
        raise FileNotFoundError(f"Aucun fichier {filename} trouvé dans {paths}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not df.empty:
        df["video"] = df["video"].map(_video_key)
    return df


def load_metas(paths) -> list[dict]:
    metas = []
    for f in _expand(paths, "run_meta.json"):
        with open(f, encoding="utf-8") as fh:
            metas.append(json.load(fh))
    return metas


def load_csv(path, required: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} : colonnes manquantes {missing} (attendu : {required})")
    if "video" in df.columns:
        df["video"] = df["video"].map(_video_key)
    return df


# ---------------------------------------------------------------------------- comptage


def _bins(df: pd.DataFrame, interval_s: float, by_class: bool) -> pd.Series:
    keys = ["video", "line_id", "direction"] + (["class_name"] if by_class else [])
    if df.empty:
        return pd.Series(dtype=float)
    d = df.copy()
    d["interval_index"] = (d["timestamp_s"] // interval_s).astype(int)
    return d.groupby(keys + ["interval_index"]).size().astype(float)


def count_errors(pred: pd.DataFrame, gt: pd.DataFrame, interval_s: float = 900.0,
                 by_class: bool = False) -> pd.DataFrame:
    """Tableau (une ligne par case vidéo × ligne × sens × tranche) avec N̂, N et |N̂ − N|."""
    pred = pred[pred["video"].isin(set(gt["video"]))]
    p, g = _bins(pred, interval_s, by_class), _bins(gt, interval_s, by_class)
    if p.empty and g.empty:
        return pd.DataFrame(columns=["video", "line_id", "direction", "interval_index", "pred", "gt", "abs_err"])
    idx = g.index if p.empty else (p.index if g.empty else p.index.union(g.index))
    table = pd.DataFrame({"pred": p.reindex(idx, fill_value=0.0), "gt": g.reindex(idx, fill_value=0.0)})
    table["abs_err"] = (table["pred"] - table["gt"]).abs()
    return table.reset_index()


def wape(table: pd.DataFrame) -> float:
    total = table["gt"].sum() if len(table) else 0.0
    return float(table["abs_err"].sum() / total) if total > 0 else float("nan")


# ---------------------------------------------------------------------------- appariement


def match_events(pred: pd.DataFrame, gt: pd.DataFrame, tolerance_s: float, group_cols: list[str]):
    """Appariement glouton 1-1 par écart temporel croissant, à l'intérieur de chaque groupe.
    Retourne (tp, fp, fn, liste des paires (index_pred, index_gt, écart_s))."""
    pairs_all = []
    tp = 0
    pred_groups = {k: v for k, v in pred.groupby(group_cols)} if len(pred) else {}
    gt_groups = {k: v for k, v in gt.groupby(group_cols)} if len(gt) else {}
    for key in set(pred_groups) | set(gt_groups):
        p = pred_groups.get(key)
        g = gt_groups.get(key)
        if p is None or g is None:
            continue
        g_sorted = g.sort_values("timestamp_s")
        g_times = g_sorted["timestamp_s"].to_numpy()
        g_index = g_sorted.index.to_numpy()
        cands = []
        for pi, pt in zip(p.index, p["timestamp_s"].to_numpy()):
            lo = np.searchsorted(g_times, pt - tolerance_s, side="left")
            hi = np.searchsorted(g_times, pt + tolerance_s, side="right")
            for j in range(lo, hi):
                cands.append((abs(pt - g_times[j]), pi, g_index[j]))
        cands.sort(key=lambda x: x[0])
        used_p, used_g = set(), set()
        for dt, pi, gi in cands:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            pairs_all.append((pi, gi, dt))
        tp += len(used_p)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, pairs_all


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision == precision and recall == recall and precision + recall > 0 else float("nan"))
    if tp + fp + fn == 0:
        precision = recall = f1 = float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------- rapports


def evaluate_counts(pred: pd.DataFrame, gt: pd.DataFrame, interval_s: float = 900.0,
                    tolerance_s: float = 1.0, by_class: bool = False) -> dict:
    pred = pred[pred["video"].isin(set(gt["video"]))].copy()
    table = count_errors(pred, gt, interval_s, by_class)
    keys = ["video", "line_id", "direction"] + (["class_name"] if by_class else [])
    tp, fp, fn, _ = match_events(pred, gt, tolerance_s, keys)
    per_dir = []
    for (line_id, direction), sub in table.groupby(["line_id", "direction"]):
        per_dir.append({"line_id": line_id, "direction": direction, "pred": int(sub["pred"].sum()),
                        "gt": int(sub["gt"].sum()), "wape": wape(sub)})
    per_video = []
    for video, sub in table.groupby("video"):
        per_video.append({"video": video, "pred": int(sub["pred"].sum()), "gt": int(sub["gt"].sum()),
                          "wape": wape(sub)})
    return {
        "n_videos": int(gt["video"].nunique()),
        "n_gt": int(len(gt)),
        "n_pred": int(len(pred)),
        "wape": wape(table),
        "worst_direction_wape": max((d["wape"] for d in per_dir if not math.isnan(d["wape"])), default=float("nan")),
        "crossing": prf(tp, fp, fn),
        "by_direction": per_dir,
        "by_video": per_video,
        "interval_s": interval_s,
        "tolerance_s": tolerance_s,
        "by_class": by_class,
    }


def evaluate_events_by_type(pred: pd.DataFrame, gt: pd.DataFrame, tolerance_s: float = 1.0) -> dict:
    """Précision / rappel des alertes d'infraction (appariées par vidéo et type)."""
    pred = pred[pred["video"].isin(set(gt["video"]))]
    out = {}
    for typ in sorted(set(gt["type"]) | set(pred["type"] if len(pred) else [])):
        p = pred[pred["type"] == typ] if len(pred) else pred
        g = gt[gt["type"] == typ]
        tp, fp, fn, _ = match_events(p, g, tolerance_s, ["video"])
        out[typ] = prf(tp, fp, fn)
    return out


def evaluate_speed(pred_events: pd.DataFrame, gt_speeds: pd.DataFrame, tolerance_s: float = 1.0) -> dict:
    pred = pred_events[pred_events["video"].isin(set(gt_speeds["video"]))]
    pred = pred[pred["speed_kmh"].notna()] if len(pred) else pred
    _, _, _, pairs = match_events(pred, gt_speeds, tolerance_s, ["video", "line_id"])
    if not pairs:
        return {"n_matched": 0, "n_gt": int(len(gt_speeds)), "mae_kmh": float("nan")}
    errs = [abs(float(pred.loc[pi, "speed_kmh"]) - float(gt_speeds.loc[gi, "speed_kmh"])) for pi, gi, _ in pairs]
    return {"n_matched": len(pairs), "n_gt": int(len(gt_speeds)), "mae_kmh": float(np.mean(errs)),
            "max_err_kmh": float(np.max(errs))}


def processing_fps(metas: list[dict]) -> float:
    frames = sum(m.get("frames_processed", 0) for m in metas)
    secs = sum(m.get("processing_s", 0) for m in metas)
    return frames / secs if secs > 0 else float("nan")


def _crit(name: str, value: float, op: str, threshold: float) -> dict:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        ok = None
    else:
        ok = value <= threshold if op == "<=" else value >= threshold
    return {"critere": name, "valeur": value, "condition": f"{op} {threshold}", "ok": ok}


def acceptance(system: dict, thresholds: dict, baseline: dict | None = None) -> list[dict]:
    """Applique le critère d'acceptation. ``system`` / ``baseline`` : sorties de ``full_report``."""
    crits = []
    day = system["counts_by_condition"].get("jour") or system["counts"]
    label = "jour" if "jour" in system["counts_by_condition"] else "toutes vidéos"
    crits.append(_crit(f"WAPE comptage ({label})", day["wape"], "<=", thresholds["wape_max"]))
    crits.append(_crit(f"WAPE pire direction ({label})", day["worst_direction_wape"], "<=", thresholds["wape_max"]))
    night = system["counts_by_condition"].get("nuit")
    if night:
        crits.append(_crit("WAPE comptage (nuit)", night["wape"], "<=", thresholds["night_wape_max"]))
    crits.append(_crit("F1 des franchissements", system["counts"]["crossing"]["f1"], ">=", thresholds["f1_min"]))
    if baseline is not None:
        ws, wb = system["counts"]["wape"], baseline["counts"]["wape"]
        ratio = float("inf") if ws == 0 and wb > 0 else (wb / ws if ws and ws == ws else float("nan"))
        crits.append(_crit("Gain vs baseline (WAPE baseline / WAPE système)", ratio, ">=",
                           thresholds["baseline_ratio_min"]))
    crits.append(_crit("Images/s de traitement", system["fps"], ">=", thresholds["fps_min"]))
    rl = (system.get("violations") or {}).get("feu_rouge")
    if rl:
        crits.append(_crit("Précision alertes feu rouge", rl["precision"], ">=", thresholds["redlight_precision_min"]))
        crits.append(_crit("Rappel alertes feu rouge", rl["recall"], ">=", thresholds["redlight_recall_min"]))
    sp = system.get("speed")
    if sp:
        crits.append(_crit("MAE vitesse (km/h)", sp["mae_kmh"], "<=", thresholds["speed_mae_max_kmh"]))
    return crits


def full_report(pred_paths, gt_counts: pd.DataFrame, interval_s: float, tolerance_s: float,
                by_class: bool = False, manifest: pd.DataFrame | None = None, split: str | None = "test",
                gt_violations: pd.DataFrame | None = None, gt_speeds: pd.DataFrame | None = None) -> dict:
    pred = load_predictions(pred_paths, "events.csv")
    metas = load_metas(pred_paths)
    gt = gt_counts.copy()
    videos = set(gt["video"])
    conditions: dict[str, set[str]] = {}
    if manifest is not None:
        man = manifest.copy()
        if split and "split" in man.columns:
            man = man[man["split"] == split]
        videos &= set(man["video"])
        if "condition" in man.columns:
            for cond, sub in man.groupby("condition"):
                conditions[str(cond)] = set(sub["video"]) & videos
    gt = gt[gt["video"].isin(videos)]
    pred = pred[pred["video"].isin(videos)] if len(pred) else pred
    metas = [m for m in metas if m.get("video_name") in videos] or metas

    report = {
        "method": sorted({m.get("tracker", m.get("method", "?")) for m in metas}),
        "videos": sorted(videos),
        "counts": evaluate_counts(pred, gt, interval_s, tolerance_s, by_class),
        "counts_by_condition": {c: evaluate_counts(pred[pred["video"].isin(v)], gt[gt["video"].isin(v)],
                                                   interval_s, tolerance_s, by_class)
                                for c, v in conditions.items() if v},
        "fps": processing_fps(metas),
        "video_fps": float(np.mean([m["video_info"]["fps"] for m in metas])) if metas else float("nan"),
    }
    if gt_violations is not None:
        try:
            vpred = load_predictions(pred_paths, "violations.csv")
        except FileNotFoundError:
            vpred = pd.DataFrame(columns=["video", "type", "timestamp_s"])
        gv = gt_violations[gt_violations["video"].isin(videos)]
        report["violations"] = evaluate_events_by_type(vpred, gv, tolerance_s)
    if gt_speeds is not None:
        report["speed"] = evaluate_speed(pred, gt_speeds[gt_speeds["video"].isin(videos)], tolerance_s)
    return report


# ---------------------------------------------------------------------------- mise en forme


def _fmt(v, pct: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if math.isnan(v):
            return "n/d"
        if math.isinf(v):
            return "∞"
        return f"{v:.1%}" if pct else f"{v:.3f}"
    return str(v)


def report_markdown(system: dict, crits: list[dict], baseline: dict | None = None) -> str:
    lines = ["# Rapport d'évaluation — comptage de véhicules", ""]
    lines.append(f"- Méthode : `{', '.join(system['method'])}`")
    lines.append(f"- Vidéos évaluées : {len(system['videos'])} ({', '.join(system['videos'])})")
    c = system["counts"]
    lines.append(f"- Franchissements : {c['n_pred']} prédits / {c['n_gt']} réels "
                 f"(tranches de {c['interval_s'] / 60:.0f} min, tolérance ±{c['tolerance_s']} s)")
    lines += ["", "## Critère d'acceptation", "", "| Critère | Valeur | Condition | Résultat |", "|---|---|---|---|"]
    for cr in crits:
        pct = "WAPE" in cr["critere"] or "Précision" in cr["critere"] or "Rappel" in cr["critere"] or "F1" in cr["critere"]
        res = "✅" if cr["ok"] else ("❌" if cr["ok"] is False else "n/d")
        lines.append(f"| {cr['critere']} | {_fmt(cr['valeur'], pct)} | {cr['condition']} | {res} |")
    decided = [cr["ok"] for cr in crits if cr["ok"] is not None]
    verdict = "ACCEPTÉ" if decided and all(decided) else "NON ACCEPTÉ"
    lines += ["", f"**Verdict : {verdict}**", ""]

    def block(title: str, rep: dict):
        cc = rep["counts"]
        out = [f"## {title}", "", f"- WAPE global : **{_fmt(cc['wape'], True)}**",
               f"- F1 franchissements : {_fmt(cc['crossing']['f1'], True)} "
               f"(précision {_fmt(cc['crossing']['precision'], True)}, rappel {_fmt(cc['crossing']['recall'], True)}, "
               f"VP={cc['crossing']['tp']}, FP={cc['crossing']['fp']}, FN={cc['crossing']['fn']})",
               f"- Images/s de traitement : {_fmt(rep['fps'])} (vidéo : {_fmt(rep['video_fps'])} img/s)", "",
               "| Ligne | Sens | Prédit | Réel | WAPE |", "|---|---|---|---|---|"]
        for d in cc["by_direction"]:
            out.append(f"| {d['line_id']} | {d['direction']} | {d['pred']} | {d['gt']} | {_fmt(d['wape'], True)} |")
        for cond, cr in rep["counts_by_condition"].items():
            out.append(f"\n- Condition **{cond}** : WAPE {_fmt(cr['wape'], True)}, F1 {_fmt(cr['crossing']['f1'], True)}")
        if rep.get("violations"):
            for typ, r in rep["violations"].items():
                out.append(f"- Alertes `{typ}` : précision {_fmt(r['precision'], True)}, rappel "
                           f"{_fmt(r['recall'], True)} (VP={r['tp']}, FP={r['fp']}, FN={r['fn']})")
        if rep.get("speed"):
            s = rep["speed"]
            out.append(f"- Vitesse : MAE {_fmt(s['mae_kmh'])} km/h sur {s['n_matched']}/{s['n_gt']} mesures appariées")
        return out + [""]

    lines += block("Système", system)
    if baseline is not None:
        lines += block("Baseline", baseline)
    return "\n".join(lines)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj

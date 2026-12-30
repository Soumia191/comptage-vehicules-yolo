"""Étape 5 du fine-tuning : comparer baseline, YOLO pré-entraîné et YOLO fine-tuné sur les MÊMES vidéos
de test, avec la même vérité terrain et le même critère d'acceptation.

Exemple :
    python scripts/compare.py --gt annotations/demo_carrefour_feu_gt_counts.csv \\
        --gt-violations annotations/demo_carrefour_feu_gt_violations.csv --manifest annotations/manifest.csv \\
        --run "YOLO26s pré-entraîné=outputs/yolo" --run "YOLO26n fine-tuné=outputs/yolo_finetune" \\
        --baseline outputs/baseline --out reports/comparaison

Produit comparaison.md, comparaison.csv et comparaison.json dans --out.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from vehicle_counter.config import ROOT, load_config
from vehicle_counter.evaluation import acceptance, full_report, load_csv, load_metas, to_jsonable


def _pct(v) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f} %"


def _num(v, nd=1) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def run_settings(folder: str) -> str:
    """Taille d'entrée et pas d'images, lus dans run_meta.json (ils changent la vitesse et la précision)."""
    out = set()
    for m in load_metas([folder]):
        model = (m.get("config") or {}).get("model") or {}
        if m.get("method") == "yolo" and model.get("imgsz"):
            out.add(f"{model['imgsz']} px" + (f", 1/{m['stride']}" if m.get("stride", 1) > 1 else ""))
        elif m.get("stride", 1) > 1:
            out.add(f"1/{m['stride']}")
    return ", ".join(sorted(out)) or "—"


def summarize(name: str, rep: dict, crits: list[dict] | None, settings: str = "—",
              by_class: dict | None = None) -> dict:
    c = rep["counts"]
    rl = (rep.get("violations") or {}).get("feu_rouge") or {}
    decided = [x["ok"] for x in (crits or []) if x["ok"] is not None]
    return {
        "systeme": name,
        "modele": ", ".join(rep.get("method", [])),
        "entree": settings,
        "comptes_predits": c["n_pred"],
        "comptes_verite": c["n_gt"],
        "wape": c["wape"],
        "wape_pire_direction": c["worst_direction_wape"],
        "f1_franchissements": c["crossing"]["f1"],
        "precision_franchissements": c["crossing"]["precision"],
        "rappel_franchissements": c["crossing"]["recall"],
        "wape_par_classe": by_class["wape"] if by_class else None,
        "faux_positifs": c["crossing"]["fp"],
        "oublis": c["crossing"]["fn"],
        "alertes_precision": rl.get("precision"),
        "alertes_rappel": rl.get("recall"),
        "img_par_s": rep.get("fps"),
        "criteres_ok": f"{sum(decided)}/{len(decided)}" if crits is not None else "—",
    }


def to_markdown(rows: list[dict], videos: list[str], by_class: dict[str, dict]) -> str:
    lines = ["# Comparaison baseline / pré-entraîné / fine-tuné", "",
             f"Vidéos évaluées (split test) : {', '.join(videos) or '—'}", "",
             "| Système | Modèle | Entrée | Prédits / vrais | WAPE | WAPE pire dir. | F1 | Précision | Rappel | FP "
             "| Oublis | Alertes P / R | img/s | Critères OK |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['systeme']} | {r['modele']} | {r['entree']} | {r['comptes_predits']} / {r['comptes_verite']} "
            f"| {_pct(r['wape'])} "
            f"| {_pct(r['wape_pire_direction'])} | {_pct(r['f1_franchissements'])} "
            f"| {_pct(r['precision_franchissements'])} | {_pct(r['rappel_franchissements'])} | {r['faux_positifs']} "
            f"| {r['oublis']} | {_pct(r['alertes_precision'])} / {_pct(r['alertes_rappel'])} "
            f"| {_num(r['img_par_s'])} | {r['criteres_ok']} |")
    if by_class:
        lines += ["", "## Comptage par classe (WAPE, franchissements appariés par classe)", "",
                  "| Système | WAPE par classe | F1 par classe |", "|---|---|---|"]
        for name, rep in by_class.items():
            lines.append(f"| {name} | {_pct(rep['wape'])} | {_pct(rep['crossing']['f1'])} |")
    valid = [r for r in rows if r["wape"] == r["wape"]]
    lines += ["", "## Lecture", ""]
    if valid:
        w = min(r["wape"] for r in valid)
        best = [r["systeme"] for r in valid if abs(r["wape"] - w) < 1e-9]
        lines.append(f"- Plus faible erreur de comptage (toutes classes) : **{', '.join(best)}** (WAPE {_pct(w)}).")
    cls = [r for r in rows if r.get("wape_par_classe") is not None]
    if cls:
        w = min(r["wape_par_classe"] for r in cls)
        best = [r["systeme"] for r in cls if abs(r["wape_par_classe"] - w) < 1e-9]
        lines.append(f"- Plus faible erreur par classe : **{', '.join(best)}** (WAPE par classe {_pct(w)}). "
                     "Un bon total peut cacher des véhicules comptés dans la mauvaise classe.")
    lines.append("- La colonne « Critères OK » inclut le débit (img/s) : une entrée plus petite (px) accélère "
                 "sans rien dire de la qualité du modèle.")
    lines += [
        "- Un écart de quelques points sur une seule vidéo courte n'est pas significatif : comparez sur "
        "plusieurs vidéos de test (jour et nuit) avant de conclure.",
        "- Le fine-tuning n'est utile que s'il améliore les vidéos de TEST, jamais vues à l'entraînement ; "
        "un bon mAP de validation ne suffit pas.",
        "- img/s dépend de la machine : comparez les systèmes sur la même machine.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NOM=DOSSIER",
                    help="Résultats d'un système YOLO (répétable), ex. « fine-tuné=outputs/yolo_finetune »")
    ap.add_argument("--baseline", help="Dossier des résultats de la baseline MOG2")
    ap.add_argument("--manifest")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gt-violations")
    ap.add_argument("--by-class", action="store_true", help="Ajouter le comptage par classe (GT avec class_name)")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "comparaison"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    th = cfg["acceptance"]
    interval, tol = cfg["aggregation"]["interval_s"], th["tolerance_s"]
    gt = load_csv(args.gt, ["video", "line_id", "direction", "timestamp_s"])
    manifest = load_csv(args.manifest, ["video"]) if args.manifest else None
    gt_viol = load_csv(args.gt_violations, ["video", "type", "timestamp_s"]) if args.gt_violations else None

    base = None
    rows, reports, by_class = [], {}, {}
    if args.baseline:
        base = full_report([args.baseline], gt, interval, tol, False, manifest, args.split, gt_viol)
        rows.append(summarize("Baseline MOG2", base, None, run_settings(args.baseline)))
        reports["Baseline MOG2"] = base
    for spec in args.run:
        if "=" not in spec:
            ap.error(f"--run attend NOM=DOSSIER, reçu : {spec}")
        name, folder = spec.split("=", 1)
        rep = full_report([folder], gt, interval, tol, False, manifest, args.split, gt_viol)
        crits = acceptance(rep, th, base)
        if args.by_class and "class_name" in gt.columns:
            by_class[name] = full_report([folder], gt, interval, tol, True, manifest, args.split)["counts"]
        rows.append(summarize(name, rep, crits, run_settings(folder), by_class.get(name)))
        reports[name] = {"report": rep, "acceptance": crits}

    videos = sorted(set().union(*[set((r.get("report") or r)["videos"]) for r in reports.values()]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(rows, videos, by_class)
    (out / "comparaison.md").write_text(md, encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "comparaison.csv", index=False)
    (out / "comparaison.json").write_text(json.dumps(to_jsonable(reports), indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(md)
    print(f"Écrit dans {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

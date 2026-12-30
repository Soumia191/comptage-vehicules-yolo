"""Évalue les résultats selon le critère d'acceptation de l'étude de conception (section 5).

Exemple (démo) :
    python scripts/evaluate.py --gt annotations/demo_parking_gt_counts.csv \
        --pred outputs/yolo --baseline outputs/baseline \
        --gt-violations annotations/demo_parking_gt_violations.csv \
        --manifest annotations/manifest.csv --out reports/demo

Produit evaluation_report.md et evaluation_report.json dans --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from vehicle_counter.config import ROOT, load_config
from vehicle_counter.evaluation import acceptance, full_report, load_csv, report_markdown, to_jsonable


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="CSV vérité terrain des comptages")
    ap.add_argument("--pred", required=True, nargs="+", help="Dossier(s) de résultats du système ou events.csv")
    ap.add_argument("--baseline", nargs="+", help="Dossier(s) de résultats de la baseline")
    ap.add_argument("--manifest", help="CSV video,condition,split (pour séparer jour/nuit et réglage/test)")
    ap.add_argument("--split", default="test", help="Split évalué quand un manifeste est fourni (défaut : test)")
    ap.add_argument("--gt-violations", help="CSV vérité terrain des infractions")
    ap.add_argument("--gt-speeds", help="CSV vitesses de référence")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--interval-s", type=float, help="Taille des tranches (défaut : aggregation.interval_s)")
    ap.add_argument("--tolerance-s", type=float, help="Tolérance d'appariement (défaut : acceptance.tolerance_s)")
    ap.add_argument("--by-class", action="store_true", help="Compter aussi par classe (inutile pour la baseline)")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--strict", action="store_true", help="Code de sortie 1 si le critère n'est pas atteint")
    ap.add_argument("--mlflow", action="store_true", help="Enregistrer l'évaluation comme un run MLflow")
    ap.add_argument("--run-name", help="Nom du run MLflow (défaut : le dossier --out)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    th = cfg["acceptance"]
    interval = args.interval_s or cfg["aggregation"]["interval_s"]
    tol = args.tolerance_s or th["tolerance_s"]

    req = ["video", "line_id", "direction", "timestamp_s"] + (["class_name"] if args.by_class else [])
    gt = load_csv(args.gt, req)
    manifest = load_csv(args.manifest, ["video"]) if args.manifest else None
    gt_viol = load_csv(args.gt_violations, ["video", "type", "timestamp_s"]) if args.gt_violations else None
    gt_speed = load_csv(args.gt_speeds, ["video", "line_id", "timestamp_s", "speed_kmh"]) if args.gt_speeds else None

    system = full_report(args.pred, gt, interval, tol, args.by_class, manifest, args.split, gt_viol, gt_speed)
    baseline = None
    if args.baseline:
        baseline = full_report(args.baseline, gt, interval, tol, False, manifest, args.split, gt_viol, None)
    crits = acceptance(system, th, baseline)
    md = report_markdown(system, crits, baseline)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation_report.md").write_text(md, encoding="utf-8")
    with open(out / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable({"system": system, "baseline": baseline, "acceptance": crits, "thresholds": th}),
                  f, indent=2, ensure_ascii=False)
    print(md)
    print(f"\nRapport écrit dans {out}")
    if args.mlflow:
        from vehicle_counter.evaluation import load_metas
        from vehicle_counter.tracking import evaluation_metrics, log_run

        metas = load_metas(args.pred)
        model = (metas[0].get("config", {}) if metas else {}).get("model", {})
        params = {"methode": ",".join(system["method"]), "poids": model.get("weights"), "conf": model.get("conf"),
                  "imgsz": model.get("imgsz"), "pas": metas[0].get("stride", 1) if metas else 1,
                  "videos": ",".join(system["videos"]), "split": args.split}
        data = [args.gt, args.manifest, args.gt_violations, args.gt_speeds]
        run_id = log_run(params, evaluation_metrics(system, crits), data_files=data,
                         artifacts=[out / "evaluation_report.md", out / "evaluation_report.json"],
                         run_name=args.run_name or out.name)
        print(f"Run MLflow : {run_id}" if run_id else "MLflow n'est pas installé : pip install -e \".[mlops]\"")
    decided = [c["ok"] for c in crits if c["ok"] is not None]
    accepted = bool(decided) and all(decided)
    return 0 if accepted or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())

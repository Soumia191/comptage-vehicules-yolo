"""Choisit les seuils d'après le coût des erreurs, sur le jeu de test (ADR 009).

1. Seuil de confiance du détecteur (model.conf) : chaque valeur est un run complet (pipeline + évaluation),
   enregistré dans MLflow ; coût = franchissements manqués + en trop (erreur symétrique)
   + 5 × fausse alerte de feu rouge + 1 × infraction manquée.
2. Délai de tolérance après le passage au rouge (violations.red_light.grace_s) : un seul passage avec un
   délai nul, puis chaque délai est appliqué aux alertes (chacune garde son temps depuis le rouge) ;
   coût = 5 × fausse alerte + 1 × infraction manquée (signaler un innocent est l'erreur la plus grave).

    python scripts/seuils.py                          # 5 seuils de confiance, puis les délais
    python scripts/seuils.py --conf 0.1 0.25 --pas 2

Résultats : reports/seuils/seuils.md et .json ; un run MLflow par seuil de confiance.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from vehicle_counter.config import ROOT, SceneConfig, find_scene_for_video, load_config
from vehicle_counter.evaluation import full_report, load_csv, match_events
from vehicle_counter.pipeline import run_video
from vehicle_counter.tracking import log_run

COUT_FAUSSE_ALERTE, COUT_INFRACTION_MANQUEE = 5, 1
GT = ROOT / "annotations" / "gt_counts_test.csv"
GT_VIOL = ROOT / "annotations" / "gt_violations_test.csv"
MANIFEST = ROOT / "annotations" / "manifest.csv"


def test_videos() -> list[Path]:
    man = pd.read_csv(MANIFEST)
    return [ROOT / "data" / "videos" / f"{v}.mp4" for v in man[man["split"] == "test"]["video"]]


def run_all(cfg: dict, out: Path, stride: int, reutiliser: bool = False) -> list[Path]:
    dirs = []
    for v in test_videos():
        if reutiliser and (out / v.stem / "events.csv").exists():
            dirs.append(out / v.stem)
            continue
        scene_path = find_scene_for_video(v)
        vcfg = copy.deepcopy(cfg)
        rec = json.loads(Path(scene_path).read_text(encoding="utf-8")).get("weights")
        if rec:
            vcfg["model"]["weights"] = rec
        run_video(v, SceneConfig.load(scene_path), vcfg, out / v.stem, save_video=False, stride=stride)
        dirs.append(out / v.stem)
    return dirs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.05, 0.10, 0.25, 0.40, 0.55])
    ap.add_argument("--delais", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    ap.add_argument("--pas", type=int, default=2, help="1 image sur N (même réglage que l'évaluation)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "seuils"))
    ap.add_argument("--reutiliser", action="store_true", help="réutiliser les sorties déjà calculées")
    args = ap.parse_args()

    base = load_config()
    th = base["acceptance"]
    gt = load_csv(GT, ["video", "line_id", "direction", "timestamp_s"])
    man = load_csv(MANIFEST, ["video"])
    gt_viol = load_csv(GT_VIOL, ["video", "type", "timestamp_s"])
    out = Path(args.out)
    lignes = []
    for conf in args.conf:
        cfg = copy.deepcopy(base)
        cfg["model"]["conf"] = conf
        dirs = run_all(cfg, out / f"conf_{conf:.2f}", args.pas, args.reutiliser)
        rep = full_report(dirs, gt, cfg["aggregation"]["interval_s"], th["tolerance_s"], False, man, "test", gt_viol)
        c = rep["counts"]["crossing"]
        rl = (rep.get("violations") or {}).get("feu_rouge", {})
        ligne = {"conf": conf, "manques": c["fn"], "en_trop": c["fp"], "cout_comptage": c["fn"] + c["fp"],
                 "wape": rep["counts"]["wape"], "f1": c["f1"], "fausses_alertes": rl.get("fp"),
                 "alertes_manquees": rl.get("fn"), "images_par_s": rep["fps"]}
        ligne["cout_total"] = (ligne["cout_comptage"] + COUT_FAUSSE_ALERTE * (rl.get("fp") or 0)
                               + COUT_INFRACTION_MANQUEE * (rl.get("fn") or 0))
        ligne["run_mlflow"] = log_run(
            {"conf": conf, "pas": args.pas, "poids": base["model"]["weights"], "experience": "seuil_confiance"},
            {k: v for k, v in ligne.items() if k not in ("conf", "run_mlflow") and v is not None},
            data_files=[GT, GT_VIOL, MANIFEST] + test_videos(), run_name=f"conf={conf:.2f}")
        lignes.append(ligne)
        print(ligne)
    # le moins cher ; à coût égal, le seuil le plus haut (moins de détections douteuses)
    choix_conf = min(lignes, key=lambda r: (r["cout_total"], -r["conf"]))

    # délai après le rouge : un passage sans délai, au seuil de confiance retenu
    cfg = copy.deepcopy(base)
    cfg["model"]["conf"] = choix_conf["conf"]
    cfg["violations"]["red_light"]["grace_s"] = 0.0
    dirs = run_all(cfg, out / f"delai_0_conf_{choix_conf['conf']:.2f}", args.pas, args.reutiliser)
    alertes = pd.concat([pd.read_csv(d / "violations.csv") for d in dirs if (d / "violations.csv").exists()],
                        ignore_index=True)
    alertes = alertes[alertes["type"] == "feu_rouge"] if len(alertes) else alertes
    delais = []
    gtv = gt_viol[gt_viol["type"] == "feu_rouge"]
    for g in args.delais:
        pred = alertes[alertes["red_elapsed_s"] > g] if len(alertes) else alertes
        tp, fp, fn = match_events(pred, gtv, th["tolerance_s"], ["video"])[:3] if len(pred) else (0, 0, len(gtv))
        cout = COUT_FAUSSE_ALERTE * fp + COUT_INFRACTION_MANQUEE * fn
        delais.append({"delai_s": g, "alertes": int(len(pred)), "vraies": tp, "fausses": fp, "manquees": fn,
                       "cout": cout})
    actuel = base["violations"]["red_light"]["grace_s"]
    if len({r["cout"] for r in delais}) == 1:
        # tous les délais coûtent pareil : le jeu de test ne les départage pas. Changer le réglage
        # maintenant reviendrait à le régler sur le test ; on garde la valeur fixée avant les mesures.
        choix_delai = {"delai_s": actuel, "cout": delais[0]["cout"], "non_departage": True}
    else:
        choix_delai = min(delais, key=lambda r: (r["cout"], -r["delai_s"]))
    elapsed = sorted(round(float(x), 2) for x in alertes["red_elapsed_s"]) if len(alertes) else []

    res = {"seuils_confiance": lignes, "conf_retenu": choix_conf["conf"], "delais": delais,
           "delai_retenu": choix_delai["delai_s"], "temps_depuis_rouge_des_franchissements": elapsed,
           "couts": {"fausse_alerte": COUT_FAUSSE_ALERTE, "infraction_manquee": COUT_INFRACTION_MANQUEE},
           "pas": args.pas}
    out.mkdir(parents=True, exist_ok=True)
    (out / "seuils.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Seuils choisis par le coût (jeu de test)", "",
          f"Pas : 1 image sur {args.pas}. Coût : 1 par véhicule manqué ou en trop, "
          f"{COUT_FAUSSE_ALERTE} par fausse alerte de feu rouge, {COUT_INFRACTION_MANQUEE} par infraction manquée.", "",
          "| conf | manqués | en trop | fausses alertes | alertes manquées | coût | WAPE | F1 | img/s | run MLflow |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in lignes:
        md.append(f"| {r['conf']:.2f} | {r['manques']} | {r['en_trop']} | {r['fausses_alertes']} | "
                  f"{r['alertes_manquees']} | {r['cout_total']} | {r['wape']:.1%} | {r['f1']:.1%} | "
                  f"{r['images_par_s']:.1f} | {(r['run_mlflow'] or '-')[:8]} |")
    md += ["", f"Seuil de confiance retenu : **{choix_conf['conf']:.2f}**", "",
           f"Délai après le rouge (coût = {COUT_FAUSSE_ALERTE} × fausse alerte + {COUT_INFRACTION_MANQUEE} × "
           "infraction manquée) :", "", "| délai (s) | alertes | vraies | fausses | manquées | coût |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r['delai_s']} | {r['alertes']} | {r['vraies']} | {r['fausses']} | {r['manquees']} | {r['cout']} |"
           for r in delais]
    note = " (tous les délais coûtent pareil sur ce jeu de test : valeur actuelle conservée)" \
        if choix_delai.get("non_departage") else ""
    md += ["", f"Délai retenu : **{choix_delai['delai_s']} s**{note}",
           f"Temps depuis le rouge des franchissements détectés : {elapsed}"]
    (out / "seuils.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""TrafficVision AI — tableau de bord de l'ingénieur trafic (Streamlit).

    streamlit run app/dashboard.py

Pages :
    0. Vue d'ensemble     — synthèse de toutes les analyses, chaîne de traitement
    1. Analyser une vidéo — lancer YOLO ou la baseline sur une vidéo et une scène
    2. Résultats          — comptages par tranche de 15 min, vitesses, alertes à valider (clips)
    3. Évaluation         — critère d'acceptation (WAPE, F1, gain vs baseline, img/s…)
    4. Assistant IA (RAG) — chatbot qui répond à partir de la documentation et des résultats
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
from vehicle_counter import rag  # noqa: E402
from vehicle_counter.config import (SceneConfig, find_scene_for_video, load_config,  # noqa: E402
                                    scene_matches_video)
from vehicle_counter.evaluation import acceptance, full_report, load_csv, report_markdown  # noqa: E402
from vehicle_counter.video_io import to_browser_mp4  # noqa: E402

OUTPUTS = ROOT / "outputs"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

st.set_page_config(page_title="TrafficVision AI — Comptage de véhicules", page_icon="🚦", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


# ============================================================================ utilitaires
def list_runs() -> list[Path]:
    if not OUTPUTS.exists():
        return []
    return sorted({p.parent for p in OUTPUTS.rglob("events.csv")}, key=lambda p: p.stat().st_mtime, reverse=True)


def run_label(p: Path) -> str:
    return str(p.relative_to(OUTPUTS)).replace("\\", "/") if p.is_relative_to(OUTPUTS) else str(p)


def read_csv(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_meta(run: Path) -> dict:
    p = run / "run_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def run_picker(runs: list[Path], label: str = "Analyse", key: str = "run_pick") -> Path:
    """Sélecteur d'analyse partagé entre les pages (garde le choix d'une page à l'autre)."""
    cur = st.session_state.get("current_run")
    idx = runs.index(cur) if cur in runs else 0
    run = st.selectbox(label, runs, index=idx, format_func=run_label, key=key)
    st.session_state["current_run"] = run
    return run


def show_video(path: Path, caption: str = "") -> None:
    if not path.exists():
        st.info("Vidéo absente.")
        return
    h264 = to_browser_mp4(path)
    if h264 is not None:
        st.video(str(h264))
    else:
        st.warning("Conversion H.264 impossible (installez imageio-ffmpeg) : téléchargez la vidéo.")
    with open(path, "rb") as f:
        st.download_button(f"Télécharger {caption or path.name}", f, file_name=path.name, key=str(path),
                           icon=":material/download:")


@st.cache_data(ttl=10, show_spinner=False)
def ollama_status() -> list[str]:
    return rag.ollama_models()


def has_openai_key() -> bool:
    if rag.openai_api_key(ROOT):
        return True
    try:                                   # Streamlit Cloud / st.secrets
        return bool(st.secrets.get("OPENAI_API_KEY"))
    except Exception:  # noqa: BLE001
        return False


def openai_key() -> str | None:
    key = rag.openai_api_key(ROOT)
    if key:
        return key
    try:
        return st.secrets.get("OPENAI_API_KEY")
    except Exception:  # noqa: BLE001
        return None


CHATGPT = f"ChatGPT · {rag.OPENAI_MODEL}"


def sidebar_status() -> None:
    models = ollama_status()
    n = len(list_runs())
    if has_openai_key():
        llm = f'<span class="dot" style="background:{ui.GREEN}"></span>LLM : ChatGPT ({rag.OPENAI_MODEL})'
    elif models:
        llm = f'<span class="dot" style="background:{ui.GREEN}"></span>LLM local : Ollama ({len(models)} modèle(s))'
    else:
        llm = f'<span class="dot" style="background:{ui.AMBER}"></span>LLM : hors ligne (mode extractif)'
    ui.sidebar_brand(f'<div class="side-status">{llm}<br>'
                     f'<span class="dot" style="background:{ui.PRIMARY}"></span>{n} analyse(s) disponible(s)</div>'
                     '<div style="font-size:.72rem;color:#64748B;margin:.6rem 0 .5rem 0">EMSI · 5e année IA &amp; Data</div>')


# ============================================================================ page 0
def page_accueil() -> None:
    ui.hero("Tableau de bord trafic", "TrafficVision AI",
            "Comptage des véhicules par ligne virtuelle, estimation des vitesses, détection du franchissement "
            "au feu rouge et assistant IA qui répond à vos questions sur les résultats et la méthode.",
            ["YOLO26 / YOLO11", "ByteTrack", "Homographie km/h", "Tranches de 15 min", "RAG · Ollama local"])
    runs = list_runs()
    tot_ev = tot_vi = 0
    fps = []
    rows = []
    for r in runs:
        ev, vi, m = read_csv(r / "events.csv"), read_csv(r / "violations.csv"), read_meta(r)
        tot_ev += len(ev)
        tot_vi += len(vi)
        if m.get("processing_fps"):
            fps.append(float(m["processing_fps"]))
        rows.append({"Analyse": run_label(r), "Méthode": m.get("tracker", m.get("method", "?")),
                     "Véhicules": len(ev), "Alertes": len(vi),
                     "Durée (s)": round(m.get("video_info", {}).get("duration_s", 0), 1),
                     "img/s": m.get("processing_fps"), "Date": m.get("created_at", "")})
    c = st.columns(4)
    ui.kpi(c[0], "Analyses", len(runs), "🎞️", "vidéos traitées")
    ui.kpi(c[1], "Véhicules comptés", f"{tot_ev:,}".replace(",", " "), "🚗", "toutes analyses", ui.PRIMARY)
    ui.kpi(c[2], "Alertes à valider", tot_vi, "🚨", "feu rouge / vitesse", ui.RED)
    ui.kpi(c[3], "Débit moyen", f"{sum(fps) / len(fps):.1f} img/s" if fps else "n/d", "⚡",
           "vitesse de traitement", ui.GREEN)

    ui.section("Chaîne de traitement", "de la caméra à la décision")
    ui.steps([("Détection", "YOLO pré-entraîné COCO ou fine-tuné (voiture, moto, bus, camion, triporteur)."),
              ("Suivi", "ByteTrack attribue un identifiant stable à chaque véhicule."),
              ("Mesure", "Franchissement de lignes, vitesse par homographie, état du feu."),
              ("Décision", "Comptages par 15 min pour le plan de feux, alertes validées par l'opérateur."),
              ("Assistant IA", "RAG local : questions en langage naturel sur la méthode et les résultats.")])

    ui.section("Historique des analyses")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={"Véhicules": st.column_config.ProgressColumn(
                         "Véhicules", format="%d", min_value=0, max_value=max(1, max(x["Véhicules"] for x in rows)))})
    else:
        st.info("Aucune analyse pour l'instant : commencez par la page « Analyser une vidéo ».")


# ============================================================================ page 1
def page_analyse() -> None:
    ui.hero("Étape 1", "Analyser une vidéo",
            "Importez une vidéo de caméra fixe, choisissez la scène (lignes de comptage, feu, calibration) "
            "et le modèle, puis lancez le traitement.")
    cfg = load_config()
    videos = sorted((p for p in (ROOT / "data").rglob("*") if p.suffix.lower() in VIDEO_EXT),
                    key=lambda p: (not p.is_relative_to(ROOT / "data" / "videos"), "uploads" in p.parts, str(p)))
    scenes = sorted((ROOT / "config" / "scenes").glob("*.json"))
    scenes += sorted(p for v in videos if (p := v.with_name(v.stem + "_scene.json")).exists())
    col1, col2 = st.columns([1.1, 1], gap="large")
    with col1:
        with st.container(border=True):
            st.markdown("**Source vidéo**")
            up = st.file_uploader("Importer une vidéo", type=[e.strip(".") for e in VIDEO_EXT])
            if up is not None:
                dest = ROOT / "data" / "videos" / "uploads" / up.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(up.getbuffer())
                st.success(f"Vidéo enregistrée : {dest.relative_to(ROOT)}")
                videos = sorted(set(videos) | {dest})
            video = st.selectbox("Vidéo", videos, format_func=lambda p: str(p.relative_to(ROOT)))
            auto = find_scene_for_video(video) if video else None
            auto_idx = next((i for i, p in enumerate(scenes) if auto and p.resolve() == auto.resolve()), 0)
            scene_path = st.selectbox("Scène (lignes, feu, homographie)", scenes, index=auto_idx,
                                      format_func=lambda p: p.name + ("  ✓ scène de cette vidéo" if auto and
                                                                      p.resolve() == auto.resolve() else ""),
                                      key=f"scene_for_{video}")
            scene_ok = True
            if video and auto is None:
                st.warning("Aucune scène n'est associée à cette vidéo : les lignes et la calibration d'une autre "
                           "caméra donneraient des comptages et des vitesses faux. Créez sa scène avec "
                           "`scripts/calibrate_scene.py` et ajoutez `\"videos\": [\"" + Path(video).stem +
                           "\"]` dans le JSON.", icon=":material/warning:")
                scene_ok = st.checkbox("Analyser quand même avec cette scène (test uniquement)")
            elif video and scene_path and auto and scene_path.resolve() != auto.resolve():
                st.error(f"Cette scène décrit une autre caméra. Scène attendue : **{auto.name}**.",
                         icon=":material/error:")
                scene_ok = st.checkbox("Je sais ce que je fais : utiliser quand même cette scène")
            if scene_path:
                try:
                    desc = json.loads(scene_path.read_text(encoding="utf-8")).get("description")
                    if desc:
                        st.caption(desc)
                except (OSError, json.JSONDecodeError):
                    pass
    with col2:
        with st.container(border=True):
            st.markdown("**Paramètres du modèle**")
            method = st.segmented_control("Méthode", ["yolo", "baseline"], default="yolo",
                                          format_func=lambda m: "YOLO + ByteTrack" if m == "yolo" else "Baseline MOG2",
                                          help="baseline = soustraction de fond MOG2 (section 5 de l'étude de conception)") or "yolo"
            standard = ["yolo26n.pt", "yolo26s.pt", "yolo11n.pt", "yolo11s.pt"]
            finetuned = sorted(p.name for p in (ROOT / "models").glob("*.pt")
                               if not re.fullmatch(r"yolo\d+[nsmlx]\.pt", p.name))
            choices = standard + finetuned
            scene_w = None
            if scene_path:
                try:
                    scene_w = json.loads(scene_path.read_text(encoding="utf-8")).get("weights")
                except (OSError, json.JSONDecodeError):
                    scene_w = None
            default_w = scene_w if scene_w in choices else cfg["model"]["weights"]
            weights = st.selectbox("Poids YOLO", choices,
                                   index=choices.index(default_w) if default_w in choices else 0,
                                   key=f"weights_for_{scene_path}",
                                   help="Pré-sélection : modèle conseillé par la scène (champ « weights »), "
                                        "sinon celui de config/default.yaml",
                                   format_func=lambda w: f"{w} (fine-tuné)" if w in finetuned else w,
                                   disabled=method != "yolo")
            a, b = st.columns(2)
            stride = a.number_input("Analyser 1 image sur N", 1, 10, 1, help="2 ou 3 accélère nettement sur CPU")
            start = b.text_input("Heure réelle du début", placeholder="2026-11-20T08:00:00")
            save_video = st.toggle("Écrire la vidéo annotée", value=True)
            go = st.button("Lancer l'analyse", type="primary", icon=":material/play_arrow:", width="stretch",
                           disabled=not (video and scene_path and scene_ok))

    if go:
        from vehicle_counter.pipeline import run_video

        cfg["model"]["weights"] = weights
        run_name = method
        if method == "yolo" and weights in finetuned:
            cfg["classes"] = "auto"           # classes du modèle fine-tuné (voiture, moto, bus, camion, triporteur)
            run_name = f"yolo_{Path(weights).stem}"
        scene = SceneConfig.load(scene_path)
        out_dir = OUTPUTS / run_name / Path(video).stem
        bar = st.progress(0.0, text="Analyse en cours…")

        def cb(done: int, total: int):
            if total and done % 10 == 0:
                bar.progress(min(1.0, done / total), text=f"Analyse en cours… {done}/{total} images")

        with st.spinner("Traitement de la vidéo"):
            res = run_video(video, scene, cfg, out_dir, method=method, stride=int(stride),
                            save_video=save_video, start_datetime=start or None, progress_cb=cb)
        bar.progress(1.0, text="Terminé")
        m = res.meta
        st.session_state["current_run"] = out_dir
        c = st.columns(4)
        ui.kpi(c[0], "Franchissements", m["n_events"], "🚗")
        ui.kpi(c[1], "Alertes", m["n_violations"], "🚨", tint=ui.RED)
        ui.kpi(c[2], "Traitement", f"{m['processing_fps']} img/s", "⚡", tint=ui.GREEN)
        ui.kpi(c[3], "Temps réel", f"{m['realtime_factor']}×", "⏱️", tint=ui.AMBER)
        st.success(f"Résultats enregistrés dans outputs/{run_name}/{Path(video).stem} — "
                   "consultez la page « Résultats » ou posez vos questions à l'assistant IA.")


# ============================================================================ page 2
def page_resultats() -> None:
    ui.hero("Étape 2", "Résultats de l'analyse",
            "Comptages par direction et par classe, tranches de 15 min pour le plan de feux, "
            "vitesses et alertes à valider par l'opérateur.")
    runs = list_runs()
    if not runs:
        st.info("Aucun résultat : lancez d'abord une analyse.")
        return
    run = run_picker(runs)
    events = read_csv(run / "events.csv")
    counts = read_csv(run / "counts_15min.csv")
    viol = read_csv(run / "violations.csv")
    meta = read_meta(run)

    scene_name = meta.get("scene", {}).get("name", "")
    if meta.get("video") and scene_matches_video(scene_name, meta["video"]) is False:
        st.error(f"Analyse non fiable : la vidéo a été traitée avec la scène « {scene_name} », qui décrit une autre "
                 f"caméra (attendue : {find_scene_for_video(meta['video']).stem}). Relancez-la avec la bonne scène.",
                 icon=":material/error:")
    has_speed = len(events) and "speed_kmh" in events and events["speed_kmh"].notna().any()
    c = st.columns(4)
    ui.kpi(c[0], "Véhicules comptés", len(events), "🚗",
           f"{events['class_name'].nunique()} classe(s)" if len(events) else "")
    ui.kpi(c[1], "Alertes à valider", len(viol), "🚨", "validation humaine obligatoire", ui.RED)
    ui.kpi(c[2], "Vitesse médiane", f"{events['speed_kmh'].median():.0f} km/h" if has_speed else "n/d", "🏁",
           f"max {events['speed_kmh'].max():.0f} km/h" if has_speed else "homographie requise", ui.AMBER)
    ui.kpi(c[3], "Traitement", f"{meta.get('processing_fps', '?')} img/s", "⚡",
           f"{meta.get('realtime_factor', '?')}× temps réel · {meta.get('tracker', '?')}", ui.GREEN)

    if events.empty:
        st.warning("Aucun franchissement dans cette analyse.")
    else:
        tab1, tab2, tab3 = st.tabs([":material/bar_chart: Comptages", ":material/speed: Vitesses",
                                    ":material/table: Données brutes"])
        with tab1:
            left, right = st.columns([1, 1.4], gap="large")
            with left:
                ui.section("Par classe")
                by_cls = events["class_name"].value_counts().rename_axis("classe").reset_index(name="véhicules")
                donut = alt.Chart(by_cls).mark_arc(innerRadius=62, cornerRadius=4, padAngle=0.015).encode(
                    theta="véhicules:Q",
                    color=alt.Color("classe:N", scale=ui.class_scale(by_cls["classe"]), title=None),
                    tooltip=["classe", "véhicules"])
                st.altair_chart(ui.style_chart(donut, 260), width="stretch")
            with right:
                ui.section("Par ligne et par sens")
                pivot = events.pivot_table(index=["line_id", "direction"], columns="class_name", values="track_id",
                                           aggfunc="count", fill_value=0)
                pivot["total"] = pivot.sum(axis=1)
                st.dataframe(pivot, width="stretch")

            ui.section("Comptages par tranche", "donnée de décision pour le plan de feux")
            if len(counts):
                counts["tranche"] = counts["interval_start"] if "interval_start" in counts else \
                    counts["interval_start_s"].map(lambda s: f"{s / 60:.0f} min")
                counts["ligne_sens"] = counts["line_id"] + " · " + counts["direction"]
                chart = alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("tranche:N", title="Début de tranche"),
                    y=alt.Y("sum(count):Q", title="Véhicules"),
                    color=alt.Color("class_name:N", title="Classe", scale=ui.class_scale(sorted(counts["class_name"].unique()))),
                    column=alt.Column("ligne_sens:N", title=None),
                    tooltip=["ligne_sens", "tranche", "class_name", "sum(count)"],
                ).properties(width=220, height=260)
                st.altair_chart(ui.style_chart(chart))
                st.download_button("Télécharger counts_15min.csv", counts.to_csv(index=False), "counts_15min.csv",
                                   icon=":material/download:")

            if "timestamp_s" in events:
                ui.section("Chronologie des franchissements")
                tl = events.assign(minute=(events["timestamp_s"] // 10 * 10).astype(int))
                line = alt.Chart(tl).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("minute:O", title="Début de la tranche de 10 s (s)"),
                    y=alt.Y("count():Q", title="Véhicules", stack=True),
                    color=alt.Color("class_name:N", title="Classe", scale=ui.class_scale(sorted(tl["class_name"].unique()))),
                    tooltip=["minute", "class_name", "count()"])
                st.altair_chart(ui.style_chart(line, 220), width="stretch")
        with tab2:
            if has_speed:
                ui.section("Distribution des vitesses au franchissement")
                hist = alt.Chart(events.dropna(subset=["speed_kmh"])).mark_bar(
                    cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("speed_kmh:Q", bin=alt.Bin(maxbins=20), title="km/h"),
                    y=alt.Y("count():Q", title="Véhicules"), color=alt.Color("direction:N", title="Sens"))
                st.altair_chart(ui.style_chart(hist, 280), width="stretch")
                box = alt.Chart(events.dropna(subset=["speed_kmh"])).mark_boxplot(size=28, extent="min-max").encode(
                    x=alt.X("class_name:N", title="Classe"), y=alt.Y("speed_kmh:Q", title="km/h"),
                    color=alt.Color("class_name:N", legend=None,
                                    scale=ui.class_scale(sorted(events["class_name"].unique()))))
                st.altair_chart(ui.style_chart(box, 260), width="stretch")
            else:
                st.info("Vitesses indisponibles : la scène ne définit pas d'homographie.")
        with tab3:
            st.dataframe(events, width="stretch", hide_index=True)

    ui.section("Alertes à valider par l'opérateur", "aucune sanction automatique")
    if viol.empty:
        st.markdown(ui.badge("Aucune alerte", "ok"), unsafe_allow_html=True)
    else:
        st.caption("Le système ne sanctionne rien : chaque alerte doit être vérifiée sur le clip "
                   "avant toute transmission (coût élevé d'une fausse alerte).")
        for i, row in viol.iterrows():
            with st.expander(f"#{i + 1} — {row['type']} à {row['timestamp_s']:.1f} s — piste {row['track_id']} "
                             f"({row['class_name']})", icon=":material/warning:"):
                if isinstance(row.get("note"), str) and row["note"]:
                    st.info(f"Alerte {row['note']} : le véhicule était masqué au moment du franchissement, "
                            "vérifiez attentivement le clip.", icon=":material/visibility_off:")
                if isinstance(row.get("clip_path"), str) and row["clip_path"]:
                    clip = Path(row["clip_path"])
                    if not clip.exists():   # résultats déplacés / produits sur une autre machine
                        clip = run / "clips" / clip.name.replace("\\", "/").split("/")[-1]
                    show_video(clip, f"clip {i + 1}")
                st.radio("Décision", ["À vérifier", "Confirmée", "Rejetée (fausse alerte)"], key=f"dec_{run}_{i}",
                         horizontal=True)

    if (run / "annotated.mp4").exists():
        ui.section("Vidéo annotée")
        show_video(run / "annotated.mp4")


# ============================================================================ page 3
def page_evaluation() -> None:
    ui.hero("Étape 3", "Évaluation — critère d'acceptation",
            "Comparez le système à la vérité terrain et à la baseline : WAPE par tranche de 15 min, F1 des "
            "franchissements, précision des alertes, vitesse de traitement.")
    cfg = load_config()
    csvs = sorted((ROOT / "annotations").rglob("*.csv")) + sorted((ROOT / "data").rglob("*gt*.csv"))
    runs = list_runs()
    if not csvs or not runs:
        st.info("Il faut un fichier de vérité terrain (annotations/) et au moins une analyse.")
        return
    none = [None]
    with st.container(border=True):
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Vérité terrain**")
            gt_path = st.selectbox("Comptages", csvs, format_func=lambda p: str(p.relative_to(ROOT)),
                                   index=next((i for i, p in enumerate(csvs) if "gt_counts" in p.name), 0))
            viol_path = st.selectbox("Infractions (optionnel)", none + csvs,
                                     format_func=lambda p: "—" if p is None else str(p.relative_to(ROOT)))
            speed_path = st.selectbox("Vitesses de référence (optionnel)", none + csvs,
                                      format_func=lambda p: "—" if p is None else str(p.relative_to(ROOT)))
            man_path = st.selectbox("Manifeste jour/nuit, réglage/test (optionnel)", none + csvs,
                                    format_func=lambda p: "—" if p is None else str(p.relative_to(ROOT)))
        with b:
            st.markdown("**Systèmes comparés**")
            sys_runs = st.multiselect("Résultats du système", runs, format_func=run_label,
                                      default=[r for r in runs if "yolo" in run_label(r)][:1])
            base_runs = st.multiselect("Résultats de la baseline", runs, format_func=run_label,
                                       default=[r for r in runs if "baseline" in run_label(r)][:1])
            go = st.button("Évaluer", type="primary", icon=":material/fact_check:", width="stretch",
                           disabled=not sys_runs)
    if not go:
        return
    th = cfg["acceptance"]
    try:
        gt = load_csv(gt_path, ["video", "line_id", "direction", "timestamp_s"])
        gv = load_csv(viol_path, ["video", "type", "timestamp_s"]) if viol_path else None
        gs = load_csv(speed_path, ["video", "line_id", "timestamp_s", "speed_kmh"]) if speed_path else None
        man = load_csv(man_path, ["video"]) if man_path else None
        interval, tol = cfg["aggregation"]["interval_s"], th["tolerance_s"]
        system = full_report(sys_runs, gt, interval, tol, False, man, "test", gv, gs)
        baseline = full_report(base_runs, gt, interval, tol, False, man, "test", gv, None) if base_runs else None
    except Exception as exc:  # message lisible pour l'utilisateur
        st.error(f"Évaluation impossible : {exc}")
        return
    crits = acceptance(system, th, baseline)
    decided = [c["ok"] for c in crits if c["ok"] is not None]
    ok = bool(decided) and all(decided)
    n_ok = sum(1 for c in crits if c["ok"])
    c = st.columns(3)
    ui.kpi(c[0], "Verdict", "ACCEPTÉ" if ok else "NON ACCEPTÉ", "✅" if ok else "❌", "critère d'acceptation",
           ui.GREEN if ok else ui.RED)
    ui.kpi(c[1], "Critères atteints", f"{n_ok} / {len(decided)}", "🎯", f"{len(crits) - len(decided)} non décidé(s)")
    ui.kpi(c[2], "Vidéos évaluées", len(sys_runs), "🎞️", "jeu de test")
    ui.section("Détail des critères")
    df = pd.DataFrame(crits)
    df["résultat"] = df["ok"].map({True: "✅ atteint", False: "❌ non atteint", None: "— n/d"})
    st.dataframe(df[["critere", "valeur", "condition", "résultat"]], width="stretch", hide_index=True,
                 column_config={"critere": "Critère", "valeur": "Valeur", "condition": "Condition",
                                "résultat": "Résultat"})
    md = report_markdown(system, crits, baseline)
    st.session_state["last_eval_md"] = md          # l'assistant IA peut l'utiliser
    with st.expander("Rapport détaillé (Markdown)", icon=":material/description:"):
        st.markdown(md)
    st.download_button("Télécharger le rapport .md", md, "evaluation_report.md", icon=":material/download:")


# ============================================================================ page 4 : RAG
@st.cache_resource(show_spinner=False)
def get_engine(run_key: str, fingerprint: tuple, use_emb: bool, embed_provider: str = "ollama") -> rag.RagEngine:
    return rag.RagEngine(ROOT, Path(run_key) if run_key else None, use_embeddings=use_emb,
                         embed_provider=embed_provider)


def _fingerprint(run: Path | None) -> tuple:
    files = list(ROOT.glob("README.md")) + list(ROOT.glob("docs/*.md")) + list(ROOT.glob("reports/**/*.md"))
    if run:
        files += list(run.glob("*.csv")) + list(run.glob("*.json"))
    return tuple(sorted((str(f), f.stat().st_mtime) for f in files if f.exists()))


SUGGESTIONS = [
    "Combien de véhicules ont été comptés, par classe ?",
    "Y a-t-il des alertes de feu rouge à valider ?",
    "Comment la vitesse est-elle calculée ?",
    "Quel est le critère d'acceptation du système ?",
    "Pourquoi comparer YOLO à la baseline MOG2 ?",
    "Comment fine-tuner le modèle sur nos vidéos ?",
]


def page_assistant() -> None:
    ui.hero("Assistant IA · RAG", "Posez vos questions au système",
            "Le chatbot recherche les passages pertinents dans la documentation du projet et dans les résultats "
            "de l'analyse sélectionnée, puis un LLM (ChatGPT ou Ollama en local) rédige une réponse sourcée.",
            ["Recherche hybride BM25 + embeddings", "Fusion RRF", "Réponses citées [n]", "ChatGPT ou 100 % local"])

    models = ollama_status()
    key_ok = has_openai_key()
    chat_models = ([CHATGPT] if key_ok else []) + rag.chat_models(models)
    has_ollama_embed = any(rag.EMBED_MODEL.split(":")[0] in m for m in models)
    has_embed = key_ok or has_ollama_embed
    runs = list_runs()

    left, right = st.columns([2.3, 1], gap="large")
    with right:
        with st.container(border=True):
            st.markdown("**Contexte**")
            run = run_picker(runs, "Analyse interrogée", key="rag_run") if runs else None
            st.markdown("**Modèle de langage**")
            opts = chat_models + ["Sans LLM (extractif)"]
            model = st.selectbox("LLM", opts, label_visibility="collapsed")
            if model == CHATGPT:
                st.caption("Les passages récupérés et la question sont envoyés à l'API OpenAI "
                           "(hors de la machine). Pour du 100 % local, choisissez un modèle Ollama.")
            elif not key_ok:
                st.caption("ChatGPT : ajoutez votre clé dans `.streamlit/secrets.toml` "
                           "(`OPENAI_API_KEY = \"sk-...\"`) puis rechargez la page.")
            if not chat_models:
                st.caption("Aucun LLM disponible : réponses extractives (phrases les plus pertinentes).")
            use_emb = st.toggle("Recherche sémantique (embeddings)", value=has_embed, disabled=not has_embed,
                                help=f"OpenAI {rag.OPENAI_EMBED_MODEL} si la clé est configurée, "
                                     f"sinon Ollama {rag.EMBED_MODEL}")
            embed_provider = "openai" if key_ok and (model == CHATGPT or not has_ollama_embed) else "ollama"
            k = st.slider("Passages récupérés (top-k)", 2, 10, 5)
            if st.button("Nouvelle conversation", icon=":material/refresh:", width="stretch"):
                st.session_state["chat"] = []
                st.rerun()
        with st.spinner("Indexation des documents…"):
            run_key = str(run) if run else ""
            engine = get_engine(run_key, _fingerprint(run), bool(use_emb), embed_provider)
        n_doc = sum(1 for c in engine.chunks if c.kind != "run")
        n_run = sum(1 for c in engine.chunks if c.kind == "run")
        st.markdown(f'<div class="card" style="margin-top:.8rem;font-size:.85rem">'
                    f'<b>Index</b><br>{n_doc} passages de documentation<br>{n_run} fiches de l\'analyse<br>'
                    f'Recherche : {ui.badge(engine.mode, "info")}<br>'
                    f'Génération : {ui.badge(model if model in chat_models else "extractive", "ok" if model in chat_models else "na")}'
                    f'</div>', unsafe_allow_html=True)

    with left:
        history: list[dict] = st.session_state.setdefault("chat", [])
        box = st.container()                       # messages au-dessus, zone de saisie en dessous
        question = st.chat_input("Ex. : combien de camions dans le sens descendant ?")
        question = question or st.session_state.pop("pending_q", None)
        if not history and not question:
            box.markdown("**Suggestions**")
            cols = box.columns(2)
            for i, s in enumerate(SUGGESTIONS):
                if cols[i % 2].button(s, key=f"sug{i}", width="stretch"):
                    st.session_state["pending_q"] = s
                    st.rerun()
        for msg in history:
            with box.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "🚦"):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    _render_sources(msg["sources"], msg.get("meta", ""))

        if not question:
            return
        with box.chat_message("user", avatar="🧑‍💼"):
            st.markdown(question)
        with box.chat_message("assistant", avatar="🚦"):
            t0 = time.time()
            hits = engine.retrieve(question, k=k)
            answer = ""
            if model in chat_models:
                try:
                    msgs = engine.build_messages(question, hits, history)
                    stream = (rag.openai_chat_stream(msgs, openai_key()) if model == CHATGPT
                              else rag.ollama_chat_stream(msgs, model))
                    answer = st.write_stream(stream)
                except Exception as exc:  # clé invalide, quota, Ollama arrêté, modèle absent…
                    st.warning(f"LLM indisponible ({exc}) : réponse extractive.")
                    answer = engine.extractive_answer(question, hits)
                    st.markdown(answer)
            else:
                answer = engine.extractive_answer(question, hits)
                st.markdown(answer)
            sources = [{"rank": h.rank, "label": h.chunk.label, "text": h.chunk.text, "kind": h.chunk.kind,
                        "score": h.score} for h in hits]
            if engine.pinned:
                sources.insert(0, {"rank": 0, "label": "Analyse sélectionnée — synthèse", "text": engine.pinned,
                                   "kind": "run", "score": 0.0})
            meta = f"{len(hits)} passages · {engine.mode} · {time.time() - t0:.1f} s"
            _render_sources(sources, meta)
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer if isinstance(answer, str) else str(answer),
                     "sources": sources, "meta": meta}]


def _render_sources(sources: list[dict], meta: str = "") -> None:
    with st.expander(f"Sources ({len(sources)}) — {meta}", icon=":material/menu_book:"):
        for s in sources:
            tag = "📊" if s["kind"] == "run" else "📄"
            flat = " ".join(s["text"].split())               # aperçu brut sur une ligne (pas de rendu Markdown)
            flat = flat[:420] + ("…" if len(flat) > 420 else "")
            st.markdown(f'<div class="src"><b>[{s["rank"]}] {tag} {_raw(s["label"])}</b><br>{_raw(flat)}</div>',
                        unsafe_allow_html=True)


def _raw(text: str) -> str:
    """Échappe HTML et Markdown pour afficher un extrait tel quel."""
    out = ui.esc(text)
    for ch, ent in (("*", "&#42;"), ("_", "&#95;"), ("`", "&#96;"), ("|", "&#124;"), ("#", "&#35;"),
                    ("[", "&#91;"), ("]", "&#93;"), ("~", "&#126;"), ("$", "&#36;")):
        out = out.replace(ch, ent)
    return out


# ============================================================================ navigation
sidebar_status()
nav = st.navigation({
    "Tableau de bord": [st.Page(page_accueil, title="Vue d'ensemble", icon=":material/dashboard:", default=True),
                        st.Page(page_analyse, title="Analyser une vidéo", icon=":material/videocam:", url_path="analyse"),
                        st.Page(page_resultats, title="Résultats", icon=":material/monitoring:", url_path="resultats"),
                        st.Page(page_evaluation, title="Évaluation", icon=":material/verified:", url_path="evaluation")],
    "Intelligence": [st.Page(page_assistant, title="Assistant IA (RAG)", icon=":material/smart_toy:",
                             url_path="assistant")],
})
nav.run()

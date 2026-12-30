"""Assistant IA (RAG) : questions en langage naturel sur la méthode et sur les résultats.

Le moteur est celui du projet (``vehicle_counter.rag``) : recherche hybride BM25 + embeddings dans la
documentation et dans les fichiers d'une analyse (ou d'une session caméra), puis réponse rédigée par
ChatGPT (clé API) ou par un modèle Ollama local, avec les sources citées [n]. Sans modèle de langage,
la réponse est extractive (les phrases les plus pertinentes des passages trouvés).
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path

from flask import Blueprint, Response, abort, current_app, render_template, request, stream_with_context
from flask_login import current_user, login_required

from ..extensions import db
from ..models import Analysis, AnalysisStatus, LiveSession

bp = Blueprint("assistant", __name__, url_prefix="/assistant")

EXTRACTIVE = "extractif"
CHATGPT = "chatgpt"
SUGGESTIONS = [
    "Combien de véhicules ont été comptés, par classe ?",
    "Y a-t-il des alertes de feu rouge à valider ?",
    "Comment la vitesse est-elle calculée ?",
    "Quel est le critère d'acceptation du système ?",
    "Pourquoi comparer YOLO à la baseline MOG2 ?",
    "Comment fonctionne la caméra en direct ?",
]

_engines: "OrderedDict[tuple, object]" = OrderedDict()
_engines_lock = threading.Lock()


def _root() -> Path:
    return Path(current_app.config["PIPELINE_CONFIG"]).resolve().parents[1]


def _fingerprint(root: Path, run: Path | None) -> tuple:
    files = list(root.glob("README.md")) + list(root.glob("docs/*.md")) + list(root.glob("docs/adr/*.md")) \
        + list(root.glob("reports/**/*.md"))
    if run:
        files += list(run.glob("*.csv")) + list(run.glob("*.json"))
    return tuple(sorted((str(f), f.stat().st_mtime) for f in files if f.exists()))


def get_engine(run: Path | None, use_embeddings: bool, provider: str):
    """Index mis en cache (quelques index au plus) ; reconstruit si un document ou un résultat change."""
    from vehicle_counter import rag

    root = _root()
    key = (str(run or ""), _fingerprint(root, run), use_embeddings, provider)
    with _engines_lock:
        if key in _engines:
            _engines.move_to_end(key)
            return _engines[key]
        engine = rag.RagEngine(root, run, use_embeddings=use_embeddings, embed_provider=provider)
        _engines[key] = engine
        while len(_engines) > 4:
            _engines.popitem(last=False)
        return engine


def _contexts() -> list[dict]:
    """Analyses terminées et sessions caméra que l'utilisateur a le droit d'interroger."""
    qa = Analysis.query.filter_by(status=AnalysisStatus.DONE)
    qs = LiveSession.query.filter_by(status="terminee")
    if not current_user.is_admin:
        qa = qa.filter_by(user_id=current_user.id)
        qs = qs.filter_by(user_id=current_user.id)
    out = []
    for a in qa.order_by(Analysis.created_at.desc()).limit(30):
        out.append({"value": f"analyse:{a.id}", "group": "Analyses",
                    "label": f"{a.video.original_name} (analyse {a.id}, {a.n_events} véhicules)"})
    for s in qs.order_by(LiveSession.started_at.desc()).limit(15):
        out.append({"value": f"camera:{s.id}", "group": "Sessions caméra",
                    "label": f"{s.source_label} ({s.started_at:%d/%m %H:%M}, {s.n_events} véhicules)"})
    return out


def _run_dir(context: str) -> Path | None:
    """Dossier de résultats du contexte choisi, après contrôle des droits."""
    if not context:
        return None
    kind, _, ident = context.partition(":")
    if not ident.isdigit():
        abort(400)
    model = {"analyse": Analysis, "camera": LiveSession}.get(kind)
    obj = db.session.get(model, int(ident)) if model else None
    if obj is None:
        abort(404)
    if obj.user_id != current_user.id and not current_user.is_admin:
        abort(403)
    if not obj.out_dir or not Path(obj.out_dir).exists():
        abort(404)
    return Path(obj.out_dir)


def _llm_options() -> tuple[list[dict], bool, bool]:
    from vehicle_counter import rag

    key_ok = bool(rag.openai_api_key(_root()))
    models = rag.ollama_models()
    opts = []
    if key_ok:
        opts.append({"value": CHATGPT, "label": f"ChatGPT ({rag.OPENAI_MODEL})"})
    opts += [{"value": f"ollama:{m}", "label": f"Ollama, {m} (local)"} for m in rag.chat_models(models)]
    opts.append({"value": EXTRACTIVE, "label": "Sans modèle de langage (extraits)"})
    has_ollama_embed = any(rag.EMBED_MODEL.split(":")[0] in m for m in models)
    return opts, key_ok, has_ollama_embed


@bp.route("/")
@login_required
def index():
    llms, key_ok, has_ollama_embed = _llm_options()
    contexts = _contexts()
    return render_template("assistant/index.html", llms=llms, key_ok=key_ok, contexts=contexts,
                           embeddings_available=key_ok or has_ollama_embed, has_ollama_embed=has_ollama_embed,
                           suggestions=SUGGESTIONS,
                           selected=request.args.get("contexte") or (contexts[0]["value"] if contexts else ""))


@bp.route("/question", methods=["POST"])
@login_required
def question():
    from vehicle_counter import rag

    data = request.get_json(silent=True) or {}
    q = str(data.get("question", "")).strip()
    if not q:
        return {"error": "Posez une question."}, 400
    if len(q) > 1000:
        return {"error": "Question trop longue (1000 caractères au plus)."}, 400
    run = _run_dir(str(data.get("context", "")))
    model = str(data.get("model", EXTRACTIVE))
    k = min(10, max(2, int(data.get("k", 5) or 5)))
    history = [{"role": m.get("role"), "content": str(m.get("content", ""))[:1500]}
               for m in (data.get("history") or [])[-4:]
               if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    root = _root()
    key = rag.openai_api_key(root)
    use_emb = bool(data.get("embeddings"))
    provider = "openai" if key and (model == CHATGPT or not data.get("ollama_embed")) else "ollama"

    def generate():
        t0 = time.time()
        engine = get_engine(run, use_emb, provider)
        n_doc = sum(1 for c in engine.chunks if c.kind != "run")
        n_run = sum(1 for c in engine.chunks if c.kind == "run")
        yield json.dumps({"type": "meta", "mode": engine.mode, "n_doc": n_doc, "n_run": n_run}) + "\n"
        role = "admin" if current_user.is_admin else "utilisateur"
        hits = engine.retrieve(q, k=k, role=role)
        answered = False
        if not engine.is_relevant(hits):
            # rien d'assez proche : on ne demande rien au modèle (il inventerait), réponse fixe
            yield json.dumps({"type": "token", "text": rag.PAS_TROUVE}) + "\n"
            yield json.dumps({"type": "sources", "items": [],
                              "meta": f"aucun passage pertinent, recherche {engine.mode}, "
                                      f"{time.time() - t0:.1f} s"}) + "\n"
            return
        full: list[str] = []
        if model != EXTRACTIVE:
            try:
                msgs = engine.build_messages(q, hits, history)
                if model == CHATGPT:
                    if not key:
                        raise RuntimeError("aucune clé OpenAI configurée")
                    stream = rag.openai_chat_stream(msgs, key)
                elif model.startswith("ollama:"):
                    stream = rag.ollama_chat_stream(msgs, model.split(":", 1)[1])
                else:
                    raise RuntimeError("modèle inconnu")
                for piece in stream:
                    answered = True
                    full.append(piece)
                    yield json.dumps({"type": "token", "text": piece}) + "\n"
                valides = {h.rank for h in hits} | ({0} if engine.pinned else set())
                _, _, retirees = rag.verifier_citations("".join(full), valides)
                if retirees:
                    yield json.dumps({"type": "notice", "text": "Citations sans passage correspondant, à ignorer : "
                                      + ", ".join(f"[{n}]" for n in retirees)}) + "\n"
            except Exception as exc:                     # clé invalide, quota, Ollama arrêté, modèle absent…
                if not answered:
                    yield json.dumps({"type": "notice",
                                      "text": f"Modèle de langage indisponible ({exc}). Réponse par extraits."}) + "\n"
        if not answered:
            yield json.dumps({"type": "token", "text": engine.extractive_answer(q, hits)}) + "\n"
        sources = [{"rank": h.rank, "label": h.chunk.label, "kind": h.chunk.kind,
                    "text": " ".join(h.chunk.text.split())[:480]} for h in hits]
        if engine.pinned:
            sources.insert(0, {"rank": 0, "label": "Analyse sélectionnée, synthèse", "kind": "run",
                               "text": " ".join(engine.pinned.split())[:480]})
        yield json.dumps({"type": "sources", "items": sources,
                          "meta": f"{len(hits)} passages, recherche {engine.mode}, {time.time() - t0:.1f} s"}) + "\n"

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

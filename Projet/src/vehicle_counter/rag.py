"""Assistant RAG (Retrieval-Augmented Generation) du tableau de bord.

Le chatbot répond aux questions de l'ingénieur trafic en s'appuyant sur deux sources :

1. **la documentation du projet** : README, étude de conception, protocole de fine-tuning,
   rapports d'évaluation, configuration (``config/default.yaml``, scènes) ;
2. **les résultats d'une analyse** (``outputs/<méthode>/<vidéo>/``) : comptages, vitesses,
   alertes, performances. Ils sont convertis en fiches texte factuelles, donc interrogeables
   en langage naturel (« combien de camions vers le nord ? »).

Chaîne :

    question ─► recherche hybride  BM25 (lexical, sans dépendance)
                                   + embeddings Ollama (sémantique, optionnel)
                                   ─► fusion RRF ─► top-k passages
              ─► prompt « réponds uniquement à partir du contexte, cite [n] »
              ─► LLM local Ollama (streaming)  ─► réponse + sources
              (sans Ollama : réponse extractive, les meilleures phrases des passages)

Deux moteurs de génération au choix :
* **ChatGPT (API OpenAI)** — utilisé en priorité si une clé est configurée (voir ``openai_api_key``) ;
  plus rapide et plus fluide qu'un LLM local sur CPU, mais les passages envoyés quittent la machine ;
* **Ollama (local)** — aucune donnée ne quitte la machine (cohérent avec la loi 09-08).
Aucune dépendance supplémentaire : la bibliothèque standard + pandas suffisent.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "nomic-embed-text")
# API OpenAI (ChatGPT) : la clé n'est JAMAIS écrite dans le code (voir openai_api_key)
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
# modèles de chat préférés, du plus adapté au CPU au plus gros
DEFAULT_CHAT_MODEL = os.environ.get("RAG_CHAT_MODEL", "qwen3.5:9b")
PREFERRED_CHAT_MODELS = (DEFAULT_CHAT_MODEL, "qwen3.5", "qwen3", "qwen2.5:3b", "llama3.2:3b", "llama3.2", "qwen2.5", "mistral", "llama3.1", "gemma2")


# ============================================================================ passages
@dataclass
class Chunk:
    """Un passage indexé."""

    text: str
    source: str            # chemin relatif ou « analyse : … »
    title: str             # titre de section (fil d'Ariane)
    kind: str = "doc"      # "doc" | "run" | "config"
    tokens: list[str] = field(default_factory=list, repr=False)

    @property
    def label(self) -> str:
        return f"{self.source} — {self.title}" if self.title else self.source


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def chunk_markdown(text: str, source: str, max_chars: int = 1100, kind: str = "doc") -> list[Chunk]:
    """Découpe un Markdown par sections (titres), puis par paragraphes si une section est trop longue.

    Chaque passage garde le fil d'Ariane des titres (« Installation › Vérification »), ce qui
    améliore la recherche et la lisibilité des sources. Les blocs de code ne sont jamais coupés
    au milieu d'une ligne de titre factice (``# commentaire`` dans un bloc ```bash```).
    """
    chunks: list[Chunk] = []
    path: list[str] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if len(body) < 40:
            return
        title = " › ".join(path)
        for part in _split_long(body, max_chars):
            chunks.append(Chunk(text=part, source=source, title=title, kind=kind))

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return chunks


def _split_long(body: str, max_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", body):
        if cur and len(cur) + len(para) > max_chars:
            parts.append(cur.strip())
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        parts.append(cur.strip())
    return parts


# ============================================================================ sources
def knowledge_chunks(root: Path) -> list[Chunk]:
    """Documentation, rapports et configuration du projet."""
    root = Path(root)
    files: list[Path] = []
    for pattern in ("README.md", "docs/*.md", "reports/**/*.md", "models/README.md"):
        files += sorted(root.glob(pattern))
    chunks: list[Chunk] = []
    for f in dict.fromkeys(files):
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        chunks += chunk_markdown(text, f.relative_to(root).as_posix())

    cfg = root / "config" / "default.yaml"
    if cfg.exists():
        text = cfg.read_text(encoding="utf-8")
        # un bloc par clé de premier niveau, avec les commentaires qui la précèdent
        for block in re.split(r"\n(?=(?:#[^\n]*\n)*[A-Za-z_]+:)", text):
            if len(block.strip()) > 30:
                keys = re.findall(r"^([A-Za-z_]+):", block, flags=re.M)
                key = keys[0] if keys else block.strip("# \n")[:30]
                chunks.append(Chunk(text=block.strip(), source="config/default.yaml",
                                    title=f"paramètres « {key} »", kind="config"))

    # docstrings des modules : expliquent le « comment » (vitesse, feu, comptage…)
    for mod in sorted((root / "src" / "vehicle_counter").glob("*.py")):
        doc = _module_docstring(mod)
        if doc and len(doc) > 60 and mod.stem not in ("__init__", "rag"):
            for part in _split_long(doc, 1100):
                chunks.append(Chunk(text=part, source=f"src/vehicle_counter/{mod.name}",
                                    title=f"module {mod.stem}", kind="doc"))

    for scene in sorted((root / "config" / "scenes").glob("*.json")):
        try:
            d = json.loads(scene.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        chunks.append(Chunk(text=scene_text(d, scene.stem), source=f"config/scenes/{scene.name}",
                            title="scène", kind="config"))
    return chunks


def _module_docstring(path: Path) -> str:
    import ast
    try:
        return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return ""


def scene_text(d: dict, name: str = "") -> str:
    lines = [f"Scène « {d.get('name', name)} »."]
    if d.get("description"):
        lines.append(str(d["description"]))
    for ln in d.get("counting_lines", []):
        lines.append(f"Ligne de comptage {ln.get('id')} : sens positif « {ln.get('pos_name')} », "
                     f"sens négatif « {ln.get('neg_name')} ».")
    if d.get("stop_line"):
        lines.append(f"Ligne d'arrêt « {d['stop_line'].get('id')} » utilisée pour détecter le franchissement au feu rouge.")
    tl = d.get("traffic_light") or {}
    if tl:
        det = {"hsv": "lecture de la couleur des lampes (HSV) dans une zone de l'image",
               "cycle": "plan de feux connu (cycle périodique)",
               "intervals": "intervalles de rouge saisis à la main"}.get(tl.get("mode"), tl.get("mode"))
        extra = f", cycle {tl['cycle_s']} s, rouge {tl.get('red_duration_s')} s" if tl.get("mode") == "cycle" else ""
        lines.append(f"Feu tricolore détecté par {det}{extra}.")
    lines.append("Homographie définie : vitesses en km/h disponibles." if d.get("homography")
                 else "Pas d'homographie : vitesses indisponibles.")
    if d.get("speed_limit_kmh"):
        lines.append(f"Limitation de vitesse : {d['speed_limit_kmh']} km/h.")
    return "\n".join(lines)


def _fmt(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def run_summary(run_dir: Path) -> str:
    """Fiche de synthèse d'une analyse (toujours fournie au LLM quand une analyse est sélectionnée)."""
    return "\n\n".join(c.text for c in run_chunks(run_dir)[:2])


def run_chunks(run_dir: Path) -> list[Chunk]:
    """Transforme les sorties d'une analyse en fiches texte factuelles et chiffrées."""
    run_dir = Path(run_dir)
    name = run_dir.name
    src = f"analyse : {run_dir.parent.name}/{name}"
    meta = _read_json(run_dir / "run_meta.json")
    ev = _read_csv(run_dir / "events.csv")
    cnt = _read_csv(run_dir / "counts_15min.csv")
    vi = _read_csv(run_dir / "violations.csv")
    out: list[Chunk] = []

    # --- 1. synthèse globale
    info = meta.get("video_info", {})
    s = [f"Synthèse de l'analyse de la vidéo « {meta.get('video_name', name)} »."]
    s.append(f"Méthode : {meta.get('tracker', meta.get('method', '?'))}. "
             f"Scène : {meta.get('scene', {}).get('name', '?')}.")
    if info:
        s.append(f"Durée de la vidéo : {_fmt(info.get('duration_s', 0))} s, {info.get('frames', '?')} images, "
                 f"{_fmt(info.get('fps', 0))} img/s, résolution {info.get('width')}×{info.get('height')}.")
    s.append(f"Nombre total de véhicules comptés (franchissements de ligne) : {len(ev)}.")
    s.append(f"Nombre total d'alertes (infractions à valider) : {len(vi)}.")
    if len(ev):
        by_cls = ev["class_name"].value_counts()
        s.append("Répartition par classe : " + ", ".join(f"{k} = {v}" for k, v in by_cls.items()) + ".")
        by_dir = ev.groupby(["line_id", "direction"]).size()
        s.append("Répartition par ligne et sens : " +
                 ", ".join(f"ligne {l} sens {d} = {v}" for (l, d), v in by_dir.items()) + ".")
        sp = ev["speed_kmh"].dropna() if "speed_kmh" in ev else pd.Series(dtype=float)
        if len(sp):
            s.append(f"Vitesse au franchissement : médiane {_fmt(sp.median())} km/h, moyenne {_fmt(sp.mean())} km/h, "
                     f"minimum {_fmt(sp.min())} km/h, maximum {_fmt(sp.max())} km/h.")
        if "timestamp_s" in ev and info.get("duration_s"):
            debit = len(ev) / info["duration_s"] * 3600
            s.append(f"Débit équivalent : environ {debit:.0f} véhicules par heure.")
    if meta:
        s.append(f"Performance de traitement : {meta.get('processing_fps', '?')} img/s, "
                 f"soit {meta.get('realtime_factor', '?')}× le temps réel "
                 f"(1 image analysée sur {meta.get('stride', 1)}).")
        w = meta.get("config", {}).get("model", {})
        if w:
            s.append(f"Modèle : {w.get('weights')} (imgsz {w.get('imgsz')}, seuil de confiance {w.get('conf')}, "
                     f"suivi {w.get('tracker')}).")
        if meta.get("created_at"):
            s.append(f"Analyse réalisée le {meta['created_at']}.")
    out.append(Chunk(text="\n".join(s), source=src, title="synthèse", kind="run"))

    # --- 2. détail classe × ligne × sens + vitesses par classe
    if len(ev):
        d = ["Comptage détaillé par classe, ligne et sens :"]
        for (cls, l, dr), v in ev.groupby(["class_name", "line_id", "direction"]).size().items():
            d.append(f"- {cls} : {v} sur la ligne {l}, sens {dr}")
        if "speed_kmh" in ev and ev["speed_kmh"].notna().any():
            d.append("Vitesse médiane par classe :")
            for cls, v in ev.groupby("class_name")["speed_kmh"].median().dropna().items():
                d.append(f"- {cls} : {_fmt(v)} km/h")
        if "confidence" in ev:
            d.append(f"Confiance moyenne de détection : {_fmt(ev['confidence'].mean() * 100)} %.")
        out.append(Chunk(text="\n".join(d), source=src, title="comptages détaillés", kind="run"))

    # --- 3. tranches de 15 min
    if len(cnt):
        col = "interval_start" if "interval_start" in cnt else "interval_start_s"
        t = ["Comptages par tranche de 15 minutes (donnée utilisée pour régler le plan de feux) :"]
        for start, g in cnt.groupby(col):
            lab = start if col == "interval_start" else f"{float(start) / 60:.0f} min"
            det = ", ".join(f"{r.class_name} {r.direction} = {r['count']}" for _, r in g.iterrows())
            t.append(f"- tranche débutant à {lab} : total {int(g['count'].sum())} ({det})")
        out.append(Chunk(text="\n".join(t), source=src, title="tranches de 15 min", kind="run"))

    # --- 4. alertes
    if len(vi):
        a = [f"Liste des {len(vi)} alertes détectées (à confirmer par l'opérateur sur le clip) :"]
        for i, r in vi.iterrows():
            extra = ""
            if pd.notna(r.get("speed_kmh")):
                extra += f", vitesse {_fmt(float(r['speed_kmh']))} km/h"
            if pd.notna(r.get("red_elapsed_s")):
                extra += f", {_fmt(float(r['red_elapsed_s']))} s après le passage au rouge"
            a.append(f"- alerte {i + 1} : {r['type']} à {_fmt(float(r['timestamp_s']))} s, "
                     f"piste {r['track_id']} ({r['class_name']}){extra}")
        by_type = vi["type"].value_counts()
        a.append("Par type : " + ", ".join(f"{k} = {v}" for k, v in by_type.items()) + ".")
    else:
        a = ["Aucune alerte (ni feu rouge ni excès de vitesse) n'a été détectée dans cette analyse."]
    out.append(Chunk(text="\n".join(a), source=src, title="alertes", kind="run"))

    # --- 5. scène
    if meta.get("scene"):
        out.append(Chunk(text=scene_text(meta["scene"]), source=src, title="scène utilisée", kind="run"))
    return out


def _read_csv(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


# ============================================================================ BM25
_STOP = set("""a au aux avec ce ces cet cette d dans de des du elle en est et etre il ils je la le les leur
lui ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te
tes toi ton tu un une vos votre vous y c l n s t j m quel quelle quels quelles comment combien est-ce
ont sont fait faire peut ete etait etre avoir avez ai as quoi donne donner moi dis the of and to in is for on with what how""".split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[._][a-z0-9]+)*", normalize(text))
    out = []
    for t in toks:
        if t in _STOP or len(t) < 2 and not t.isdigit():
            continue
        if len(t) > 4 and t.endswith(("s", "x")) and not t.endswith("ss"):
            t = t[:-1]                       # pluriel → singulier (camions → camion)
        out.append(t)
    return out


class BM25:
    """Okapi BM25 (k1 = 1,5 ; b = 0,75), implémentation pure Python."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.n = len(docs)
        self.avgdl = sum(map(len, docs)) / self.n if self.n else 0.0
        self.tf = [Counter(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        res = []
        for tf, d in zip(self.tf, self.docs):
            norm = self.k1 * (1 - self.b + self.b * len(d) / (self.avgdl or 1))
            s = 0.0
            for q in query:
                f = tf.get(q)
                if f:
                    s += self.idf.get(q, 0.0) * f * (self.k1 + 1) / (f + norm)
            res.append(s)
        return res


# ============================================================================ Ollama
def _http(path: str, payload: dict | None = None, timeout: float = 60.0, stream: bool = False):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(OLLAMA_URL + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 (URL locale configurable)
    if stream:
        return resp
    with resp:
        return json.loads(resp.read().decode())


def ollama_models(timeout: float = 1.5) -> list[str]:
    """Modèles installés dans Ollama ([] si Ollama n'est pas lancé)."""
    try:
        return sorted(m["name"] for m in _http("/api/tags", timeout=timeout).get("models", []))
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return []


def chat_models(models: Iterable[str]) -> list[str]:
    """Modèles de génération (sans les modèles d'embedding), triés par préférence."""
    chat = [m for m in models if "embed" not in m and "bge" not in m and "minilm" not in m]

    def rank(m: str) -> tuple[int, str]:
        for i, p in enumerate(PREFERRED_CHAT_MODELS):
            if m == p or m.startswith(p + ":") or m.split(":")[0] == p.split(":")[0] and p in m:
                return i, m
        return len(PREFERRED_CHAT_MODELS), m

    return sorted(chat, key=rank)


def ollama_embed(texts: list[str], model: str = EMBED_MODEL, timeout: float = 120.0) -> list[list[float]] | None:
    try:
        r = _http("/api/embed", {"model": model, "input": texts}, timeout=timeout)
        emb = r.get("embeddings")
        return emb if emb and len(emb) == len(texts) else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ollama_chat_stream(messages: list[dict], model: str, temperature: float = 0.1,
                       timeout: float = 600.0) -> Iterator[str]:
    """Génère la réponse morceau par morceau (pour ``st.write_stream``).

    Les modèles « raisonneurs » (Qwen 3 / 3.5…) : le raisonnement est désactivé (``think: false``),
    ce qui accélère nettement la réponse sur CPU ; un éventuel bloc <think>…</think> est filtré.
    """
    payload = {"model": model, "messages": messages, "stream": True, "think": False,
               "options": {"temperature": temperature, "num_ctx": 8192}}
    try:
        resp = _http("/api/chat", payload, timeout=timeout, stream=True)
    except urllib.error.HTTPError:          # modèle ou version d'Ollama sans option « think »
        payload.pop("think")
        resp = _http("/api/chat", payload, timeout=timeout, stream=True)
    in_think = False
    with resp:
        for line in resp:
            if not line.strip():
                continue
            msg = json.loads(line.decode())
            if msg.get("error"):
                raise RuntimeError(msg["error"])
            piece = msg.get("message", {}).get("content", "")
            while piece:
                if in_think:
                    end = piece.find("</think>")
                    if end < 0:
                        piece = ""
                    else:
                        in_think, piece = False, piece[end + 8:].lstrip()
                else:
                    start = piece.find("<think>")
                    if start < 0:
                        yield piece
                        piece = ""
                    else:
                        if start:
                            yield piece[:start]
                        in_think, piece = True, piece[start + 7:]
            if msg.get("done"):
                break


# ============================================================================ OpenAI (ChatGPT)
def openai_api_key(root: Path | None = None) -> str | None:
    """Clé API OpenAI, cherchée dans cet ordre (jamais dans le code source) :

    1. la variable d'environnement ``OPENAI_API_KEY`` ;
    2. le fichier ``.streamlit/secrets.toml`` du projet : ``OPENAI_API_KEY = "sk-..."`` ;
    3. le fichier ``.env`` du projet : ``OPENAI_API_KEY=sk-...``.

    Les deux fichiers sont exclus de Git (.gitignore) : ne les partagez pas.
    """
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    if root is None:
        return None
    for name in (".streamlit/secrets.toml", ".env"):
        f = Path(root) / name
        try:
            for line in f.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*OPENAI_API_KEY\s*[=:]\s*[\"']?([^\"'\s#]+)", line)
                if m:
                    return m.group(1)
        except (OSError, UnicodeDecodeError):
            continue
    return None


def _openai(path: str, payload: dict, key: str, timeout: float = 120.0, stream: bool = False):
    req = urllib.request.Request(OPENAI_BASE_URL + path, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:      # message lisible : clé invalide, quota épuisé, modèle inconnu…
        try:
            detail = json.loads(exc.read().decode()).get("error", {}).get("message", "")
        except Exception:  # noqa: BLE001
            detail = ""
        raise RuntimeError(f"API OpenAI : erreur {exc.code} {detail}".strip()) from None
    if stream:
        return resp
    with resp:
        return json.loads(resp.read().decode())


def openai_chat_stream(messages: list[dict], key: str, model: str = OPENAI_MODEL,
                       temperature: float = 0.1, timeout: float = 120.0) -> Iterator[str]:
    """Réponse de ChatGPT morceau par morceau (flux SSE de l'API Chat Completions)."""
    resp = _openai("/chat/completions", {"model": model, "messages": messages, "stream": True,
                                         "temperature": temperature}, key, timeout, stream=True)
    with resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            delta = (json.loads(data).get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                yield delta


def openai_embed(texts: list[str], key: str, model: str = OPENAI_EMBED_MODEL) -> list[list[float]] | None:
    try:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            r = _openai("/embeddings", {"model": model, "input": texts[i:i + 128]}, key)
            out += [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
        return out if len(out) == len(texts) else None
    except (RuntimeError, urllib.error.URLError, OSError, ValueError, KeyError):
        return None


# ============================================================================ moteur
@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


SYSTEM_PROMPT = """Tu es l'assistant IA d'un système de comptage de véhicules par vision (YOLO + ByteTrack),
utilisé par un ingénieur trafic au Maroc. Tu réponds en français, de façon précise et concise.

Règles :
- Réponds UNIQUEMENT à partir du CONTEXTE fourni. N'invente aucun chiffre.
- Cite tes sources avec leur numéro entre crochets, par ex. [1] ou [2][3].
- Si le contexte ne contient pas la réponse, dis-le clairement et suggère où chercher.
- Pour les chiffres d'une analyse, reprends exactement les valeurs du contexte.
- Rappelle si nécessaire que les alertes doivent être validées par un opérateur humain."""


def question_intent(question: str) -> tuple[bool, bool]:
    """(porte sur les chiffres de l'analyse ?, demande une explication de fonctionnement ?)"""
    nq = normalize(question)
    explain = re.match(r"\s*(comment|pourquoi|explique|c.est quoi|qu.est.ce|a quoi)", nq) is not None
    data = any(w in nq for w in ("combien", "nombre", "total", "moyenne", "mediane", "maximum", "minimum",
                                 "liste", "y a-t-il", "y a t il", "cette video", "cette analyse", "debit",
                                 "repartition", "resume", "synthese"))
    return data and not explain, explain


class RagEngine:
    """Index hybride (BM25 + embeddings optionnels) sur la documentation et une analyse."""

    def __init__(self, root: Path, run_dir: Path | None = None, use_embeddings: bool = True,
                 embed_provider: str = "ollama"):
        """``embed_provider`` : « ollama » (local) ou « openai » (clé requise, voir openai_api_key)."""
        self.root = Path(root)
        self.embed_provider = embed_provider
        self.run_dir = Path(run_dir) if run_dir else None
        self.chunks: list[Chunk] = knowledge_chunks(self.root)
        self.pinned = ""
        if self.run_dir and (self.run_dir / "events.csv").exists():
            rc = run_chunks(self.run_dir)
            self.chunks = rc + self.chunks
            self.pinned = rc[0].text if rc else ""
        for c in self.chunks:
            c.tokens = tokenize(f"{c.title} {c.title} {c.text}")   # titre pondéré ×2
        self.bm25 = BM25([c.tokens for c in self.chunks])
        self.embeddings: list[list[float]] | None = None
        if use_embeddings:
            self.embeddings = self._embed([f"{c.title}\n{c.text}"[:2000] for c in self.chunks])

    def _embed(self, texts: list[str]) -> list[list[float]] | None:
        if self.embed_provider == "openai":
            key = openai_api_key(self.root)
            return openai_embed(texts, key) if key else None
        return ollama_embed(texts)

    @property
    def mode(self) -> str:
        if not self.embeddings:
            return "lexical (BM25)"
        return f"hybride (BM25 + embeddings {'OpenAI' if self.embed_provider == 'openai' else 'Ollama'})"

    def retrieve(self, question: str, k: int = 5) -> list[Hit]:
        q = tokenize(question)
        bm = self.bm25.scores(q)
        rankings = [sorted(range(len(bm)), key=lambda i: -bm[i])]
        sem = None
        if self.embeddings:
            qe = self._embed([question])
            if qe:
                sem = [_cos(qe[0], e) for e in self.embeddings]
                rankings.append(sorted(range(len(sem)), key=lambda i: -sem[i]))
        # fusion par rangs réciproques (Reciprocal Rank Fusion, k = 60)
        fused: dict[int, float] = {}
        for ranking in rankings:
            for r, i in enumerate(ranking):
                if ranking is rankings[0] and bm[i] <= 0:
                    continue                     # BM25 nul = aucun mot commun
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + r + 1)
        data, explain = question_intent(question)
        for i in fused:
            kind = self.chunks[i].kind
            if data and not explain and kind == "run":
                fused[i] += 0.004
            elif explain and kind != "run":
                fused[i] += 0.004
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.chunks[i], fused[i], r + 1) for r, i in enumerate(order)]

    def build_messages(self, question: str, hits: list[Hit], history: list[dict] | None = None) -> list[dict]:
        ctx = []
        if self.pinned:
            ctx.append("[0] Analyse sélectionnée — synthèse\n" + self.pinned)
        for h in hits:
            ctx.append(f"[{h.rank}] {h.chunk.label}\n{h.chunk.text}")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in (history or [])[-4:]:          # mémoire courte de la conversation
            msgs.append({"role": m["role"], "content": m["content"][:1500]})
        msgs.append({"role": "user", "content": "CONTEXTE :\n\n" + "\n\n---\n\n".join(ctx) +
                     f"\n\nQUESTION : {question}"})
        return msgs

    def extractive_answer(self, question: str, hits: list[Hit], n: int = 4) -> str:
        """Réponse sans LLM : les phrases les plus proches de la question, avec leur source."""
        q = set(tokenize(question))
        data, _ = question_intent(question)
        cands: list[tuple[float, int, str]] = []
        pool = ([(0, self.pinned)] if self.pinned else []) + [(h.rank, h.chunk.text) for h in hits]
        if data and self.pinned:              # question chiffrée : on répond avec les fiches de l'analyse
            pool = [(0, self.pinned)] + [(h.rank, h.chunk.text) for h in hits if h.chunk.kind == "run"]
        for rank, text in pool:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
                sent = sent.strip(" -|")
                if len(sent) < 25 or sent.startswith(("#", "```")) or sent.count("|") > 2:
                    continue
                st = set(tokenize(sent))
                ov = sum(self.bm25.idf.get(t, 1.0) for t in q & st)   # mots rares = plus informatifs
                if ov:
                    cands.append((ov / math.sqrt(len(st) + 1) - 0.01 * rank, rank, sent))
        if not cands:
            return ("Je n'ai pas trouvé d'information pertinente dans la documentation ni dans l'analyse "
                    "sélectionnée. Reformulez la question ou sélectionnez une autre analyse.")
        cands.sort(key=lambda c: -c[0])
        seen, lines = set(), []
        for _, rank, sent in cands:
            if sent in seen:
                continue
            seen.add(sent)
            lines.append(f"- {sent} [{rank}]")
            if len(lines) >= n:
                break
        return "D'après les documents du projet :\n\n" + "\n".join(lines)


def _cos(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0

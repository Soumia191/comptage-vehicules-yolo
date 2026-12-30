"""Commande trafficvision-rag-eval : mesure la recherche de l'assistant (hit@k) et le seuil de pertinence.

    trafficvision-rag-eval                 # hit@1, hit@3, hit@5 sur rag_eval/questions.jsonl
    trafficvision-rag-eval --embeddings    # idem en recherche hybride (Ollama ou OpenAI requis)

hit@k : part des questions dont un passage attendu (fichier source) est parmi les k premiers.
Le script affiche aussi la meilleure couverture de chaque question, dans le corpus et hors corpus :
le seuil COVERAGE_MIN (rag.py) doit écarter les questions hors corpus sans perdre les bonnes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ROOT
from .rag import COVERAGE_MIN, RagEngine


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(engine: RagEngine, questions: list[dict], hors_corpus: list[dict], ks=(1, 3, 5)) -> dict:
    kmax = max(ks)
    rows = []
    for q in questions:
        hits = engine.retrieve(q["question"], k=kmax)
        rangs = [h.rank for h in hits if any(h.chunk.source.startswith(s) for s in q["sources"])]
        rows.append({"question": q["question"], "rang": rangs[0] if rangs else None,
                     "premier": hits[0].chunk.label if hits else "",
                     "couverture": round(max((h.coverage for h in hits), default=0.0), 3)})
    hors = []
    for q in hors_corpus:
        hits = engine.retrieve(q["question"], k=kmax)
        hors.append({"question": q["question"], "couverture": round(max((h.coverage for h in hits), default=0.0), 3),
                     "pertinent": engine.is_relevant(hits)})
    n = len(rows) or 1
    res = {f"hit@{k}": round(sum(1 for r in rows if r["rang"] and r["rang"] <= k) / n, 3) for k in ks}
    res.update({
        "questions": rows,
        "hors_corpus": hors,
        "couverture_min_dans_corpus": min((r["couverture"] for r in rows), default=0.0),
        "couverture_max_hors_corpus": max((h["couverture"] for h in hors), default=0.0),
        "bonnes_ecartees": sum(1 for r in rows if r["couverture"] < COVERAGE_MIN),
        "hors_corpus_acceptees": sum(1 for h in hors if h["pertinent"]),
        "seuil": COVERAGE_MIN,
        "mode": engine.mode,
        "n_passages": len(engine.chunks),
    })
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--questions", default=str(ROOT / "rag_eval" / "questions.jsonl"))
    ap.add_argument("--hors-corpus", default=str(ROOT / "rag_eval" / "hors_corpus.jsonl"))
    ap.add_argument("--embeddings", action="store_true", help="recherche hybride (sinon BM25 seul)")
    ap.add_argument("--json", help="écrire le résultat complet dans ce fichier")
    args = ap.parse_args(argv)

    engine = RagEngine(Path(args.root), use_embeddings=args.embeddings)
    res = evaluate(engine, load_jsonl(Path(args.questions)), load_jsonl(Path(args.hors_corpus)))
    print(f"Recherche {res['mode']}, {res['n_passages']} passages")
    print("  ".join(f"{k} = {res[k]:.0%}" for k in ("hit@1", "hit@3", "hit@5")))
    for r in res["questions"]:
        rang = r["rang"] if r["rang"] else "-"
        print(f"  rang {rang!s:>2}  couverture {r['couverture']:.2f}  {r['question']}")
    for h in res["hors_corpus"]:
        print(f"  hors corpus  couverture {h['couverture']:.2f}  {'ACCEPTÉE' if h['pertinent'] else 'écartée'}"
              f"  {h['question']}")
    print(f"Seuil {res['seuil']} : {res['bonnes_ecartees']} bonne(s) question(s) écartée(s), "
          f"{res['hors_corpus_acceptees']} question(s) hors corpus acceptée(s)")
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

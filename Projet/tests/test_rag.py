"""Tests de l'assistant RAG (sans Ollama : recherche BM25 + réponse extractive)."""
from pathlib import Path

import pandas as pd

from vehicle_counter.rag import BM25, RagEngine, chunk_markdown, question_intent, run_chunks, tokenize


def _project(tmp_path: Path) -> Path:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "methode.md").write_text(
        "# Méthode\n\n## Vitesse\n\nLa vitesse est estimée par homographie image vers sol, "
        "avec une médiane glissante sur une fenêtre de 0,6 s.\n\n## Feu rouge\n\n"
        "Une alerte est produite quand un véhicule franchit la ligne d'arrêt pendant le rouge.\n",
        encoding="utf-8")
    run = tmp_path / "outputs" / "yolo" / "carrefour"
    run.mkdir(parents=True)
    pd.DataFrame({"video": "carrefour", "frame": [1, 2, 3, 4], "timestamp_s": [1.0, 2.0, 3.0, 4.0],
                  "track_id": [1, 2, 3, 4], "line_id": "L1", "direction": ["nord", "nord", "sud", "sud"],
                  "direction_sign": [1, 1, -1, -1], "class_name": ["voiture", "camion", "camion", "bus"],
                  "confidence": 0.8, "speed_kmh": [40.0, 30.0, 35.0, 25.0]}).to_csv(run / "events.csv", index=False)
    pd.DataFrame({"video": "carrefour", "type": ["feu_rouge"], "frame": [3], "timestamp_s": [3.0],
                  "track_id": [3], "class_name": ["camion"], "speed_kmh": [35.0], "light_state": ["red"],
                  "red_elapsed_s": [2.5], "clip_path": [""]}).to_csv(run / "violations.csv", index=False)
    return run


def test_tokenize_accents_pluriels_stopwords():
    assert tokenize("Les Camions détectés à l'arrêt") == ["camion", "detecte", "arret"]


def test_chunk_markdown_garde_le_fil_des_titres():
    chunks = chunk_markdown("# A\n\n## B\n\n" + "texte assez long pour être indexé. " * 3, "x.md")
    assert chunks and chunks[0].title == "A › B"


def test_chunk_markdown_ignore_les_titres_dans_le_code():
    md = "# Install\n\n```bash\n# commentaire\npip install x\n```\n" + "suite du texte explicatif. " * 3
    assert all("commentaire" not in c.title for c in chunk_markdown(md, "r.md"))


def test_bm25_classe_le_bon_document_en_premier():
    bm = BM25([tokenize("vitesse homographie"), tokenize("feu rouge ligne arret")])
    s = bm.scores(tokenize("feu rouge"))
    assert s[1] > s[0] == 0


def test_fiches_de_l_analyse_chiffrees(tmp_path):
    text = "\n".join(c.text for c in run_chunks(_project(tmp_path)))
    assert "Nombre total de véhicules comptés (franchissements de ligne) : 4." in text
    assert "camion = 2" in text
    assert "feu_rouge" in text


def test_intention():
    assert question_intent("Combien de camions ?") == (True, False)
    assert question_intent("Comment est calculée la vitesse ?") == (False, True)


def test_recherche_et_reponse_extractive(tmp_path):
    run = _project(tmp_path)
    eng = RagEngine(tmp_path, run, use_embeddings=False)
    hits = eng.retrieve("Comment est calculée la vitesse ?", k=3)
    assert hits[0].chunk.source == "docs/methode.md" and "Vitesse" in hits[0].chunk.title
    ans = eng.extractive_answer("Combien de camions ont été comptés ?", eng.retrieve("Combien de camions ?"))
    assert "camion" in ans and "[" in ans
    msgs = eng.build_messages("Combien de camions ?", hits)
    assert msgs[0]["role"] == "system" and "CONTEXTE" in msgs[-1]["content"] and "[0]" in msgs[-1]["content"]


def test_cle_openai_lue_dans_secrets_ou_env_jamais_dans_le_code(tmp_path, monkeypatch):
    from vehicle_counter.rag import openai_api_key
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert openai_api_key(tmp_path) is None
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-env\n", encoding="utf-8")
    assert openai_api_key(tmp_path) == "sk-env"
    (tmp_path / ".streamlit").mkdir()
    (tmp_path / ".streamlit" / "secrets.toml").write_text('OPENAI_API_KEY = "sk-secrets"\n', encoding="utf-8")
    assert openai_api_key(tmp_path) == "sk-secrets"          # secrets.toml prioritaire sur .env
    monkeypatch.setenv("OPENAI_API_KEY", "sk-variable")
    assert openai_api_key(tmp_path) == "sk-variable"         # variable d'environnement prioritaire

"""Livraison : Docker, Compose, secrets, versions. Ces tests lisent les fichiers, ils ne lancent pas Docker."""
import re
import tomllib

import pytest
import yaml

import vehicle_counter
from vehicle_counter.config import ROOT


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def pins(name):
    out = {}
    for line in read(name).splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-\[\]]+)==([^\s#]+)", line.strip())
        if m:
            out[m.group(1).split("[")[0].lower()] = m.group(2)
    return out


def test_dockerfile_meme_python_bibliotheques_avant_le_code_ecoute_partout():
    d = read("Dockerfile")
    assert re.search(r"^FROM python:3\.14-slim", d, re.M)
    assert d.index("requirements-docker.txt") < d.index("COPY src")       # cache : bibliothèques d'abord
    assert '"--host", "0.0.0.0"' in d
    assert "USER app" in d
    assert ".env" not in re.sub(r"#.*", "", d)                              # aucun secret copié


@pytest.mark.parametrize("ligne", [".env", "data/", "models/", "*.pt", "mlflow.db", ".dvc/cache/", "instance/"])
def test_dockerignore_laisse_dehors(ligne):
    assert ligne in read(".dockerignore").splitlines()


def test_compose_deux_services_modele_par_volume():
    for name in ("compose.yaml", "deploy/compose.yaml"):
        c = yaml.safe_load(read(name))
        assert set(c["services"]) == {"web", "api"}
        for s in c["services"].values():
            assert s["env_file"] == ".env"                                    # les secrets restent dans .env
            assert set(s.get("environment") or {}) <= {"OLLAMA_HOST"}       # rien de secret en clair
            assert "./models:/app/models:ro" in s["volumes"]
    assert "build" not in yaml.safe_load(read("deploy/compose.yaml"))["services"]["api"]   # image publiée


def test_versions_identiques_entre_poste_et_image():
    poste = {**pins("requirements.txt"), **pins("requirements-web.txt"), **pins("requirements-api.txt")}
    image = pins("requirements-docker.txt")
    assert image and all(poste[k] == v for k, v in image.items() if k in poste)
    assert "torch==" + poste["torch"] in read("Dockerfile")


def test_env_example_sans_vrai_secret():
    for line in read(".env.example").splitlines():
        if re.match(r"^\w*(KEY|PASSWORD)\w*=", line):
            assert "changez-moi" in line, line


@pytest.mark.parametrize("ligne", [".env", "mlflow.db", "logs/", ".dvc/config.local", "instance/"])
def test_gitignore_protege(ligne):
    assert ligne in read(".gitignore").splitlines()


def test_une_seule_version_partout():
    v = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    assert vehicle_counter.__version__ == v
    assert f"Version : {v}" in read("docs/model_card.md")


def test_integration_continue_lance_ruff_et_les_tests():
    ci = ROOT.parent / ".github" / "workflows" / "projet.yml"
    if not ci.exists():
        pytest.skip("hors du dépôt du groupe (le workflow est à la racine du dépôt)")
    jobs = yaml.safe_load(ci.read_text(encoding="utf-8"))["jobs"]
    runs = " ".join(s.get("run", "") for s in jobs["test"]["steps"])
    assert "ruff check" in runs and "pytest" in runs
    assert jobs["image"]["needs"] == "test" and "refs/tags/v" in jobs["image"]["if"]

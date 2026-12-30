"""Crée une archive ZIP propre du projet, prête à être envoyée (ami, enseignant, jury).

    python scripts/preparer_zip.py                      # → ../comptage-vehicules-yolo.zip
    python scripts/preparer_zip.py --sans-resultats     # sans outputs/ (archive plus légère)
    python scripts/preparer_zip.py --out C:/Users/moi/Desktop/projet.zip
    python scripts/preparer_zip.py --avec-dataset       # + jeux d'entraînement prêts (≈ 2 Go de plus)

Sont EXCLUS automatiquement :
- les secrets : .streamlit/secrets.toml, .env (votre clé API OpenAI ne doit jamais être partagée) ;
- l'environnement Python (.venv/, venv/) : le destinataire recrée le sien (README_LIRE.md) ;
- les caches (__pycache__, .pytest_cache, *_h264.mp4 régénérés automatiquement) ;
- les données lourdes de fine-tuning (data/finetune/, data/public/, runs/) et la sauvegarde de l'ancien design,
  sauf avec --avec-dataset : les jeux prêts à l'entraînement data/finetune/dataset_visdrone/ et
  data/finetune/dataset/ sont alors inclus (sans les archives de transfert ni les images brutes).
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIRS = {".venv", "venv", "__pycache__", ".pytest_cache", ".git", ".idea", ".vscode",
                 "_sauvegarde_ancien_design"}
EXCLUDED_PATHS = {"data/finetune", "data/public", "runs"}
SECRET_FILES = {".streamlit/secrets.toml", ".env"}
EXCLUDED_SUFFIXES = ("_h264.mp4", ".pyc", ".cache")   # .cache : index Ultralytics, régénéré (chemins absolus)
DATASETS = ("data/finetune/dataset_visdrone/", "data/finetune/dataset/")


def keep(rel: Path, with_outputs: bool, with_dataset: bool = False) -> bool:
    posix = rel.as_posix()
    if posix in SECRET_FILES:
        return False
    if with_dataset and posix.startswith(DATASETS):
        return not posix.endswith(EXCLUDED_SUFFIXES)
    if any(part in EXCLUDED_DIRS for part in rel.parts):
        return False
    if any(posix == p or posix.startswith(p + "/") for p in EXCLUDED_PATHS):
        return False
    if not with_outputs and (posix.startswith("outputs/") and posix != "outputs/.gitkeep"):
        return False
    return not posix.endswith(EXCLUDED_SUFFIXES)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT.parent / f"{ROOT.name}.zip"))
    ap.add_argument("--sans-resultats", action="store_true", help="ne pas inclure outputs/ (résultats d'analyses)")
    ap.add_argument("--avec-dataset", action="store_true",
                    help="inclure les jeux prêts pour l'entraînement (data/finetune/dataset_visdrone, ≈ 2 Go)")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    files = [p for p in sorted(ROOT.rglob("*"))
             if p.is_file() and p.resolve() != out and keep(p.relative_to(ROOT), not args.sans_resultats, args.avec_dataset)]
    total = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = p.relative_to(ROOT)
            # vidéos et poids déjà compressés : stockés tels quels (plus rapide, même taille)
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in {".mp4", ".pt", ".zip", ".jpg", ".png"} else zipfile.ZIP_DEFLATED
            z.write(p, Path(ROOT.name) / rel, compress_type=ctype)
            total += p.stat().st_size
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    leaked = [n for n in names if n.endswith(("secrets.toml", "/.env"))]
    if leaked:
        out.unlink()
        print(f"ERREUR : un fichier secret allait être inclus ({leaked}). Archive supprimée.", file=sys.stderr)
        return 1
    print(f"Archive : {out}")
    print(f"{len(names)} fichiers, {total / 1e6:.0f} Mo avant compression, {out.stat().st_size / 1e6:.0f} Mo au final")
    print("Secrets exclus (.streamlit/secrets.toml, .env) : le destinataire devra utiliser SA propre clé.")
    if not args.avec_dataset:
        print("Jeux d'entraînement non inclus (ajoutez --avec-dataset pour permettre le fine-tuning).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

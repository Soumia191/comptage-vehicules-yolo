"""Ajoute src/ au chemin Python pour lancer les scripts sans installation (python scripts/xxx.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Console Windows : forcer l'UTF-8 pour les accents et symboles (✅, ❌, →)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

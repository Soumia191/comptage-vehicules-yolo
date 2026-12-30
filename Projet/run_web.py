"""Lance l'interface web TrafficVision AI (Flask + SQLite).

    python run_web.py                 # http://127.0.0.1:5000
    python run_web.py --port 8080 --host 0.0.0.0

Premier démarrage : un compte administrateur « admin » est créé avec le mot de passe de
TRAFFICVISION_ADMIN_PASSWORD (fichier .env), ou un mot de passe tiré au hasard affiché dans la console ;
il doit être changé à la première connexion. La base SQLite est dans instance/trafficvision.db.
Le fichier .env (copie de .env.example) est lu au démarrage s'il existe.
"""
import argparse
import os
from pathlib import Path


def load_dotenv(path: Path = Path(__file__).resolve().parent / ".env") -> None:
    """Lit un fichier .env simple (CLE=valeur), sans écraser les variables déjà définies."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()

from web import create_web_app  # noqa: E402  (après .env : la configuration lit l'environnement)


def main() -> None:
    ap = argparse.ArgumentParser(description="Interface web TrafficVision AI")
    ap.add_argument("--host", default=os.environ.get("TRAFFICVISION_WEB_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true", help="Mode développement (rechargement automatique)")
    args = ap.parse_args()
    app = create_web_app()
    print(f"\n  TrafficVision AI : http://{args.host}:{args.port}\n")
    # use_reloader=False : sinon le worker d'analyses serait lancé deux fois
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()

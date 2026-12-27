"""Lance l'interface web TrafficVision AI (Flask + SQLite).

    python run_web.py                 # http://127.0.0.1:5000
    python run_web.py --port 8080 --host 0.0.0.0

Premier démarrage : un compte administrateur « admin » / « Admin@2026 » est créé ; son mot de passe doit
être changé à la première connexion. La base SQLite est dans instance/trafficvision.db.
"""
import argparse

from web import create_web_app


def main() -> None:
    ap = argparse.ArgumentParser(description="Interface web TrafficVision AI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true", help="Mode développement (rechargement automatique)")
    args = ap.parse_args()
    app = create_web_app()
    print(f"\n  TrafficVision AI : http://{args.host}:{args.port}\n")
    # use_reloader=False : sinon le worker d'analyses serait lancé deux fois
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()

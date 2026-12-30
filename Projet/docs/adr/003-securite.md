# ADR 003 : clé API, rôles, CORS et secrets

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
Deux portes d'entrée : l'application web, utilisée par des personnes, et l'API, utilisée par des
programmes. Les alertes de feu rouge concernent des conducteurs : seul un compte autorisé doit les voir.

## Décisions
1. **Application web** : comptes et sessions (Flask-Login), mots de passe hachés (Werkzeug), jeton
   anti-CSRF sur chaque formulaire, deux rôles (administrateur, utilisateur). Un utilisateur ne voit que
   ses analyses (403 sinon). Le mot de passe initial de l'administrateur vient de `.env`, ou est tiré au
   hasard et affiché une fois : il n'est écrit ni dans le code ni dans Git. Après 5 échecs de connexion
   en 10 minutes depuis la même adresse, la page de connexion répond 429.
2. **API** : une clé par programme dans l'en-tête `X-API-Key`, comparée avec `secrets.compare_digest`.
   Clé absente ou fausse : 401. Clé valide mais rôle insuffisant (`/v1/reindex`) : 403.
3. **Où passe la clé** : en-tête, jamais dans l'URL (une URL est enregistrée dans les journaux et
   l'historique) ni dans le corps (une route GET n'en a pas).
4. **CORS** : liste explicite d'origines dans `TRAFFICVISION_CORS_ORIGINS` (par défaut l'application
   web, `http://localhost:5000`). Le joker `*` laisserait n'importe quel site appeler l'API depuis le
   navigateur d'un agent connecté.
5. **Secrets** : `.env` (ignoré par Git et par l'image Docker) ; `.env.example`, commité, ne contient que
   des « changez-moi » (test `test_env_example_sans_vrai_secret`).
6. **Limite de débit** : 120 requêtes par minute et par adresse IP (429), y compris sur `/health`.

## Conséquences
Une clé partagée entre plusieurs programmes ne permet pas de savoir lequel a appelé : une clé par client.
Changer une clé demande de relancer l'API (lue au démarrage). Audit complet : `docs/audit_securite.md`.

<!-- acces: admin -->
# Audit de sécurité (jalon M7)

**Version** : 1.0.0, décembre 2026. Ce document est réservé aux administrateurs : l'assistant ne le
montre jamais à un compte utilisateur (test `test_document_reserve_invisible_pour_un_utilisateur`).

Chaque ligne : OK ou À corriger, et la preuve (un fichier, un test ou une commande).

## Tableau

| Domaine | Minimum demandé | État | Preuve |
|---|---|---|---|
| Authentification | une clé API par application cliente | OK | `X-API-Key` comparée avec `secrets.compare_digest` (`api/security.py`) ; 401 sans clé ou avec une fausse : `test_v1_exige_une_cle_valide` ; serveur sans clé configurée : 500, `test_serveur_sans_cle_configuree_500`. Application web : sessions Flask-Login, mots de passe hachés (Werkzeug), 8 caractères au moins (`test_registration_rejects_weak_password_and_duplicates`) |
| Autorisation | des rôles là où le sujet en a besoin | OK | API : `/v1/reindex` réservé à la clé admin, 403 sinon (`test_reindex_reserve_a_l_admin`). Web : pages admin interdites aux utilisateurs (`test_user_cannot_open_admin_pages`), chacun ne voit que ses analyses (`test_users_only_see_their_own_analyses`, `test_assistant_refuses_other_users_analysis_and_empty_question`), documents réservés invisibles pour un utilisateur |
| Secrets | dans `.env`, jamais dans le code, l'image ou l'historique Git | À corriger (historique) | `.env` et `.streamlit/secrets.toml` dans `.gitignore` et `.dockerignore` (`test_gitignore_protege`, `test_dockerignore_laisse_dehors`) ; `.env.example` ne contient que « changez-moi » (`test_env_example_sans_vrai_secret`), et une valeur laissée à « changez-moi » compte comme absente : l'API refuse de démarrer sans vraie clé (`test_cle_laissee_a_changez_moi_comptee_absente`). Aucune clé OpenAI dans l'historique (`git log --all -G "sk-[A-Za-z0-9_-]{20,}"` ne renvoie rien, 30/12/2026). **Mais** le commit `a0029c2`, déjà poussé, contient l'ancien mot de passe initial de l'administrateur : il est connu, voir l'action 1 |
| Entrées | bornes Pydantic ; longueur maximale des textes envoyés au LLM | OK | `QuestionIn` : 3 à 1000 caractères, `k` de 1 à 10, champs inconnus refusés (422, `test_requete_refusee`) ; image ≤ 10 Mo (413, `test_image_trop_grosse_413`), vidéo ≤ 200 Mo, type vérifié (415) ; assistant web : 1000 caractères au plus. Les passages qui ressemblent à des ordres sont retirés à l'indexation (`test_phrase_piegee_retiree_a_l_indexation`, `test_nom_de_video_piege_filtre`) |
| Données | données fictives ; journaux sans données personnelles | À corriger (rétention) | Journal de l'API : méthode, chemin, code, durée, sans adresse IP ; relevés de dérive : statistiques d'image, jamais les pixels (`test_detect_et_releve_pour_la_derive`). Personnes floutées dans les vidéos produites (`privacy.blur_persons`). **Mais** le journal d'activité de l'application web garde l'adresse IP de chaque connexion, sans durée de conservation, voir l'action 2. Vidéos : seulement les trois vidéos de démonstration autorisées sont publiées |
| Dépendances | versions figées ; modèles chargés depuis une source sûre | OK | `requirements*.txt` en `==`, identiques entre poste et image (`test_versions_identiques_entre_poste_et_image`) ; poids YOLO téléchargés depuis Ultralytics ou montés en lecture seule dans le conteneur (`compose.yaml`) ; aucun poids dans l'image |

## Les deux questions

**Les routes publiques ont-elles une limite de débit ?** Oui pour l'API : 120 requêtes par minute et
par adresse, `/health` compris (429, `test_limite_de_debit_429`). Oui pour la connexion web : après 5
échecs en 10 minutes depuis la même adresse, la page de connexion répond 429
(`test_trop_d_essais_de_connexion_bloques`). Les autres pages web publiques (accueil, inscription)
n'ont pas de limite.

**Qui peut joindre le port 11434 d'Ollama sur notre réseau ?** Par défaut, Ollama n'écoute que sur
`127.0.0.1` : seul le PC lui-même. Le conteneur le joint par `host.docker.internal`. Il ne faut pas
lancer Ollama avec `OLLAMA_HOST=0.0.0.0` sur un réseau partagé (wifi de l'école) : n'importe qui
pourrait alors utiliser le modèle et lire les questions.

## Vérification des secrets dans l'historique

```cmd
git log -p --all | findstr TRAFFICVISION_API_KEY=
git log -p --all | findstr OPENAI_API_KEY=
git log --all --oneline -G "sk-[A-Za-z0-9_-]{20,}"
```

Résultat attendu : seulement les lignes de `.env.example` (valeur « changez-moi » ou commentée), et
aucun commit pour la troisième commande.

## Actions

1. **Mot de passe initial de l'administrateur.** Il est maintenant lu dans `.env`
   (`TRAFFICVISION_ADMIN_PASSWORD`) ou tiré au hasard et affiché une fois. Le compte doit changer son
   mot de passe à la première connexion (`test_default_admin_created_with_forced_password_change`).
   Sur toute base déjà créée avec l'ancien mot de passe : le changer depuis la page de profil. On ne
   réécrit pas l'historique Git (le dépôt est partagé par le groupe).
2. **Adresses IP du journal d'activité.** Elles servent à repérer les essais de mot de passe. À faire
   avant un vrai déploiement : les effacer après 30 jours et l'écrire dans la déclaration CNDP.
3. **HTTPS.** En local, l'application et l'API sont en HTTP. Sur un serveur, les placer derrière un
   proxy HTTPS (Caddy ou Nginx) : sinon la clé API et le mot de passe passent en clair.
4. **Clé API par client.** Une seule clé utilisateur est configurée aujourd'hui. Avec plusieurs
   programmes clients, une clé chacun (ADR 003).

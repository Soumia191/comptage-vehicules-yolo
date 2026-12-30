# Interface web Flask — TrafficVision AI

L'interface web remplace le tableau de bord Streamlit pour un usage à plusieurs : comptes, rôles,
historique des analyses en base SQLite et validation des alertes. Elle appelle le même pipeline
(`src/vehicle_counter`), qui n'a pas été modifié.

## Lancement

```
pip install -r requirements-web.txt
python run_web.py
```

Ouvrir http://127.0.0.1:5000 : la page d'accueil publique présente l'outil et mène à la connexion.
Une fois connecté, on arrive sur le tableau de bord (`/tableau-de-bord`).

Au premier démarrage, l'application crée `instance/trafficvision.db` et un compte administrateur :

| Identifiant | Mot de passe | Remarque |
|---|---|---|
| `admin` | `TRAFFICVISION_ADMIN_PASSWORD` du fichier `.env`, sinon tiré au hasard et affiché une fois dans la console | nouveau mot de passe demandé à la première connexion |

Le mot de passe initial n'est écrit ni dans le code ni dans Git (audit de sécurité, `docs/audit_securite.md`).

Options : `python run_web.py --port 8080`, `--host 0.0.0.0` pour un accès depuis le réseau local.
Variables d'environnement facultatives : `TRAFFICVISION_SECRET_KEY`, `TRAFFICVISION_ADMIN_USER`,
`TRAFFICVISION_ADMIN_PASSWORD`.

## Rôles

| Fonction | Visiteur | Utilisateur | Administrateur |
|---|:---:|:---:|:---:|
| Créer un compte (activé ensuite par un administrateur) | oui | | |
| Se connecter, modifier son profil et son mot de passe | | oui | oui |
| Lancer une analyse (vidéo importée ou de démonstration) | | oui | oui |
| Compter en direct avec la webcam ou une vidéo rejouée | | oui | oui |
| Compter en direct avec une caméra IP (RTSP, HTTP) | | | oui |
| Interroger l'assistant IA (RAG) sur ses analyses | | oui | oui (toutes) |
| Suivre la progression, consulter les résultats, télécharger les CSV | ses analyses | ses analyses | toutes |
| Valider ou rejeter une alerte au vu de son clip | ses analyses | ses analyses | toutes |
| Gérer les comptes (créer, activer, rôle, mot de passe provisoire, supprimer) | | | oui |
| Ajouter ou désactiver une scène caméra (fichier JSON vérifié) | | | oui |
| Statistiques globales et journal d'activité | | | oui |

Protections : un administrateur ne peut pas retirer son propre rôle ni supprimer le dernier
administrateur ; un compte désactivé ne peut plus se connecter.

## Déroulement d'une analyse

1. L'utilisateur choisit la vidéo, la scène (détection automatique d'après le nom du fichier), la
   méthode (YOLO26 + ByteTrack ou baseline MOG2), le modèle et le pas d'échantillonnage.
2. L'analyse est mise en file d'attente ; un thread de fond les exécute une par une avec `run_video`.
3. La page de l'analyse affiche la progression puis se recharge à la fin.
4. Les fichiers produits (`events.csv`, `counts_15min.csv`, `violations.csv`, clips, vidéo annotée)
   restent dans `instance/resultats/analyse_XXXXX/` ; les comptages et les alertes sont copiés en base.

Si le serveur est arrêté pendant une analyse, celle-ci passe en « Erreur » au redémarrage et peut être
relancée.

### Vitesse sur n'importe quelle vidéo

La vitesse dépend de la **calibration** de la caméra (correspondance image-sol), pas de la ligne :

| Situation | Vitesse |
|---|---|
| Scène calibrée (homographie dans le JSON) | exacte |
| Calibration en 4 clics faite dans le site | exacte |
| Caméra non calibrée | **approximative** (« ≈ »), seulement pour les véhicules vus de dessus ou qui traversent l'image de côté ; sinon pas de vitesse |

**Calibrer en 4 clics.** Sur la page d'une analyse terminée, bouton **Calibrer la vitesse** : cliquer les 4
coins d'un rectangle au sol dans l'ordre (en faisant le tour), donner la longueur du côté 1→2 et du côté
2→3 (ex. largeur d'une voie, environ 3,5 m). La calibration est enregistrée pour la vidéo
(`instance/calibrations/`) et une nouvelle analyse est lancée ; l'ancienne est conservée. Sur la page
**Caméra en direct**, l'interrupteur « Calibrer la vitesse » fait la même chose pour la session.

**Vitesse approximative.** La longueur typique du véhicule (voiture 4,5 m, moto 2,1 m, bus 12 m, camion
8 m) sert de règle. Vu de face ou de dos (caméra sur un pont qui regarde la route), la boîte mesure surtout
la hauteur du véhicule : la vitesse serait fausse (mesuré 10 fois trop faible sur l'autoroute de test), donc
le système n'en donne pas. Mesure : parking (vue de dessus), écart de 0,4 km/h avec la vitesse calibrée.
Jamais utilisée pour les excès de vitesse. Réglages : `config/default.yaml`, section `speed.auto`.

### Comptage sans ligne (n'importe quelle vidéo)

Une vidéo d'une caméra inconnue (aucune scène ne correspond à son nom) n'est plus refusée : elle est
analysée avec la scène générique **« Sans ligne : toute l'image »** (`config/scenes/image_entiere.json`),
qu'on peut aussi choisir explicitement dans la liste des scènes. Dans ce mode :

- chaque véhicule **suivi et en mouvement** est compté **une fois**, où qu'il soit dans l'image ;
- un véhicule garé ou arrêté n'est pas compté : on compare les 3 premières et les 3 dernières boîtes,
  et un déplacement horizontal ne compte que si les deux bords de la boîte ont bougé dans le même sens ;
- une nouvelle piste qui apparaît là où un véhicule compté vient de disparaître (moins de 2 s) est
  rattachée à ce véhicule (changement d'identifiant après une occultation) ;
- le « sens » est la direction du déplacement dans l'image (vers la droite, la gauche, le haut, le bas) ;
- vitesse approximative quand l'angle s'y prête (voir ci-dessus), exacte après une calibration en
  4 clics ; pas de feu rouge (la scène générique n'a pas de ligne d'arrêt).

Mesure sur les vidéos de test (YOLO26, 1 image sur 2) : parking, 4 véhicules comme la méthode par ligne ;
carrefour, 24 véhicules contre 11 franchissements de lignes — les 11 véhicules des lignes sont tous
retrouvés, les 13 autres sont surtout le trafic transversal que les lignes ne voient pas. Le comptage par
ligne reste la méthode de référence pour un plan de feux (sens précis, un véhicule par section).
Paramètres dans `config/default.yaml`, section `counting.tracks` ; en ligne de commande :
`python scripts/run.py --video ma_video.mp4 --sans-ligne`.

## Caméra en direct

Menu **Caméra en direct** (`/camera`).

1. Choisir la source :
   - **Webcam** : la caméra branchée au PC qui fait tourner le serveur (0 = intégrée, 1 = USB) ;
   - **Vidéo rejouée** : une vidéo de démonstration lue à vitesse réelle, comme si c'était une caméra
     (pratique pour une démonstration en classe, quand la webcam ne voit pas de circulation) ;
   - **Caméra IP** : adresse `rtsp://…` ou `http://…`, réservée aux administrateurs.
2. Cliquer sur **Afficher l'image**, puis tracer la ligne de comptage en deux clics. La flèche indique le
   sens 1 ; **Inverser le sens** échange les deux sens. Pour une vidéo de démonstration, on peut aussi
   choisir la scène de la caméra : ses lignes et sa calibration (vitesses) sont alors utilisées. Avec
   **Sans ligne : tous les véhicules en mouvement**, il n'y a rien à tracer : chaque véhicule qui se
   déplace est compté une fois, sur toute l'image (voir « Comptage sans ligne » ci-dessus).
3. **Démarrer le comptage** : l'image annotée s'affiche en direct, avec à droite le total, les comptages
   par sens et par classe, les images par seconde et les derniers passages.
4. **Arrêter** : la session est enregistrée (table `live_sessions`) avec ses fichiers `events.csv` et
   `counts_15min.csv`, téléchargeables dans « Sessions précédentes ».

Une seule caméra tourne à la fois. Les autres utilisateurs voient le direct ; seul celui qui l'a démarrée
(ou un administrateur) peut l'arrêter. En direct, l'application compte et mesure la vitesse si la scène
est calibrée ; les alertes de feu rouge restent réservées aux analyses de vidéos enregistrées.

Conseils :
- si la webcam ne s'ouvre pas, fermer les applications qui l'utilisent (Teams, Zoom, Caméra Windows) ;
- l'option « Compter aussi les personnes » permet d'essayer devant la webcam sans circulation ;
- le modèle par défaut (yolo26n) suit le temps réel sur processeur ; avec une carte graphique NVIDIA et
  PyTorch CUDA, yolo26s est plus précis.

## Assistant IA (RAG)

Menu **Assistant IA** (`/assistant`), ou bouton « Interroger l'assistant » sur la page d'une analyse.

- **Contexte** : une analyse terminée ou une session caméra (ou la documentation seule). Ses comptages,
  vitesses et alertes sont transformés en fiches texte et ajoutés aux documents consultés.
- **Recherche** : BM25 sur la documentation du projet (README, docs, configuration, scènes) et sur ces
  fiches, plus la recherche sémantique (embeddings OpenAI ou Ollama) quand elle est disponible.
- **Réponse** : rédigée par ChatGPT si une clé `OPENAI_API_KEY` est trouvée (variable d'environnement,
  `.streamlit/secrets.toml` ou `.env`, comme pour Streamlit), ou par un modèle Ollama local ; sinon,
  réponse par extraits. Les sources sont citées [n] et affichées sous la réponse.

Avec ChatGPT, la question et les passages trouvés sont envoyés à l'API OpenAI. Avec Ollama, rien ne quitte
le PC. Le moteur est le même que celui de la page « Assistant IA » de Streamlit (`src/vehicle_counter/rag.py`).

## Organisation du code

```
run_web.py                  lancement
web/
  __init__.py               create_app(), filtres, commandes CLI
  config.py                 chemins, base SQLite, compte par défaut
  models.py                 User, Video, Scene, Analysis, VehicleCount, Alert, ActivityLog
  security.py               jeton CSRF, @admin_required, règles de mot de passe
  auth/routes.py            connexion, inscription, profil, mot de passe
  main/routes.py            accueil, tableau de bord, analyses, résultats, alertes, API JSON
  camera/routes.py          caméra en direct : aperçu, démarrage, arrêt, flux MJPEG, sessions
  assistant/routes.py       assistant IA : page de conversation, réponses en flux (RAG du projet)
  admin/routes.py           comptes, analyses, alertes, scènes, journal
  services/analysis_runner.py  file d'attente et import des résultats
  services/live.py          moteur temps réel (webcam, caméra IP, vidéo rejouée)
  services/scenes.py        synchronisation et vérification des scènes
  services/stats.py         chiffres et graphiques
  templates/, static/       pages Jinja2, Bootstrap 5, Chart.js, police Barlow (fichiers locaux, sans CDN)
```

## Base de données

Tables : `users`, `videos`, `scenes`, `analyses`, `vehicle_counts`, `alerts`, `live_sessions`,
`activity_logs`. La table `live_sessions` est créée automatiquement au démarrage si la base existe déjà.
Le détail est dans le diagramme de classes (`docs/diagrammes/classes.png`).

Commandes utiles :

```
flask --app web create-admin
flask --app web sync-scenes
```

## Sécurité

- Mots de passe hachés (Werkzeug, PBKDF2) ; 8 caractères minimum avec une lettre et un chiffre.
- Jeton CSRF sur tous les formulaires ; déconnexion en POST.
- Après 5 échecs de connexion en 10 minutes depuis la même adresse, la page de connexion répond 429.
- Chaque utilisateur ne voit que ses analyses ; les pages d'administration renvoient 403 aux autres.
- Les vidéos importées sont enregistrées sous un nom aléatoire ; un fichier illisible est refusé.
- `instance/` (base, clé de session, vidéos, résultats) est exclu du dépôt Git.

Le serveur intégré de Flask suffit pour la démonstration. Pour un déploiement, utiliser un serveur WSGI
avec un seul processus, car la file d'analyses est en mémoire, par exemple sous Windows :

```
pip install waitress
waitress-serve --port 5000 --call web:create_web_app
```

## Tests

```
python -m pytest tests/test_web.py -q
```

## Diagrammes

- `docs/diagrammes/cas_utilisation.png` : cas d'utilisation (visiteur, utilisateur, administrateur,
  moteur d'analyse, modèle de langage), caméra en direct et assistant IA compris.
- `docs/diagrammes/classes.png` : modèle de données, service caméra, service d'analyse, assistant IA et
  briques du pipeline.
- Les fichiers `.svg` sont les mêmes diagrammes en vectoriel ; les `.puml` en sont une version PlantUML.

## Design

Identité inspirée de la signalisation routière : bleu des panneaux pour les actions, jaune du marquage au
sol (la même couleur que la ligne de comptage dessinée sur la vidéo), asphalte pour la navigation et le
poste caméra. Police Barlow, dessinée d'après la signalisation routière (licence SIL OFL, fichiers dans
`web/static/vendor/barlow`). La photo de la page d'accueil et de la connexion est
`web/static/img/login-bg.jpg` : la remplacer par un fichier du même nom suffit.

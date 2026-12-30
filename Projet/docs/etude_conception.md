# Étude de conception : TrafficVision AI

**Version : finale** (décembre 2026)

**Projet :** Comptage de véhicules par vidéo avec YOLO pré-entraîné (comptage par classe et par direction, vitesse, franchissement au feu rouge)
**Contexte :** caméra fixe en hauteur, filmant un carrefour à feux
**Équipe :** 4 personnes — EMSI, 5e année IA & Data Science

> Les sections 1 à 5 ont été écrites avant les mesures. Les seuils fixés alors sont gardés tels quels : les
> changer après coup reviendrait à se donner raison. Ce qui s'est passé autrement est noté « Réalisé ».
> Les sections 6 à 9 décrivent le système livré (version 1.0.0).

---

## Sections 1 à 3

| Section | Comptage de véhicules (YOLO pré-entraîné) |
|---|---|
| **1. Utilisateur principal**<br>*un rôle précis* | **Ingénieur trafic du service Mobilité / Voirie de la commune** (par exemple à Casablanca), responsable du plan de feux d'un carrefour équipé d'une caméra fixe.<br>Ce n'est ni le conducteur ni la police : c'est la personne qui règle le carrefour à partir des données. |
| **2. Décision prise avec le système, et sa fréquence** | **Décision principale :** ajuster le plan de feux (durée de vert par phase et par tranche horaire) à partir des comptages par direction, par classe de véhicule et par tranche de 15 min.<br>→ *Fréquence :* revue **hebdomadaire** des comptages ; modification du plan de feux environ **une fois par mois**.<br><br>**Décision secondaire :** valider ou rejeter chaque alerte « franchissement au feu rouge » (clip de quelques secondes) avant toute transmission.<br>→ *Fréquence :* **quotidienne**, alerte par alerte.<br><br>Le système ne décide rien seul : il produit des comptages et des alertes, l'humain tranche. |
| **2. Coût d'une erreur**<br>*les deux types d'erreur, et pour qui* | **A. Comptage**<br>• **Faux positif (surcomptage)** : véhicule compté deux fois après un changement d'identifiant du tracker, ombre ou piéton compté. L'axe paraît plus chargé qu'il ne l'est, donc on lui donne trop de vert, ce qui crée de l'attente et des bouchons sur les autres axes. *Pour qui :* les usagers des autres axes, et la commune (plan de feux inefficace, aménagement mal ciblé).<br>• **Faux négatif (sous-comptage)** : véhicule masqué par un bus, moto non détectée, véhicule mal vu la nuit. L'axe paraît moins chargé qu'il ne l'est, donc sa saturation n'est pas traitée et les files d'attente s'allongent. *Pour qui :* les usagers de cet axe, et l'ingénieur, qui décide sur des chiffres faux.<br>→ Les deux coûts sont **du même ordre** : erreur **symétrique**.<br><br>**B. Infraction au feu rouge**<br>• **Faux positif (fausse alerte)** : un conducteur innocent est signalé. Sans vérification humaine, c'est l'erreur la plus grave : accusation injuste, problème juridique, perte de confiance dans le système. Avec vérification : du temps opérateur perdu, et un risque que l'opérateur ignore les alertes s'il y en a trop. *Pour qui :* le conducteur et l'opérateur.<br>• **Faux négatif (infraction manquée)** : un comportement dangereux n'est pas signalé. Le risque pour les piétons et les usagers est réel mais diffus, et personne n'est accusé à tort. *Pour qui :* la sécurité routière en général.<br>→ Coût **asymétrique** : le faux positif est plus grave, donc on privilégie la **précision**. |
| **3. Approche**<br>*règles, ML, DL, LLM ?*<br>*Pourquoi pas plus simple ?* | **DL pré-entraîné + suivi + règles géométriques**<br>• **Détection (DL)** : YOLO pré-entraîné sur COCO (classes `car`, `motorcycle`, `bus`, `truck`), **sans ré-entraînement** au départ.<br>• **Suivi (sans apprentissage)** : ByteTrack (intégré à Ultralytics), qui associe les boîtes d'une image à la suivante par filtre de Kalman et IoU pour donner un identifiant stable à chaque véhicule.<br>• **Règles** : une ligne virtuelle de comptage par direction ; une zone d'arrêt combinée à l'état du feu (lu par couleur HSV dans une zone de l'image, ou fourni par le contrôleur) pour l'infraction ; vitesse = distance réelle entre deux lignes (homographie calibrée sur des marquages au sol) divisée par le temps de passage.<br><br>**Pourquoi pas plus simple ?**<br>• *Règles seules (soustraction de fond + blobs)* : au feu rouge, les véhicules **s'arrêtent et sont absorbés dans le fond**, donc ils disparaissent. Les véhicules proches fusionnent en un seul blob, les ombres et les changements de lumière créent de faux objets, et on ne distingue pas une voiture d'un camion. C'est notre **baseline** : on mesure le gain apporté par YOLO par rapport à elle.<br>• *ML classique (HOG + SVM)* : il faut un jeu annoté et des caractéristiques faites à la main, pour un résultat moins robuste que YOLO, sans avantage en retour.<br><br>**Pourquoi pas plus complexe ?**<br>• *Fine-tuning* : inutile au départ, puisque COCO couvre déjà les 4 classes. On ne l'envisage que si les mesures montrent des échecs sur des véhicules locaux (petits taxis, triporteurs, charrettes).<br>• *LLM / VLM* : trop lents pour 25 images/s, coûteux, non déterministes et peu fiables pour compter, alors que la tâche n'a besoin d'aucune compréhension du langage. |

---

## Sections 4 et 5

| Section | Comptage de véhicules (YOLO pré-entraîné) |
|---|---|
| **4. Données**<br>*fichier, source et licence, volume, données personnelles ?* | **Fichiers**<br>• `videos/*.mp4` : vidéos de caméra fixe en vue plongeante sur le carrefour<br>• `annotations/comptages_verite.csv` : colonnes `video, direction, classe, horodatage_franchissement` (comptage manuel de référence)<br>• `config/scene_<id>.json` : lignes de comptage, zones d'arrêt, points de l'homographie<br><br>**Sources et licences**<br>• **Poids YOLO (Ultralytics, pré-entraînés COCO)** : licence **AGPL-3.0**. Elle convient à un projet académique publié en open source ; un déploiement fermé ou commercial demanderait une licence Enterprise.<br>• **UA-DETRAC** (University at Albany) : 100 séquences tirées d'environ 10 h de vidéo, 24 lieux en Chine, 25 fps, 960×540, plus de 140 000 images annotées, 8 250 véhicules, 1,21 M boîtes. Usage recherche/académique avec **citation obligatoire** de l'article (conditions exactes à vérifier sur la page officielle). Il sert à évaluer la détection et le suivi.<br>• **Vidéos locales** : filmées par l'équipe sur un carrefour de Casablanca (propriété de l'équipe, avec autorisation de filmer), ou vidéos libres de droits (licence Pexels). Elles sont plus proches du contexte réel (petits taxis, motos, triporteurs).<br>• *Réalisé* : aucune vidéo n'a pu être filmée au Maroc. Le projet utilise trois vidéos publiques : le parking (Intel `sample-videos`, CC BY 4.0) et deux vidéos libres de droits (carrefour, autoroute), dont la source exacte doit être ajoutée dans `data/videos/ATTRIBUTION.md`.<br><br>**Volume prévu**<br>• Jeu de réglage (seuils, position des lignes) : 2 vidéos × 10 min<br>• Jeu de test : 6 vidéos × 10 min (4 de jour, 2 en soirée ou de nuit), soit 60 min ≈ 90 000 images à 25 fps et environ 1 500 à 3 000 franchissements comptés à la main<br>• Les vidéos de test ne servent **jamais** au réglage.<br>• *Réalisé* : jeu de test de **2 vidéos** (carrefour 51,4 s, parking 30,2 s), **15 franchissements et 2 infractions** annotés à la main ; réglage sur 2 autres vidéos (`annotations/manifest.csv`). C'est très en dessous du prévu (section 9).<br><br>**Données personnelles : OUI**<br>Les plaques d'immatriculation et les visages (conducteurs, piétons) sont visibles : ce sont des données personnelles au sens de la **loi 09-08** (Maroc, contrôle de la **CNDP**). Mesures prévues :<br>• **pas de lecture de plaque** (hors périmètre du projet) ;<br>• stockage des seuls **comptages agrégés** et d'identifiants de suivi anonymes ;<br>• **floutage** des visages et des plaques dans les clips d'alerte partagés ;<br>• suppression des vidéos brutes après l'évaluation ;<br>• déclaration ou autorisation CNDP en cas de déploiement réel.<br>• *Réalisé* : aucune lecture de plaque ; les personnes détectées sont floutées dans les vidéos produites et les clips (`privacy.blur_persons`) ; les plaques ne sont pas encore floutées (section 9). |
| **5. Baseline**<br>*la méthode la plus simple, et son principe* | **Soustraction de fond OpenCV (MOG2) + contours + ligne de comptage**<br><br>**Principe :**<br>1. Modéliser le fond de chaque pixel par un mélange de gaussiennes (MOG2).<br>2. Les pixels qui s'écartent du fond forment l'avant-plan, c'est-à-dire les objets en mouvement.<br>3. Nettoyer par morphologie (ouverture, fermeture), extraire les contours et garder ceux dont l'aire dépasse un minimum.<br>4. Calculer le centroïde de chaque blob.<br>5. Ajouter +1 quand un centroïde traverse la ligne virtuelle ; le sens de passage donne la direction.<br><br>Elle n'apprend rien, ne donne pas de classe et tient en quelques dizaines de lignes.<br>Elle utilise **les mêmes lignes et les mêmes vidéos** que le système YOLO, ce qui rend la comparaison équitable. |
| **5. Métrique principale**<br>*et pourquoi (lien avec le coût des erreurs)* | **Erreur relative absolue de comptage pondérée (WAPE)**, par direction, agrégée par tranches de 15 min :<br><br>`WAPE = Σ |N̂ − N| / Σ N`<br>(somme sur toutes les combinaisons vidéo × direction × tranche de 15 min ; N̂ = comptage du système, N = comptage manuel)<br><br>**Pourquoi :**<br>• L'ingénieur décide sur des **comptages agrégés par direction et par période**, pas sur des boîtes image par image. Le mAP de détection ne dit pas si le comptage est juste : un véhicule bien détecté peut être compté deux fois après un changement d'identifiant.<br>• Surcomptage et sous-comptage ont un **coût similaire** (section 2), d'où une erreur **absolue et symétrique**.<br>• La tranche de 15 min est l'unité habituelle des études de trafic. Le WAPE pondère par le volume et n'explose pas sur une tranche presque vide, contrairement au MAPE.<br><br>**Limite et contrôle :** un faux positif et un faux négatif peuvent se compenser dans un total. On ajoute donc le **F1 sur les événements de franchissement** (appariés à la vérité à ±1 s près).<br><br>**Métriques secondaires :** précision des alertes feu rouge (le faux positif y coûte plus cher), erreur absolue moyenne de vitesse (km/h), débit (images/s). |
| **5. Critère d'acceptation**<br>*métrique, nombre, jeu de données, condition* | **Critère principal :**<br>**WAPE de comptage ≤ 10 %** pour chaque direction, toutes classes confondues, sur le **jeu de test local** (6 vidéos, 60 min, jamais utilisées pour le réglage, comptage de référence fait par 2 annotateurs avec désaccords résolus), **de jour, caméra fixe, sans pluie forte**.<br><br>**Conditions complémentaires, toutes requises :**<br>• WAPE au moins **2 fois plus faible que la baseline MOG2** sur les mêmes vidéos et les mêmes lignes ;<br>• **F1 des franchissements ≥ 0,90**, pour écarter les erreurs qui se compensent ;<br>• traitement **≥ 25 images/s** (temps réel) sur la machine de l'équipe ;<br>• de soirée ou de nuit : WAPE **≤ 20 %**, rapporté séparément.<br><br>**Modules secondaires :**<br>• Feu rouge : **précision ≥ 0,90 avec rappel ≥ 0,70** sur au moins 30 cycles de feu rouge annotés ;<br>• Vitesse : **erreur absolue moyenne ≤ 5 km/h** par rapport à une référence (véhicule test équipé d'un GPS, ou temps mesuré à la main entre deux repères au sol). |

---

### Extension : fine-tuning (étude comparative)

La section 3 écarte le fine-tuning **au départ**. Il est prévu comme extension, déclenchée par les mesures :
si le modèle pré-entraîné échoue sur des véhicules locaux (triporteurs, petits taxis), une vue plongeante
ou la nuit. Il ne remplace pas le modèle pré-entraîné : il est retenu seulement s'il améliore le WAPE sur le
même jeu de test local.

| Élément | Choix |
|---|---|
| Données d'entraînement | 300 à 500 images des vidéos de **réglage** (1 image/s), pré-annotées par un grand YOLO puis corrigées à la main (CVAT), + jeux publics (UA-DETRAC, Dhaka-AI, MIO-TCD) convertis aux classes du projet |
| Classes | `voiture, moto, bus, camion, triporteur` (nouvelle classe locale) |
| Découpage | entraînement / validation **par vidéo** ; vidéos de test **exclues** (manifeste) |
| Comparaison | baseline MOG2 / YOLO pré-entraîné / YOLO fine-tuné, même architecture, mêmes vidéos de test, même critère d'acceptation |
| Coût | annotation (1 à 2 min par image avec pré-annotation), GPU (20 à 40 min par entraînement), maintenance des poids |

Protocole détaillé : `docs/fine_tuning.md`.

---

---

## 6. Architecture

```mermaid
flowchart LR
    subgraph Donnees["Données"]
        V["data/videos<br>3 vidéos de démo (Git)"]
        A["annotations/<br>vérité terrain (Git)"]
        F["data/finetune<br>4,2 Go (DVC)"]
        S["config/scenes/*.json<br>lignes, feu, homographie"]
    end
    subgraph Essais["Mesures et entraînement"]
        E["scripts/evaluate.py<br>scripts/seuils.py"]
        T["scripts/train_finetune.py"]
        M[("mlflow.db<br>runs, data_md5")]
    end
    W["models/<br>poids YOLO26 (volume, lecture seule)"]
    P["src/vehicle_counter<br>détection, suivi, comptage,<br>vitesse, feu rouge"]
    subgraph Services["Services (une image Docker)"]
        WEB["Application web Flask<br>port 5000<br>comptes, analyses, caméra, assistant"]
        API["API FastAPI<br>port 8000<br>X-API-Key, CORS, 429"]
    end
    DB[("instance/trafficvision.db<br>SQLite")]
    LLM["LLM : OpenAI (internet)<br>ou Ollama 127.0.0.1:11434"]
    U["Navigateur<br>ingénieur, agent, admin"]
    C["Programmes clients<br>scripts, tableau de bord"]
    V --> E
    A --> E
    F --> T
    T --> W
    E --> M
    T --> M
    W --> P
    S --> P
    P --> WEB
    P --> API
    WEB --> DB
    WEB --> LLM
    API --> LLM
    U -->|"HTTP 5000"| WEB
    C -->|"HTTP 8000 + X-API-Key"| API
```

| Partie | Où elle tourne | Dossier, port |
|---|---|---|
| Pipeline de vision (détection YOLO26n, ByteTrack, comptage, vitesse, feu rouge) | dans l'application web et dans l'API, sur le processeur | `src/vehicle_counter/` |
| Application web (personnes) | conteneur `web` ou `python run_web.py` | port 5000 ; base et vidéos importées dans `instance/` |
| API (programmes) | conteneur `api` ou `uvicorn vehicle_counter.api.main:app` | port 8000 ; journal dans `logs/` |
| Clé API, CORS | lues dans `.env` au démarrage | `TRAFFICVISION_API_KEY`, `TRAFFICVISION_ADMIN_API_KEY`, `TRAFFICVISION_CORS_ORIGINS` (par défaut `http://localhost:5000`) |
| Poids du modèle | hors de l'image, montés en lecture seule | `models/` ; sinon téléchargés par Ultralytics |
| Assistant (RAG) | index en mémoire, reconstruit au démarrage ; génération par OpenAI ou Ollama | documents `README.md`, `docs/`, `docs/adr/` |
| Suivi des essais | sur le PC de l'équipe | `mlflow.db`, `mlflow ui` |
| Intégration continue, image | GitHub Actions ; image sur `ghcr.io` pour un tag `v*` | `.github/workflows/projet.yml` |

Routes de l'API : `/health` et `/stats` sans clé ; `/v1/scenes`, `/v1/detect` (image),
`/v1/count` (vidéo), `/v1/question` avec la clé ; `/v1/reindex` avec la clé d'administration.
Décisions détaillées : ADR 002, 003, 005, 006, 010.

## 7. Choix technologiques

| Outil | Contrainte à laquelle il répond | Ce qu'on a abandonné |
|---|---|---|
| YOLO26n pré-entraîné (Ultralytics) | les 4 classes sont dans COCO ; le PC n'a pas de carte graphique : le plus petit modèle tient 26,7 img/s avec une image sur deux | le fine-tuning (plus mauvais sur le test, ADR 004) ; YOLO26s, sauf pour la vue de haut du parking ; la licence AGPL-3.0 interdit un produit fermé sans licence payante |
| ByteTrack | identifiant stable sans entraînement, déjà intégré à Ultralytics, garde les détections faibles | BoT-SORT (sa compensation du mouvement de caméra ne sert à rien pour une caméra fixe et ralentit le suivi) |
| Règles géométriques (ligne, zone d'arrêt, homographie) | l'ingénieur doit pouvoir vérifier pourquoi un véhicule est compté ou signalé | un modèle de bout en bout qui compterait directement : pas d'explication, pas de données pour l'entraîner |
| MOG2 (OpenCV) comme baseline | la méthode la plus simple, sans apprentissage, sur les mêmes lignes | aucune : elle n'est là que pour mesurer le gain |
| Flask + Flask-Login + SQLite | comptes, rôles et pages pour des personnes, sans serveur de base de données à installer | Streamlit (premier tableau de bord, gardé pour l'analyse hors ligne) : pas de comptes ni de rôles ; PostgreSQL : inutile pour quelques utilisateurs |
| FastAPI + Pydantic | une API pour les programmes, avec validation (422) et documentation `/docs` automatiques | ajouter des routes JSON à Flask : il faudrait écrire la validation à la main (ADR 010) |
| BM25 + embeddings, OpenAI ou Ollama | l'assistant doit citer la documentation ; Ollama permet de tout garder sur le PC | un LLM seul (invente des réponses) ; une base vectorielle (inutile pour 180 passages) |
| MLflow (fichier SQLite) | retrouver le réglage et les données de chaque mesure | un serveur MLflow partagé : rien à héberger pour 4 personnes |
| DVC (stockage dans un dossier partagé) | 4,2 Go d'images de fine-tuning et des poids hors de Git | Git LFS : les fichiers resteraient chez GitHub, dont l'espace LFS gratuit est limité ; DVC marche avec n'importe quel dossier partagé |
| Docker + Compose | la démonstration doit tourner sur une machine sans `.venv` | une installation manuelle sur la machine de soutenance ; la webcam du PC n'est plus accessible depuis le conteneur sous Windows (ADR 005) |
| GitHub Actions + ghcr.io | les tests tournent sur une machine neuve à chaque pull request ; l'image publiée est celle qui a passé les tests | publier à la main depuis un PC (rien ne garantit que les tests ont tourné) |
| ruff | un seul outil rapide pour les erreurs et l'ordre des imports, lancé par la CI | flake8 + isort (deux outils, plus lents) |

## 8. Risques, éthique, confidentialité

**Secrets.** Clés API, clé OpenAI, clé de session et mot de passe de l'administrateur sont dans `.env`,
ignoré par Git et par l'image Docker. `.env.example` ne contient que « changez-moi », et une valeur
laissée ainsi compte comme absente. Aucune clé OpenAI n'est dans l'historique Git. Un ancien mot de
passe initial de l'administrateur l'est : il doit être changé sur toute base existante (audit M7,
`docs/audit_securite.md`, réservé aux administrateurs).

**Coût d'une erreur, et pour qui.** Une fausse alerte de feu rouge vise un conducteur innocent : c'est
l'erreur la plus grave, comptée 5 fois plus cher qu'une infraction manquée pour choisir les seuils
(ADR 009). Une erreur de comptage fausse le plan de feux : elle coûte du temps aux usagers d'un axe. Le
seuil retenu (conf 0,10) a un coût nul sur le jeu de test ; avec 0,25 ou plus, une infraction est manquée.

**Données personnelles.** Plaques et visages sont des données personnelles (loi 09-08, CNDP). Le système
ne lit pas les plaques, floute les personnes détectées, ne garde que des comptages et des identifiants
de suivi anonymes. Le journal de l'API ne garde ni adresse IP ni image. Le journal d'activité de
l'application web garde l'adresse IP des connexions (pour bloquer les essais de mot de passe) : une
durée de conservation reste à fixer avant un vrai déploiement. Seules les trois vidéos de démonstration
autorisées sont publiées ; les vidéos importées restent dans `instance/`, hors de Git.

**Place de la décision humaine.** Le système ne sanctionne personne et ne change pas les feux. Chaque
alerte porte un clip et reste « à valider » tant qu'un agent ne l'a pas acceptée ou rejetée ; la
décision est enregistrée avec son auteur. Les comptages servent à l'ingénieur, qui décide du plan de
feux. L'assistant cite ses sources et répond « Je ne trouve pas la réponse dans les documents. »
plutôt que d'inventer (ADR 008).

**Autres risques.** Une caméra déplacée ou la nuit dégradent le comptage sans prévenir : la dérive des
images est surveillée (`trafficvision-drift`, ADR 006). Un document piégé pourrait donner des ordres à
l'assistant : les phrases qui ressemblent à des ordres sont retirées à l'indexation, et la consigne dit
que les documents sont des données.

## 9. Limites, hors périmètre

**Ce que le système ne fait pas encore**
- Un jeu de test assez grand : 2 vidéos, 15 franchissements, 2 infractions, au lieu des 6 vidéos et
  60 minutes prévues ; aucune vidéo marocaine ni de nuit. Le WAPE de 0 % ne prouve presque rien, et le
  carrefour a servi à mettre au point plusieurs règles : ses résultats sont optimistes.
- Le temps réel sur toutes les images : 10,5 img/s sur processeur (critère : 25), atteint seulement avec
  une image sur deux (26,7 img/s). Verdict officiel : 6 critères sur 7.
- Les nuits profondes (WAPE 81,8 % en simulation) et la pluie (27,3 %).
- Une vitesse validée sur une vraie route : seulement 0,43 km/h d'erreur sur une vidéo synthétique.
- Les triporteurs et charrettes (absents de COCO) : le fine-tuning prévu n'a pas donné un meilleur modèle.
- Le floutage des plaques ; la durée de conservation des adresses IP ; HTTPS sur un serveur.
- La détection de la pluie par la surveillance de dérive.

**Ce qu'il ne fera pas**
- Lire les plaques, identifier une personne ou envoyer une contravention.
- Commander les feux lui-même : il conseille l'ingénieur, il ne remplace pas le contrôleur de feux.
- Fonctionner avec une caméra qui bouge (drone, caméra embarquée) : les lignes et l'homographie
  supposent une caméra fixe.

### Décisions (ADR)
| ADR | Sujet |
|---|---|
| 001 | approche : détection + suivi + règles, baseline MOG2 |
| 002 | validation des entrées de l'API |
| 003 | clé API, rôles, CORS, secrets |
| 004 | choix du modèle de détection |
| 005 | contenu de l'image Docker |
| 006 | intégration continue, déploiement, retour arrière, surveillance |
| 007 | taille des morceaux de l'assistant |
| 008 | réponses et citations de l'assistant |
| 009 | seuils choisis par le coût des erreurs |
| 010 | Flask pour les personnes, FastAPI pour les programmes |
| 011 | ce que gardent Git, DVC et MLflow |


### Références
- Wen L. et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, Computer Vision and Image Understanding, 2020 — arXiv:1511.04136
- Luo Z. et al., *MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization*, IEEE TIP, 2018
- Ultralytics YOLO, licence AGPL-3.0 — https://www.ultralytics.com/license
- Loi n° 09-08 relative à la protection des personnes physiques à l'égard du traitement des données à caractère personnel (Maroc) — CNDP

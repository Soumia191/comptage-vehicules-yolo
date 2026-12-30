# 🚦 Comptage de véhicules avec YOLO (pré-entraîné et fine-tuné)

Système de vision qui, à partir de la vidéo d'une caméra fixe sur un carrefour :

- **compte les véhicules** par ligne virtuelle, par sens et par classe (voiture, moto, bus, camion) ;
- agrège les comptages **par tranches de 15 min**, la donnée utile pour régler un plan de feux ;
- **estime la vitesse** de chaque véhicule (homographie image → sol, en km/h) ;
- produit des **alertes « franchissement au feu rouge »** (et, en option, d'excès de vitesse) avec un clip
  vidéo, que l'opérateur **valide ou rejette** ;
- se compare à une **baseline** (soustraction de fond MOG2) et s'évalue selon le **critère d'acceptation**
  de l'étude de conception (`docs/etude_conception.md`) ;
- fournit une chaîne de **fine-tuning** complète (extraction d'images, pré-annotation, correction CVAT,
  jeux publics, entraînement, comparaison pré-entraîné / fine-tuné), avec une classe locale `triporteur`
  (section 12 et `docs/fine_tuning.md`) ;
- s'utilise par une **application web** (Flask : comptes et rôles, analyses, caméra en direct,
  assistant IA) et par une **API REST** (FastAPI, clé API) pour d'autres programmes ;
- se livre en **image Docker** construite et publiée par l'intégration continue, avec le suivi des
  essais (MLflow), des gros fichiers (DVC) et de la dérive des images.

**Version 1.0.0.** Documents : étude de conception (`docs/etude_conception.md`), fiche du modèle
(`docs/model_card.md`), décisions (`docs/adr/`), déploiement (`docs/deploiement.md`).

Projet EMSI — 5e année IA & Data Science, équipe de 4.

---

## Sommaire

1. [Installation](#1-installation)
2. [Démarrage rapide (démo)](#2-démarrage-rapide-démo)
3. [Utiliser vos propres vidéos](#3-utiliser-vos-propres-vidéos)
4. [Tableau de bord](#4-tableau-de-bord)
5. [Fichiers d'entrée et de sortie](#5-fichiers-dentrée-et-de-sortie)
6. [Lien avec l'étude de conception](#6-lien-avec-létude-de-conception)
7. [Résultats sur la vidéo de démo](#7-résultats-sur-la-vidéo-de-démo)
8. [Performances sur CPU](#8-performances-sur-cpu)
9. [Limites connues](#9-limites-connues)
10. [Architecture du code](#10-architecture-du-code)
11. [Licences et données personnelles](#11-licences-et-données-personnelles)
12. [Fine-tuning du modèle](#12-fine-tuning-du-modèle)
13. [Assistant IA (RAG)](#13-assistant-ia-rag)
14. [Application web](#14-application-web)
15. [API REST](#15-api-rest)
16. [Docker, intégration continue, livraison](#16-docker-intégration-continue-livraison)
17. [Suivi des essais, des données et de la dérive](#17-suivi-des-essais-des-données-et-de-la-dérive)
18. [Décisions et documents](#18-décisions-et-documents)

---

## 1. Installation

Python 3.11 ou plus récent (développé avec Python 3.13 et 3.14). Les versions des bibliothèques sont
figées dans les fichiers `requirements*.txt` :

| Fichier | Pour |
|---|---|
| `requirements.txt` | le pipeline, le tableau de bord Streamlit, les tests |
| `requirements-web.txt` | + l'application web Flask |
| `requirements-api.txt` | l'API FastAPI |
| `requirements-dev.txt` | tout ce qu'il faut pour développer et lancer tous les tests, + ruff |
| `requirements-mlops.txt` | MLflow et DVC |
| `requirements-docker.txt` | ce qui entre dans l'image Docker |

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e .
```

`pip install -e .` installe aussi les commandes `trafficvision-count`, `trafficvision-api`,
`trafficvision-drift` et `trafficvision-rag-eval`.

> **Sous Linux sans GPU NVIDIA**, installez d'abord PyTorch en version CPU, sinon pip télécharge
> plusieurs Go de bibliothèques CUDA inutiles :
> `pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`
> Sous Windows, la version PyPI par défaut est déjà la version CPU.

Vérification :

```bash
python -m pytest -q
ruff check .
```

186 tests, sans GPU ; quelques-uns téléchargent `yolo26n.pt` la première fois (réseau requis). Le test de
l'intégration continue est sauté hors du dépôt du groupe (il cherche `../.github/workflows/projet.yml`).

Les poids YOLO (`yolo26n.pt`, `yolo26s.pt`…) sont téléchargés automatiquement au premier lancement.

## 2. Démarrage rapide (démo)

La vidéo `data/videos/demo_parking.mp4` (licence CC BY 4.0) est fournie avec sa scène et sa vérité terrain.

```bash
# 1. Système : YOLO pré-entraîné + ByteTrack
python scripts/run.py --video data/videos/demo_parking.mp4        # scène et modèle conseillé (yolo26s) retrouvés automatiquement

# 2. Baseline : soustraction de fond MOG2
python scripts/run.py --video data/videos/demo_parking.mp4 --method baseline

# 3. Évaluation selon le critère d'acceptation
python scripts/evaluate.py --gt annotations/demo_parking_gt_counts.csv --pred outputs/yolo --baseline outputs/baseline --gt-violations annotations/demo_parking_gt_violations.csv --manifest annotations/manifest.csv --out reports/demo

# 4. Tableau de bord
streamlit run app/dashboard.py
```

Ajoutez `--show` à `run.py` pour voir la vidéo annotée pendant le traitement.

**Sans vraie vidéo**, une scène synthétique (vérité terrain exacte, feu lu par couleur) permet de
tester toute la chaîne :

```bash
python scripts/make_synthetic_video.py --out data/synthetic
python scripts/run.py --video data/synthetic/synthetic.mp4 --scene data/synthetic/synthetic_scene.json --method baseline
python scripts/evaluate.py --gt data/synthetic/synthetic_gt_counts.csv --pred outputs/baseline/synthetic --gt-violations data/synthetic/synthetic_gt_violations.csv --gt-speeds data/synthetic/synthetic_gt_speeds.csv --out reports/synthetic
```

(YOLO ne reconnaît pas les rectangles de la vidéo synthétique : elle sert à la baseline, au feu et à l'évaluation.)

## 3. Utiliser vos propres vidéos

### 3.1 Décrire la scène (une fois par caméra)

```bash
python scripts/calibrate_scene.py --video data/videos/carrefour_01.mp4 --out config/scenes/carrefour.json
```

Dans la fenêtre : `l` ligne de comptage (2 clics), `s` ligne d'arrêt du feu (2 clics), `t` zone du feu
tricolore (2 clics), `h` homographie (4 clics sur les coins d'un rectangle au sol de dimensions connues,
par exemple une voie de 3,5 m × 10 m entre deux marquages), `a` ancrage, `v` limite de vitesse,
`u` annuler, `w` enregistrer, `q` quitter. Les noms et les dimensions sont demandés dans le terminal.

- **La flèche jaune indique le sens « pos »** de chaque ligne ; vous nommez ce sens (ex. `entrant`) et le sens opposé.
- **Ancrage** : `bottom_center` (bas de la boîte = contact au sol) pour une caméra en perspective ;
  `center` pour une vue de dessus.
- **État du feu** : `hsv` (lecture de la couleur dans la zone `t`), `cycle` (cycle fixe connu),
  `intervals` (intervalles de rouge annotés) ou `none`. Exemple de cycle à mettre dans le JSON :
  `"traffic_light": {"mode": "cycle", "cycle_s": 90, "red_start_s": 0, "red_duration_s": 40, "yellow_duration_s": 3, "offset_s": 12}`

Ajoutez ensuite dans le JSON la liste des vidéos filmées par cette caméra, pour que `run.py` et le
tableau de bord choisissent **automatiquement** la bonne scène (et refusent celle d'une autre caméra) :
`"videos": ["carrefour_01", "carrefour_02"]`. Champ facultatif `"weights": "yolo26s.pt"` : modèle
conseillé pour cette vue (ex. vue de dessus).

**Sans scène : comptage sans ligne.** Pour une vidéo quelconque, sans rien décrire :

```bash
python scripts/run.py --video data/videos/ma_rue.mp4 --sans-ligne
```

Chaque véhicule suivi et en mouvement est compté une fois, sur toute l'image (les véhicules garés ou
arrêtés sont ignorés, les changements d'identifiant après une occultation sont rattachés). Le sens est la
direction du déplacement dans l'image ; vitesse approximative seulement quand l'angle s'y prête (vue de
dessus, véhicule vu de côté), exacte après une calibration en 4 clics dans le site ; pas de feu rouge.
C'est aussi ce que fait
l'application web pour une vidéo dont la caméra est inconnue (scène `config/scenes/image_entiere.json`).
Le comptage par ligne reste plus précis pour un plan de feux : il donne un sens par voie et ignore le
trafic qui ne passe pas par la section étudiée.

### 3.2 Annoter la vérité terrain (jeu de test)

```bash
python scripts/annotate_counts.py --video data/videos/carrefour_01.mp4 --scene config/scenes/carrefour.json --out annotations/gt_counts.csv --violations-out annotations/gt_violations.csv
```

Quand un véhicule franchit une ligne, appuyez sur le chiffre correspondant (ligne + sens, voir la légende) ;
`c m b p` change la classe, `v` marque une infraction au feu rouge, `u` annule, `espace` lecture/pause,
`a s d f` déplacement image par image. Le fichier est complété (plusieurs vidéos possibles).
Contrôle rapide : `python scripts/line_scan.py --video ... [--events outputs/yolo/<vidéo>/events.csv]`
produit une image où chaque véhicule laisse une trace (le temps de gauche à droite), avec les
franchissements détectés superposés. Protocole complet : `docs/protocole_jeu_de_test.md`.

Déclarez ensuite les vidéos dans `annotations/manifest.csv` :

```csv
video,condition,split
carrefour_01,jour,reglage
carrefour_02,jour,test
carrefour_03,nuit,test
```

Les vidéos `reglage` servent à ajuster les lignes et les seuils ; **seules les vidéos `test` sont évaluées**.

### 3.3 Analyser et évaluer

```bash
python scripts/run.py --video data/videos/ --start-time 2026-11-20T08:00:00     # chaque vidéo avec SA scène
python scripts/run.py --video data/videos/ --method baseline
python scripts/evaluate.py --gt annotations/gt_counts.csv --pred outputs/yolo --baseline outputs/baseline --gt-violations annotations/gt_violations.csv --manifest annotations/manifest.csv --out reports/test
```

Options utiles de `run.py` : `--weights yolo26s.pt` (plus précis), `--stride 2` (1 image sur 2, plus rapide),
`--device 0` (GPU), `--max-frames 500` (essai rapide), `--no-video`.
Options de `evaluate.py` : `--by-class` (comptage par classe), `--gt-speeds` (vitesses de référence),
`--strict` (code de sortie 1 si le critère n'est pas atteint, utile en intégration continue).

## 4. Tableau de bord

```bash
streamlit run app/dashboard.py
```

Interface « TrafficVision AI » (thème dans `.streamlit/config.toml`, charte graphique dans `app/ui.py`).

| Page | Contenu |
|---|---|
| Vue d'ensemble | indicateurs de toutes les analyses, chaîne de traitement, historique |
| Analyser une vidéo | import d'une vidéo, choix de la scène, YOLO ou baseline, barre de progression |
| Résultats | véhicules par direction et par classe, histogramme par tranche de 15 min, vitesses, **alertes avec clip et décision de l'opérateur**, vidéo annotée |
| Évaluation | critère d'acceptation (✅ / ❌), rapport Markdown téléchargeable |
| Assistant IA (RAG) | chatbot qui répond en langage naturel à partir de la documentation et des résultats (section 13) |

## 5. Fichiers d'entrée et de sortie

**Sorties** d'une analyse (`outputs/<méthode>/<vidéo>/`) :

| Fichier | Contenu |
|---|---|
| `events.csv` | un franchissement par ligne : `video, frame, timestamp_s, track_id, line_id, direction, direction_sign, class_name, confidence, speed_kmh` |
| `counts_15min.csv` | comptages par tranche, ligne, sens, classe (+ heure réelle si `--start-time`) |
| `violations.csv` | alertes : `type` (`feu_rouge`, `exces_vitesse`), horodatage, piste, vitesse, durée du rouge, chemin du clip |
| `clips/*.mp4` | 2 s avant et 2 s après chaque alerte (personnes floutées) |
| `annotated.mp4` | vidéo annotée (boîtes, identifiants, vitesses, lignes, état du feu, compteurs) |
| `run_meta.json` | paramètres, scène, images/s de traitement, facteur temps réel |

**Vérité terrain** (`annotations/`) :

| Fichier | Colonnes |
|---|---|
| comptages | `video, line_id, direction, class_name, timestamp_s` |
| infractions | `video, type, timestamp_s` |
| vitesses (optionnel) | `video, line_id, timestamp_s, speed_kmh` (voir `TEMPLATE_gt_speeds.csv`) |
| manifeste | `video, condition, split` |

La colonne `video` contient le nom du fichier vidéo sans extension.

## 6. Lien avec l'étude de conception

| Étude de conception (`docs/etude_conception.md`) | Implémentation |
|---|---|
| 1–2. Ingénieur trafic, plan de feux hebdomadaire / mensuel | `counts_15min.csv`, page « Résultats » du tableau de bord |
| 2. Fausse alerte feu rouge = coût le plus élevé | alerte + clip, **validation humaine** obligatoire ; délai de grâce `grace_s` ; critère de précision ≥ 0,90 |
| 2. Surcomptage ≈ sous-comptage | WAPE (erreur absolue, symétrique) |
| 3. DL pré-entraîné + suivi + règles | `detector.py` (YOLO COCO + ByteTrack), `counter.py`, `speed.py`, `traffic_light.py`, `violations.py` |
| 3. Pistes courtes, hésitation de classe | `min_track_hits`, vote de classe pondéré sur toute la piste |
| 4. Données personnelles (loi 09-08) | aucune lecture de plaque, floutage des personnes, seuls des comptages agrégés sont conservés |
| 5. Baseline MOG2 | `baseline.py` (mêmes lignes, même compteur, mêmes sorties) |
| 5. WAPE par tranche de 15 min + F1 des franchissements | `evaluation.py` |
| 5. Critère d'acceptation | `config/default.yaml` → `acceptance`, appliqué par `scripts/evaluate.py` |

Seuils du critère (modifiables dans `config/default.yaml`) : WAPE ≤ 10 % de jour (et pour la pire direction),
≤ 20 % de nuit, F1 ≥ 0,90, gain ≥ 2× par rapport à la baseline, ≥ 25 img/s, précision des alertes ≥ 0,90,
rappel ≥ 0,70, MAE vitesse ≤ 5 km/h.

## 7. Résultats sur les vidéos de démo

Mesurés le 19/12/2026 sur un CPU à 2 cœurs, sans GPU, **chaque vidéo analysée avec sa propre scène**
(rapport : `reports/demo/evaluation_report.md`). Jeu de test : `demo_parking` + `demo_carrefour_feu`,
15 franchissements et 2 infractions au feu rouge annotés.

| | Système (modèle conseillé par la scène) | Baseline MOG2 |
|---|---|---|
| Franchissements prédits / réels | 15 / 15 | 20 / 15 |
| WAPE / F1 des franchissements | **0 % / 100 %** | 33,3 % / 80 % |
| Alertes feu rouge (réel : 2) | **2 correctes, 0 fausse** | 2 correctes, 1 fausse |
| Images/s (CPU 2 cœurs, vidéo annotée écrite) | 10,5 | 55–85 |

Modèle conseillé par la scène (champ `weights` du JSON) : `yolo26s` pour la vue de dessus du parking
(hors distribution pour COCO, `yolo26n` n'y détecte presque rien), `yolo26n` (défaut) pour la vue en
perspective du carrefour. **Ce choix est fixé par le type de vue**, il était documenté avant cette
évaluation ; avec un seul modèle pour tout, voir le tableau ci-dessous.

| `demo_carrefour_feu` (51 s, 11 franchissements, 1 infraction) | YOLO26n | YOLO26s | Baseline MOG2 |
|---|---|---|---|
| Franchissements prédits / réels | 11 / 11 | 11 / 11 | 16 / 11 |
| WAPE / F1 | 0 % / 100 % | 0 % / 100 % | 45,5 % / 74,1 % |
| Alerte feu rouge | **détectée** (reconstituée, 18,1 s) | manquée | détectée (17,6 s) + 1 fausse |
| Images/s (CPU 2 cœurs) | 14,1 | 6,0 | 55 |

À retenir :

- **L'alerte feu rouge du carrefour est maintenant détectée** grâce au raccordement de pistes sous
  occultation (section 9) : le SUV en infraction, masqué par un pick-up puis par un piéton, perd son
  identifiant en passant la ligne ; le détecteur raccorde la piste perdue avant la ligne et la piste
  née après. L'alerte est marquée « franchissement reconstitué » pour que l'opérateur regarde le clip
  avec attention. Avec YOLO26s, les identifiants se comportent autrement et le raccord ne se fait pas :
  le résultat dépend du suivi, il doit être confirmé sur d'autres vidéos.
- **Vérité terrain corrigée** : l'infraction était annotée à 16,5 s alors que le véhicule est arrêté
  avant la ligne jusqu'à ≈ 17,9 s et la franchit vers 18,2 s (preuve image par image et justification :
  `annotations/CORRECTIONS.md`). À faire confirmer par un second annotateur.
- **Biais** : les seuils anti-doublon et les paramètres de raccordement ont été réglés en regardant
  `demo_carrefour_feu`, classée « test ». Les 100 % sont donc optimistes : **il faut de nouvelles
  vidéos de test jamais regardées** (protocole : `docs/protocole_jeu_de_test.md`).
- **2 vidéos de test, c'est trop peu pour conclure** ; la condition « nuit » n'est pas encore mesurée
  (la vidéo d'autoroute de nuit a sa scène mais pas encore de vérité terrain).

### Vitesses (après correction des scènes)

Les anciennes analyses avaient été lancées avec la scène d'une autre caméra (`demo_parking`), d'où
des vitesses absurdes (0,9 km/h sur autoroute, 222 km/h). Avec la bonne scène :

| Vidéo | Scène | Véhicules | Vitesse médiane (p10–p90) | Vraisemblance |
|---|---|---|---|---|
| `demo_autoroute` (trafic en accordéon) | `demo_autoroute` | 51 | 51 km/h (42–64) | cohérent avec un trafic dense |
| `Enregistrement 2026-12-10` (autoroute de nuit) | `autoroute_nuit` (nouvelle) | 57 | 117 km/h (79–129) | cohérent avec une autoroute américaine |
| `road_traffic` | `road_traffic` | 329 | n/d (pas d'homographie) | — |

Ces vitesses restent **non validées** (pas de véhicule de référence) : la calibration est estimée sur
le marquage au sol. Pour la valider : un véhicule de l'équipe passe à vitesse constante connue
(compteur ou GPS), et `--gt-speeds` mesure l'erreur (critère : MAE ≤ 5 km/h).

## 8. Performances : le temps réel

Le critère demande ≥ 25 img/s. Mesure avec `scripts/benchmark.py` sur `demo_carrefour_feu`,
CPU 2 cœurs, sans écrire la vidéo annotée (`reports/benchmark/`) :

| Modèle | imgsz | 1 image sur | img/s effectifs | ≥ 25 img/s | F1 | WAPE |
|---|---|---|---|---|---|---|
| yolo26n | 640 | 1 | 15,9 | ❌ | 100 % | 0 % |
| **yolo26n** | **640** | **2** | **32,0** | ✅ | **100 %** | **0 %** |
| yolo26n | 640 | 3 | 50,2 | ✅ | 100 % | 0 % |
| yolo26n | 480 | 2 | 48,0 | ✅ | 100 % | 0 % |
| yolo26n | 480 | 3 | 66,5 | ✅ | 100 % | 0 % |
| yolo26s | 640 | 2 | 11,6 | ❌ | 88 % | 27,3 % |

- **Le temps réel est atteint sur un simple CPU** avec `yolo26n` et `--stride 2`, sans perte de
  F1. Sur la vidéo complète avec ce réglage (`reports/temps_reel/`), le critère d'acceptation est
  entièrement atteint sur `demo_carrefour_feu`, alerte feu rouge comprise (26,7 img/s, clip compris).
- Réglage conseillé : le **moins agressif** qui tient 25 img/s (sauter plus d'images ou réduire la
  résolution peut faire manquer motos et véhicules lointains, ce qu'une seule vidéo ne mesure pas).
- Écrire la vidéo annotée coûte environ 40 % du débit : en exploitation, `--no-video` (les clips
  d'alerte sont toujours enregistrés).
- Sur votre machine : `python scripts/benchmark.py --video data/videos/demo_carrefour_feu.mp4`,
  avec `--device 0` (GPU NVIDIA) ou `--openvino` (CPU Intel). Le tableau est écrit dans `reports/benchmark/`.

## 9. Limites connues

- **Scène d'une autre caméra** : analyser une vidéo avec les lignes et la calibration d'une autre
  caméra donne des comptages et des vitesses faux sans aucune erreur visible. Désormais, `run.py`
  (par défaut `--scene auto`) et le tableau de bord associent chaque vidéo à sa scène (champ `videos`
  du JSON ou nom identique), refusent une scène qui ne correspond pas, et la page Résultats signale
  les anciennes analyses concernées.
- **Occultation au passage de la ligne d'arrêt** : le raccordement de pistes (`violations.py`) ne
  s'applique que si la piste disparaît juste avant la ligne et réapparaît juste après, dans le
  prolongement du segment, en moins de 1,5 s, avec un gabarit compatible. Au-delà, l'infraction est
  manquée. Une alerte reconstituée est toujours signalée comme telle.
- **Changement d'identifiant** (occlusion longue derrière un bus) : un véhicule peut être compté deux
  fois sur la même ligne. Deux garde-fous (`counting.duplicate_iou`, `counting.duplicate_containment`)
  écartent une seconde piste posée sur un véhicule déjà compté, mais pas une piste recréée après une
  longue disparition. Le F1 des franchissements sert à le détecter.
- **Nuit, pluie, contre-jour** : performances à mesurer séparément (condition `nuit` du manifeste).
- **Plaques d'immatriculation non floutées** : seules les personnes le sont. Avant de partager un clip
  hors de l'équipe, floutez-le ou ajoutez un détecteur de plaques.
- **Lecture HSV du feu** : la zone doit être serrée autour des lampes ; un panneau rouge dans la zone
  fausse la lecture. Le mode `cycle` est plus fiable si le plan de feux est connu.
- **Vitesse** : sa précision dépend de la calibration. Mesurez un rectangle réel au sol et vérifiez avec
  un véhicule de test (fichier `--gt-speeds`).
- **Vidéo de démo du parking** : la phase rouge est simulée et l'échelle (≈ 0,0176 m/pixel) est estimée
  à partir de la longueur d'une Toyota Prius (≈ 4,5 m).

## 10. Architecture du code

```
comptage-vehicules-yolo/
├── app/dashboard.py              Tableau de bord Streamlit (5 pages)
├── app/ui.py                     Charte graphique : CSS, cartes KPI, thème des graphiques
├── config/
│   ├── default.yaml              Modèle, seuils, critère d'acceptation
│   ├── finetune.yaml             Classes du modèle fine-tuné, correspondance des jeux publics, entraînement
│   └── scenes/*.json             Lignes, ligne d'arrêt, feu, homographie (coordonnées 0–1), une par caméra
├── web/                          Application web Flask (comptes, analyses, caméra, assistant, administration)
├── run_web.py                    Lancement de l'application web (port 5000)
├── src/vehicle_counter/
│   ├── api/                      API REST FastAPI : réglages, clé et rôles, schémas, surveillance
│   ├── cli.py                    Commande trafficvision-count
│   ├── drift.py                  Surveillance de la dérive des images (trafficvision-drift)
│   ├── tracking.py               Runs MLflow (paramètres, métriques, data_md5)
│   ├── rag.py, rag_eval.py       Assistant (recherche, seuil, citations) et son évaluation hit@k
│   ├── config.py                 Chargement YAML / JSON (LineSpec, SceneConfig…)
│   ├── detector.py               YOLO pré-entraîné COCO + ByteTrack
│   ├── baseline.py               MOG2 + contours + suivi par centroïdes (algorithme hongrois)
│   ├── geometry.py               Côté d'une ligne, franchissement de segment, homographie
│   ├── counter.py                Comptage (une fois par piste et par ligne, vote de classe)
│   ├── speed.py                  Vitesse km/h (fenêtre glissante + médiane)
│   ├── traffic_light.py          Feu : HSV, cycle, intervalles
│   ├── violations.py             Feu rouge, excès de vitesse, clips
│   ├── pipeline.py               Boucle vidéo complète et écriture des sorties
│   ├── aggregation.py            Tranches de 15 min
│   ├── evaluation.py             WAPE, F1, précision / rappel, MAE, critère, rapport
│   ├── finetune.py               Extraction, pré-annotation, convertisseurs (YOLO, UA-DETRAC, MIO-TCD),
│   │                             jeu de données sans fuite, entraînement
│   ├── synthetic.py              Vidéo synthétique avec vérité terrain exacte
│   ├── visualization.py          Dessin des annotations
│   └── video_io.py               Lecture / écriture vidéo, conversion H.264
├── scripts/                      run, evaluate, benchmark, line_scan, calibrate_scene, annotate_counts, make_synthetic_video
│                                 extract_frames, autolabel, build_dataset, train_finetune, compare
├── annotations/                  Vérité terrain de la démo, manifeste, modèle pour les vitesses
├── data/videos/                  Vidéos (démo fournie)
├── docs/etude_conception.md      Étude de conception, version finale (sections 1 à 9)
├── docs/model_card.md            Fiche du modèle
├── docs/adr/                     Décisions d'architecture (ADR 001 à 011)
├── docs/deploiement.md, mlops.md Docker, publication, retour arrière ; MLflow, DVC, dérive
├── docs/audit_securite.md        Audit de sécurité (réservé aux administrateurs)
├── rag_eval/                     Questions de test de l'assistant (hit@k, hors corpus, attaques)
├── reports/seuils/               Choix des seuils par le coût (scripts/seuils.py)
├── Dockerfile, compose.yaml      Image et lancement des deux services
├── deploy/                       Déploiement depuis l'image publiée
├── docs/fine_tuning.md           Protocole de fine-tuning, jeux de données, CVAT, GPU
├── docs/protocole_jeu_de_test.md Agrandir le jeu de test (tournage, annotation, nuit, feu rouge)
├── reports/demo/                 Rapport d'évaluation de la démo
└── tests/                        186 tests pytest
```

Chaîne de traitement, pour chaque image :

```
image ─► YOLO + ByteTrack (ou MOG2 + centroïdes) ─► pistes {id, boîte, classe, confiance}
          ├─► point d'ancrage ─► homographie ─► vitesse (km/h)
          ├─► franchissement des lignes de comptage ─► events.csv ─► counts_15min.csv
          ├─► état du feu (HSV / cycle / intervalles)
          └─► franchissement de la ligne d'arrêt + feu rouge depuis > grace_s ─► alerte + clip
```

## 11. Licences et données personnelles

- **Ultralytics YOLO** : AGPL-3.0. Conforme pour un projet académique publié en open source ;
  licence Enterprise requise pour un déploiement fermé ou commercial.
- **Vidéo de démo** : Intel `sample-videos`, CC BY 4.0 (voir `data/videos/ATTRIBUTION.md`).
- **Jeux publics pour le fine-tuning** : UA-DETRAC et MIO-TCD sont réservés à la recherche (citation
  obligatoire, vérifiez les conditions sur leurs pages officielles) ; Dhaka-AI (Roboflow) est en
  CC BY 4.0 ; chaque jeu de Roboflow Universe a sa propre licence. Un modèle entraîné sur un jeu non
  commercial hérite de cette restriction.
- **Loi 09-08 (Maroc)** : les vidéos de voie publique contiennent des données personnelles (plaques,
  visages). Il faut une autorisation pour filmer, supprimer les vidéos brutes après l'évaluation, ne
  partager que des clips floutés, et faire une déclaration ou une demande d'autorisation à la CNDP en
  cas de déploiement réel.

## 12. Fine-tuning du modèle

Le modèle COCO ne connaît ni les triporteurs ni la vue plongeante de certaines caméras. Le projet fournit
une chaîne complète pour l'adapter, puis **vérifier** qu'il fait mieux que le modèle pré-entraîné sur les
vidéos de test. Protocole détaillé, jeux de données publics, correction dans CVAT : `docs/fine_tuning.md`.

**Jeu prêt à l'emploi : `data/finetune/dataset_visdrone/`** (VisDrone2019-DET + 192 images de vos
vidéos de réglage, converti aux 5 classes du projet, 6 559 images d'entraînement / 652 de validation,
≈ 253 000 boîtes dont 9 600 triporteurs). Entraînement direct sur GPU :

```powershell
python scripts/train_finetune.py --data data/finetune/dataset_visdrone/data.yaml --model yolo26s.pt --name ft_visdrone_yolo26s --imgsz 960 --epochs 60 --batch -1 --device 0 --workers 2
```

Le détail du jeu (sources, découpage, limites) est dans `docs/fine_tuning.md`, section 4.3 bis.

```powershell
# 0. PyTorch voit-il le GPU ? (False = version CPU installée, voir docs/fine_tuning.md section 3)
python -c "import torch; print(torch.cuda.is_available())"

# 1. Images des vidéos de RÉGLAGE (les vidéos « test » du manifeste sont ignorées)
python scripts/extract_frames.py --videos data/videos --out data/finetune/frames

# 2. Pré-annotation par un grand modèle + archive à corriger dans CVAT
python scripts/autolabel.py --images data/finetune/frames --weights yolo26x.pt --device 0

# 3. Jeu YOLO (découpage par vidéo, + jeux publics si vous en avez)
python scripts/build_dataset.py --yolo data/finetune/cvat_export

# 4. Entraînement → models/ft_yolo26n.pt + config/finetuned_ft_yolo26n.yaml
python scripts/train_finetune.py --data data/finetune/dataset/data.yaml --model yolo26n.pt --name ft_yolo26n --device 0

# 5. Mêmes vidéos de test, trois systèmes, un tableau
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json --weights yolo26n.pt --name yolo26n_pretrained
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json --config config/finetuned_ft_yolo26n.yaml --name yolo26n_finetune
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json --method baseline
python scripts/compare.py --gt annotations/demo_carrefour_feu_gt_counts.csv --gt-violations annotations/demo_carrefour_feu_gt_violations.csv --manifest annotations/manifest.csv --baseline outputs/baseline --run "YOLO26n pré-entraîné=outputs/yolo26n_pretrained" --run "YOLO26n fine-tuné=outputs/yolo26n_finetune"
```

| Fichier | Rôle |
|---|---|
| `config/finetune.yaml` | Classes (`voiture, moto, bus, camion, triporteur`), correspondance des noms des jeux publics, paramètres d'entraînement |
| `src/vehicle_counter/finetune.py` | Extraction, pré-annotation, lecteurs YOLO / CVAT / Roboflow / UA-DETRAC / MIO-TCD, jeu sans fuite, entraînement |
| `scripts/extract_frames.py` … `compare.py` | Les 5 étapes ci-dessus |
| `tests/test_finetune.py` | Correspondance des classes, convertisseurs, absence de fuite entre entraînement, validation et test |

Le tableau de bord propose automatiquement les modèles de `models/` qui ne sont pas des poids COCO
(ex. `ft_yolo26n.pt (fine-tuné)`) et range leurs résultats dans `outputs/yolo_<nom>/`.

Un **test de la chaîne** (5 époques sur CPU, étiquettes non corrigées) est dans
`reports/fine_tuning_smoke/` : il montre que tout fonctionne de bout en bout, pas le gain réel, qui
demande des étiquettes corrigées et un entraînement complet sur GPU.

## 13. Assistant IA (RAG)

La page **Assistant IA (RAG)** du tableau de bord est un chatbot qui répond aux questions de
l'ingénieur trafic : *« Combien de camions dans le sens départ ? »*, *« Y a-t-il des alertes à
valider ? »*, *« Comment la vitesse est-elle calculée ? »*, *« Quel est le critère d'acceptation ? »*.

**Principe (Retrieval-Augmented Generation)** — `src/vehicle_counter/rag.py` :

```
documents du projet ──┐                         ┌─► BM25 (lexical, pur Python)
  README, docs/, reports/, config/, docstrings  │                                   fusion RRF ─► top-k
résultats d'une analyse ─► fiches texte chiffrées ┘─► embeddings Ollama (sémantique) ─┘
  events.csv, counts_15min.csv, violations.csv, run_meta.json
                     ─► prompt « réponds uniquement avec le contexte, cite [n] » ─► ChatGPT ou Ollama
                     ─► réponse en streaming + sources affichées
```

- **Deux sources de connaissance** : la méthode (documentation, configuration, docstrings des modules)
  et les **chiffres de l'analyse sélectionnée**, convertis en fiches texte (totaux, répartition par
  classe / ligne / sens, vitesses, tranches de 15 min, alertes). La synthèse de l'analyse est toujours
  fournie au LLM, ce qui évite les chiffres inventés.
- **Recherche hybride** : BM25 (mots exacts : `grace_s`, `WAPE`, `ByteTrack`) + similarité cosinus des
  embeddings (OpenAI `text-embedding-3-small` ou Ollama `nomic-embed-text` : synonymes, reformulations), fusionnées par *Reciprocal Rank Fusion*.
  Un léger bonus oriente les questions chiffrées vers les fiches de l'analyse et les questions
  « comment / pourquoi » vers la documentation.
- **Réponses sourcées** : chaque réponse cite ses passages `[n]`, consultables sous la réponse.
- **ChatGPT ou 100 % local** : génération par l'API OpenAI, ou par Ollama sans qu'aucune donnée ne quitte la machine (loi 09-08, section 11).
- **Mode dégradé** : sans Ollama, l'assistant renvoie les phrases les plus pertinentes des passages
  (réponse extractive), la page reste utilisable.
- **Garde-fous** (ADR 007, 008) : si aucun passage n'est assez proche de la question, l'assistant répond
  « Je ne trouve pas la réponse dans les documents. » sans appeler le LLM ; une citation `[n]` qui ne
  correspond à aucun passage fourni est retirée ; les phrases des documents qui donnent des ordres au
  modèle sont retirées à l'indexation ; les documents marqués
  `<!-- acces: admin -->` ne sont jamais montrés à un compte utilisateur.
- **Évaluation** : `trafficvision-rag-eval` mesure hit@1, hit@3 et hit@5 sur `rag_eval/questions.jsonl`
  et vérifie que les questions hors corpus sont écartées.

### Moteur de génération : ChatGPT (par défaut si une clé est configurée) ou Ollama (local)

**ChatGPT (API OpenAI)** — plus rapide et plus fluide qu'un LLM local sur CPU.

1. Créez une clé sur https://platform.openai.com/api-keys (facturation à l'usage ; `gpt-4o-mini`
   coûte une fraction de centime par question).
2. Créez le fichier `.streamlit/secrets.toml` à la racine du projet :

   ```toml
   OPENAI_API_KEY = "sk-..."
   ```

   (ou la variable d'environnement `OPENAI_API_KEY`, ou un fichier `.env`). **Ne mettez jamais la clé
   dans le code**, ne l'envoyez pas par message et ne la publiez pas : `.streamlit/secrets.toml` et
   `.env` sont exclus de Git. Une clé exposée doit être révoquée immédiatement sur la page des clés.
3. `streamlit run app/dashboard.py` : « ChatGPT · gpt-4o-mini » est sélectionné par défaut, et la
   recherche sémantique utilise les embeddings `text-embedding-3-small`.

Options : `OPENAI_MODEL` (défaut `gpt-4o-mini`), `OPENAI_EMBED_MODEL`, `OPENAI_BASE_URL`.

**Données personnelles** : avec ChatGPT, la question et les passages récupérés (documentation,
chiffres agrégés de l'analyse : aucune image, aucune plaque) sont envoyés à OpenAI. Pour un
déploiement réel, choisissez Ollama (100 % local) ou faites valider ce transfert (loi 09-08).

**Ollama (local, aucune donnée ne quitte la machine)** :

```bash
ollama pull qwen3.5:9b          # LLM de génération local
ollama pull nomic-embed-text    # embeddings pour la recherche sémantique (optionnel)
ollama serve
```

Le modèle se choisit dans la page Assistant IA. Sans ChatGPT ni Ollama, l'assistant répond en mode
extractif (les phrases les plus pertinentes des passages). Variables : `OLLAMA_HOST`,
`RAG_CHAT_MODEL` (défaut `qwen3.5:9b`), `RAG_EMBED_MODEL` (défaut `nomic-embed-text`).
Aucune dépendance Python supplémentaire. Tests : `tests/test_rag.py`.

## 14. Application web

L'interface des personnes : comptes et rôles (administrateur, utilisateur), import d'une vidéo et suivi
de l'analyse, validation des alertes, caméra en direct (webcam, caméra IP ou vidéo rejouée),
calibration en 4 clics, assistant IA, administration. Guide complet : `docs/interface_flask.md`.

```cmd
copy .env.example .env
python run_web.py
```

Puis http://127.0.0.1:5000. Le premier compte administrateur prend le mot de passe
`TRAFFICVISION_ADMIN_PASSWORD` du `.env` ; s'il manque, un mot de passe est tiré au hasard et affiché
une seule fois dans la console. Il doit être changé à la première connexion. Après 5 échecs de
connexion en 10 minutes depuis la même adresse, la connexion est bloquée 10 minutes.

## 15. API REST

Pour les programmes : un tableau de bord municipal, un script, un autre service. Les deux interfaces
appellent le même code (ADR 010).

```cmd
trafficvision-api
```

Puis http://127.0.0.1:8000/docs. Réglages dans `.env` : `TRAFFICVISION_API_KEY` (clients),
`TRAFFICVISION_ADMIN_API_KEY` (réindexation), `TRAFFICVISION_CORS_ORIGINS`, `TRAFFICVISION_LLM`
(`aucun`, `openai` ou `ollama:<modèle>`).

| Route | Clé | Rôle |
|---|---|---|
| `GET /health` | non | version, modèle et index chargés |
| `GET /stats` | non | requêtes par route et par code, durée moyenne |
| `GET /v1/scenes` | oui | scènes disponibles |
| `POST /v1/detect` | oui | une image JPEG ou PNG : véhicules détectés |
| `POST /v1/count` | oui | une vidéo : comptage par sens, alertes, vitesse |
| `POST /v1/question` | oui | question à l'assistant : réponse et sources |
| `POST /v1/reindex` | administration | reconstruit l'index de l'assistant |

Codes : 401 sans clé ou clé fausse, 403 rôle insuffisant, 413 fichier trop gros (image 10 Mo, vidéo
200 Mo), 415 mauvais format, 422 requête invalide, 429 plus de 120 requêtes par minute, 503 modèle ou
index non chargé.

```cmd
curl -H "X-API-Key: votre-cle" -F "image=@docs/img/verif_feu_rouge_demo_carrefour.jpg" http://127.0.0.1:8000/v1/detect
```

## 16. Docker, intégration continue, livraison

```cmd
docker compose up -d --build
```

Lance l'application web (port 5000) et l'API (port 8000) depuis la même image. Les poids du modèle et
les vidéos arrivent par des volumes, jamais dans l'image (ADR 005).

L'intégration continue (`.github/workflows/projet.yml`, à la racine du dépôt) lance `ruff check .` et
`pytest` sur une machine neuve à chaque pull request. Pour un tag `v*`, elle publie l'image sur
`ghcr.io`. Déploiement sur une autre machine, retour à la version précédente, surveillance :
`docs/deploiement.md`.

## 17. Suivi des essais, des données et de la dérive

- **MLflow** : `scripts/seuils.py`, `scripts/evaluate.py --mlflow` et `scripts/train_finetune.py`
  écrivent un run (paramètres, métriques, `data_md5`) dans `mlflow.db`.
- **DVC** : le jeu de fine-tuning (4,2 Go) et les poids fine-tunés restent hors de Git.
- **Dérive** : `trafficvision-drift` compare la luminosité et le contraste des images reçues par l'API à
  ceux du jeu de test.

Procédures : `docs/mlops.md`. Seuils choisis par le coût des erreurs : `reports/seuils/seuils.md`.

## 18. Décisions et documents

| Document | Contenu |
|---|---|
| `docs/etude_conception.md` | étude de conception, version finale (utilisateur, coût des erreurs, données, critère, architecture, choix, risques, limites) |
| `docs/model_card.md` | fiche du modèle : usage prévu, données, résultats, limites |
| `docs/adr/` | une décision par fichier, de 001 (approche) à 011 (Git, DVC, MLflow) |
| `docs/deploiement.md` | Docker, publication, déploiement, retour arrière |
| `docs/mlops.md` | MLflow, DVC, dérive |
| `docs/audit_securite.md` | audit de sécurité, réservé aux administrateurs |

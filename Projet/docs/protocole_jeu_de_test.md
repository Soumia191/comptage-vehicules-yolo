# Agrandir le jeu de test : protocole pas à pas

Le jeu de test actuel compte **2 vidéos annotées** (`demo_parking`, `demo_carrefour_feu`), filmées de
jour, hors Maroc. C'est trop peu pour conclure : un WAPE de 0 % sur 11 véhicules ne prouve presque rien.
L'objectif est d'ajouter **au moins 4 vidéos réelles annotées**, dont **une de nuit** (le critère
d'acceptation a un seuil spécifique pour la nuit) et **une avec une vraie infraction au feu rouge**.

## 1. Quelles vidéos

| Vidéo | Pourquoi | Durée conseillée |
|---|---|---|
| Carrefour à feux de Casablanca, de jour | cas d'usage principal, motos et triporteurs | 2–3 min |
| Même carrefour (ou un autre), de nuit | condition « nuit » du critère | 2–3 min |
| Carrefour avec au moins un passage au rouge | valider l'alerte feu rouge sur un cas réel | 1–2 min |
| Trafic dense (file d'attente au feu, bouchon) | occultations, doubles comptages | 2 min |

Règles de tournage (téléphone suffisant) :

- caméra **fixe** (posée ou sur trépied), en hauteur : pont, passerelle, balcon, étage ;
- vue en perspective qui montre les voies **et** le feu, si possible ;
- 1080p, 30 img/s, sans zoom pendant l'enregistrement, sans timelapse ;
- ne filmer ni de près ni de face des personnes ou des plaques (loi 09-08) ;
- noter l'heure de début (elle sert pour `--start-time` et les tranches de 15 min).

À défaut, des vidéos libres de droits (Pexels : « traffic intersection », « traffic light ») ou
publiques (YouTube : « red light runner intersection camera », « Casablanca traffic »), en vérifiant
la licence, et en citant la source dans `data/videos/ATTRIBUTION.md`.

**Important — séparer réglage et test.** Une vidéo qui a servi à régler les lignes, les seuils ou le
modèle ne peut pas servir de test (biais d'optimisme). Décidez le rôle de chaque vidéo **avant** de la
regarder en détail.

## 2. Étapes pour chaque nouvelle vidéo

1. **Copier** la vidéo dans `data/videos/` avec un nom simple, sans espace :
   `casa_carrefour_jour_01.mp4`.

2. **Décrire la scène** (une fois par caméra) :

   ```bash
   python scripts/calibrate_scene.py --video data/videos/casa_carrefour_jour_01.mp4 --out config/scenes/casa_carrefour.json
   ```

   Puis, dans le JSON, déclarez les vidéos filmées par cette caméra : elles seront associées
   automatiquement à la scène (tableau de bord et `run.py`), ce qui évite d'analyser une vidéo avec
   les lignes et la calibration d'une autre caméra :

   ```json
   "videos": ["casa_carrefour_jour_01", "casa_carrefour_nuit_01"],
   ```

   Pour les vitesses : mesurez un rectangle au sol (largeur de voie ≈ 3,5 m, longueur entre deux
   marquages) et vérifiez avec un véhicule de référence roulant à vitesse connue.

3. **Annoter la vérité terrain**, idéalement par **deux personnes indépendantes** :

   ```bash
   python scripts/annotate_counts.py --video data/videos/casa_carrefour_jour_01.mp4 \
       --scene config/scenes/casa_carrefour.json \
       --out annotations/casa_carrefour_jour_01_gt_counts.csv \
       --violations-out annotations/casa_carrefour_jour_01_gt_violations.csv
   ```

   Contrôle rapide avec l'image de balayage de ligne (une trace par véhicule, le temps de gauche à
   droite) :

   ```bash
   python scripts/line_scan.py --video data/videos/casa_carrefour_jour_01.mp4
   ```

   Comparez les deux annotations, résolvez les désaccords en revoyant la vidéo, gardez la version finale.

4. **Déclarer la vidéo** dans `annotations/manifest.csv` :

   ```csv
   video,condition,split
   casa_carrefour_jour_01,jour,test
   casa_carrefour_nuit_01,nuit,test
   ```

5. **Analyser et évaluer** (la scène est retrouvée automatiquement) :

   ```bash
   python scripts/run.py --video data/videos/ --weights yolo26n.pt
   python scripts/run.py --video data/videos/ --method baseline
   python scripts/evaluate.py --gt annotations/*_gt_counts.csv ... --manifest annotations/manifest.csv --out reports/test
   ```

   Pour fusionner plusieurs fichiers de vérité terrain en un seul :
   `python -c "import pandas as pd, glob; pd.concat(map(pd.read_csv, glob.glob('annotations/*_gt_counts.csv'))).to_csv('annotations/gt_counts_all.csv', index=False)"`

## 3. La vidéo de nuit déjà disponible

`data/videos/uploads/Enregistrement 2026-12-10 113722.mp4` (autoroute de nuit) a maintenant sa scène
(`config/scenes/autoroute_nuit.json`, deux lignes : une par chaussée). Il reste à l'**annoter** (étape 3)
puis à l'ajouter au manifeste avec `condition = nuit`, `split = test`. Ce sera la première mesure de
la condition « nuit » du critère d'acceptation.

## 4. Ce qu'il faut écrire dans le rapport

- le nombre de vidéos, leur durée totale, le nombre de véhicules annotés, jour / nuit ;
- l'accord entre les deux annotateurs (écart de comptage) ;
- les résultats **par condition** (le rapport d'évaluation les sépare automatiquement) ;
- les limites : lieux filmés, météo, heures.

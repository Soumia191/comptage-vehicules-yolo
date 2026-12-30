# Fine-tuning de YOLO pour le trafic marocain

Ce document décrit comment adapter le détecteur YOLO pré-entraîné (COCO) à vos caméras, et surtout
comment **prouver** que l'adaptation améliore le comptage. Le fine-tuning n'est pas une fin en soi :
il est conservé seulement s'il bat le modèle pré-entraîné sur des vidéos de test jamais vues.

## 1. Pourquoi fine-tuner (et quand ne pas le faire)

Le modèle COCO détecte bien les voitures, bus et camions « standards ». Il est faible sur :

| Problème observé | Cause | Ce que le fine-tuning apporte |
|---|---|---|
| Triporteurs, charrettes non détectés ou classés « moto »/« camion » | Classes absentes de COCO | Nouvelle classe `triporteur` |
| Petits taxis / grands taxis confondus avec camion | Silhouettes locales | Exemples locaux |
| Vue plongeante (caméra haute) : peu de détections | COCO = photos prises à hauteur d'homme | Angle de vue de vos caméras |
| Nuit, contre-jour, pluie | Peu présents dans COCO | Images dans ces conditions |

Si le modèle pré-entraîné atteint déjà le critère d'acceptation sur vos vidéos de test, **ne fine-tunez
pas** : vous ajoutez du travail (annotation, maintenance des poids) sans gain mesurable.

## 2. Le protocole (à présenter tel quel dans le rapport)

```
 vos vidéos ──► manifeste : reglage | test
                   │              │
                   ▼              └──────────────► jamais vues pendant l'entraînement
       extraction 1 img/s                                   │
                   │                                         │
       pré-annotation (grand YOLO)                           │
                   │                                         │
       correction humaine (CVAT)                             │
                   │                                         │
       + jeux publics (UA-DETRAC, Dhaka-AI…)                 │
                   │                                         │
       découpage train/val PAR VIDÉO                         │
                   │                                         │
       entraînement (GPU) ──► models/ft_*.pt                 │
                                   │                         ▼
                                   └──► comptage + évaluation sur les vidéos de TEST
                                          baseline MOG2 | YOLO pré-entraîné | YOLO fine-tuné
```

Trois règles évitent des résultats faussement bons :

1. **Découpage par vidéo.** Deux images d'une même vidéo à une seconde d'écart sont presque identiques :
   si l'une est en entraînement et l'autre en validation, le mAP de validation mesure de la mémoire,
   pas de la généralisation. `build_dataset.py` découpe donc par vidéo / séquence.
2. **Vidéos de test exclues.** Toute vidéo marquée `test` dans `annotations/manifest.csv` est ignorée
   par `extract_frames.py` et par `build_dataset.py`.
3. **Le juge final est le comptage, pas le mAP.** Un meilleur mAP ne garantit pas un meilleur WAPE :
   on compare avec `scripts/compare.py` sur les vidéos de test, avec la même vérité terrain.

## 3. Vérifier le GPU

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`False` avec une carte NVIDIA = PyTorch « CPU » installé. Le remplacer par la version CUDA :

```powershell
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Repères (YOLO26n, 640 px, ~3 000 images, 50 époques) : quelques heures sur CPU, 20 à 40 min sur une
carte de type RTX 3060/4060. Si la mémoire GPU déborde : `--batch 8` ou `--batch -1` (auto).

## 4. Étape par étape

### 4.1 Extraire des images de vos vidéos

```powershell
python scripts/extract_frames.py --videos data/videos --out data/finetune/frames
```

1 image par seconde (`--every-s`), noms `<vidéo>__f000123.jpg` (le préfixe sert au découpage par vidéo).
Visez **300 à 500 images** de vos propres caméras, réparties jour / nuit / heures de pointe.

### 4.2 Pré-annoter puis corriger

```powershell
python scripts/autolabel.py --images data/finetune/frames --weights yolo26x.pt --device 0
```

Un grand modèle (« professeur ») propose les boîtes ; une archive `cvat_preannotations.zip` est créée.
Correction dans [CVAT](https://app.cvat.ai) (gratuit) :

1. Créer un projet avec les étiquettes **dans cet ordre** : `voiture, moto, bus, camion, triporteur`.
2. Créer une tâche avec les images de `data/finetune/frames`.
3. *Actions → Upload annotations → YOLO 1.1* → `cvat_preannotations.zip`.
4. Corriger : ajouter les véhicules oubliés (petits, lointains, de nuit), supprimer les fausses boîtes,
   corriger les classes, **dessiner tous les triporteurs** (le professeur ne les connaît pas).
5. *Actions → Export task dataset → YOLO 1.1*, décompresser dans `data/finetune/cvat_export/`.

Comptez 1 à 2 minutes par image avec la pré-annotation (contre 3 à 5 sans).
Sans correction humaine, le modèle apprend les erreurs du professeur : gain faible, voire perte.

### 4.3 Ajouter des jeux publics (optionnel mais conseillé)

| Jeu | Contenu | Intérêt | Licence |
|---|---|---|---|
| **VisDrone2019-DET** ✅ *(fourni, voir 4.3 bis)* | 7 019 images de drone (14 villes de Chine), 10 classes dont **tricycle** et **awning-tricycle** | Seul grand jeu public avec des tricycles motorisés (≈ triporteurs) ; vues plongeantes, jour/nuit | Académique ; citer Zhu et al. (TPAMI 2021). Fiche Hugging Face (Voxel51) : CC BY-SA 3.0 |
| **UA-DETRAC** | 100 vidéos de caméras de trafic (Chine), ~140 000 images, 1,21 M boîtes | Vue de caméra fixe, jour/nuit/pluie | Recherche, non commercial (vérifier sur le site officiel) |
| **MIO-TCD** (localisation) | ~138 000 images de caméras de trafic (Canada, États-Unis), 11 classes | Grande variété de caméras | Citer l'article (Luo et al., IEEE TIP 2018) |
| **Dhaka-AI** (Roboflow) | Trafic de Dhaka : rickshaws, CNG, motos | Le plus proche du trafic local (triporteurs) | CC BY 4.0 |
| **AAU RainSnow** | 22 vidéos sous pluie et neige, 7 carrefours (Danemark) | Mauvais temps | Voir la page Kaggle |
| **Roboflow Universe** | Milliers de petits jeux « vehicle detection » | Cas particuliers | Licence propre à chaque jeu |

Les noms de classes de ces jeux sont convertis via la section `mapping` de `config/finetune.yaml`
(ex. `three_wheelers_(cng)` → `triporteur`, `articulated_truck` → `camion`, `van` → `voiture`).
`build_dataset.py` affiche les classes inconnues : ajoutez-les au `mapping` (ou `null` pour les ignorer).

Équilibre : les images publiques ne doivent pas écraser les vôtres. `--max-per-source 1500` est un bon
point de départ (≈ 3 à 5 images publiques pour 1 image locale).

### 4.3 bis Le jeu fourni : VisDrone + vos images

`data/finetune/dataset_visdrone/` est déjà construit et prêt pour `train_finetune.py` :

| | Images | Contenu |
|---|---|---|
| Entraînement | 6 559 : VisDrone train (6 471) + 28 images de la validation officielle* + `demo_autoroute` (60, pré-annotées) | 171 566 voitures, 29 769 motos, 5 947 bus, 13 140 camions, 8 113 triporteurs |
| Validation | 652 : VisDrone val (520) + `road_traffic` (132, pré-annotées) | 17 305 voitures, 4 726 motos, 267 bus, 1 002 camions, 1 521 triporteurs |
| Test | `demo_carrefour_feu`, `demo_parking` | **exclus** (manifeste) |

\* le découpage officiel de VisDrone partage 24 séquences entre train et val ; leurs 28 images de
validation sont remises en entraînement pour qu'aucune séquence ne soit des deux côtés.

- Piétons, « people » et vélos supprimés ; « ignored regions » et « others » masqués en gris.
- Images réduites à 1 280 px de grand côté (les étiquettes YOLO sont normalisées, donc inchangées).
- Les 192 images de vos vidéos sont des **pré-annotations non corrigées** : remplacez-les par votre
  export CVAT dès qu'il existe.
- Détail par classe : `stats.json`. Reconstruire après correction :

```powershell
python scripts/build_dataset.py --visdrone data/public/VisDrone2019-DET-train --visdrone data/public/VisDrone2019-DET-val `
    --yolo data/finetune/cvat_export --max-side 1280 --out data/finetune/dataset_visdrone
```

Limite à garder en tête : VisDrone est filmé **par drone**. Il apporte les tricycles et les vues
plongeantes, mais pas l'angle exact de vos caméras fixes : vos images locales corrigées restent
indispensables, et seul le test sur vos vidéos dira si le modèle est meilleur.

Entraînement conseillé (objets petits : entrée 960 px) :

```powershell
python scripts/train_finetune.py --data data/finetune/dataset_visdrone/data.yaml --model yolo26s.pt --name ft_visdrone_yolo26s --imgsz 960 --epochs 60 --batch -1 --device 0 --workers 2
```

### 4.4 Construire le jeu de données

```powershell
python scripts/build_dataset.py --yolo data/finetune/cvat_export `
    --yolo data/public/dhaka_ai `
    --ua-detrac data/public/DETRAC-Train-Annotations-XML data/public/Insight-MVI_Data `
    --max-per-source 1500
```

Sortie : `data/finetune/dataset/` avec `images/{train,val}`, `labels/{train,val}`, `data.yaml` et
`stats.json` (nombre d'images et de boîtes par classe, vidéos de validation). UA-DETRAC : 1 image sur 10
(`--ua-detrac-stride`), les zones non annotées (« ignored regions ») sont masquées en gris pour que le
modèle n'apprenne pas que des véhicules non annotés sont du fond.

### 4.5 Entraîner

```powershell
python scripts/train_finetune.py --data data/finetune/dataset/data.yaml --model yolo26n.pt --name ft_yolo26n --device 0
```

Produit `models/ft_yolo26n.pt`, `models/ft_yolo26n_metrics.json` (mAP50, mAP50-95, précision, rappel,
mAP par classe), `config/finetuned_ft_yolo26n.yaml` et les courbes dans `runs/finetune/ft_yolo26n/`
(`results.png`, `confusion_matrix.png`). Paramètres par défaut dans `config/finetune.yaml`.

Sous Windows, si l'entraînement plante au démarrage (« DataLoader worker exited »), relancez avec `--workers 0`.

### 4.6 Comparer sur les vidéos de test

```powershell
# même vidéo de test, trois systèmes
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json --method baseline
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json --weights yolo26n.pt --name yolo26n_pretrained
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --scene config/scenes/demo_carrefour_feu.json --config config/finetuned_ft_yolo26n.yaml --name yolo26n_finetune

python scripts/compare.py --gt annotations/demo_carrefour_feu_gt_counts.csv `
    --gt-violations annotations/demo_carrefour_feu_gt_violations.csv --manifest annotations/manifest.csv `
    --baseline outputs/baseline `
    --run "YOLO26n pré-entraîné=outputs/yolo26n_pretrained" `
    --run "YOLO26n fine-tuné=outputs/yolo26n_finetune" --out reports/comparaison
```

`reports/comparaison/comparaison.md` contient le tableau à mettre dans le rapport (WAPE, F1 des
franchissements, faux positifs, oublis, alertes, images/s, critères d'acceptation atteints).

Comparez **à architecture égale** (YOLO26n pré-entraîné contre YOLO26n fine-tuné) : comparer un
YOLO26s pré-entraîné à un YOLO26n fine-tuné mélange deux effets.

## 5. Utiliser le modèle fine-tuné

La config générée contient les poids et les classes du modèle :

```yaml
model:
  weights: models/ft_yolo26n.pt
classes: {0: voiture, 1: moto, 2: bus, 3: camion, 4: triporteur}
```

On peut aussi écrire `classes: auto` (toutes les classes du modèle). Garde-fou : si un modèle fine-tuné
est lancé avec les identifiants COCO de `default.yaml` (2, 3, 5, 7), le programme prend les classes du
modèle et affiche un avertissement, au lieu de compter des « bus » qui sont en réalité des voitures.

Un modèle fine-tuné sans classe « personne » ne floute plus les piétons : si le floutage est exigé,
gardez le modèle COCO pour la diffusion des vidéos annotées ou ajoutez une classe `personne`.

## 6. Ce qu'il faut écrire dans le rapport

- Nombre d'images locales annotées, temps d'annotation, jeux publics utilisés (avec licences et citations).
- Liste des vidéos d'entraînement, de validation et de test (preuve qu'il n'y a pas de recouvrement).
- `stats.json` : boîtes par classe ; signaler les classes rares (triporteur).
- Courbes d'entraînement et matrice de confusion (`runs/finetune/<nom>/`).
- Le tableau de `compare.py` sur les vidéos de test, jour et nuit séparément si possible.
- Conclusion honnête : gain ou absence de gain, et pour quelles classes / conditions.

## 7. Références

- Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, CVIU 2020 (arXiv:1511.04136).
- Luo et al., *MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization*, IEEE TIP 27(10), 2018.
- Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 2021 (VisDrone) — https://github.com/VisDrone/VisDrone-Dataset
- Bahnsen & Moeslund, *Rain Removal in Traffic Surveillance: Does it Matter?*, IEEE T-ITS 2019 (AAU RainSnow).
- Documentation Ultralytics : entraînement (`model.train`), format YOLO des étiquettes.

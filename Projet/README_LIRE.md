# 🚦 TrafficVision AI — LISEZ-MOI : installer et lancer le projet de zéro

Comptage de véhicules par vidéo (YOLO + ByteTrack), vitesses, alertes de franchissement au feu
rouge, tableau de bord Streamlit et assistant IA (RAG). Projet EMSI — 5e année IA & Data Science.

Ce guide suffit pour tout installer et tester **en 15 minutes environ**, sans GPU.
La documentation complète est dans `README.md`.

---

## 0. Ce qu'il faut avant de commencer

| Besoin | Détail |
|---|---|
| **Python 3.10 à 3.13** | testé avec 3.13. Éviter 3.14 (certaines bibliothèques ne sont pas encore prêtes). Téléchargement : https://www.python.org/downloads/ — sous Windows, **cocher « Add python.exe to PATH »** à l'installation. |
| Espace disque | environ 3 Go (PyTorch et les dépendances) |
| Internet | uniquement pour l'installation des bibliothèques |
| GPU | **pas nécessaire** (tout fonctionne sur CPU) |
| Optionnel | une clé API OpenAI (ChatGPT) **ou** Ollama, pour l'assistant IA (étape 6) |

Vérifier Python dans un terminal :

```bash
python --version
```

(Sous Windows, si `python` n'est pas reconnu, essayez `py --version` et remplacez `python` par `py`
dans toutes les commandes.)

---

## 1. Dézipper et ouvrir un terminal dans le dossier

1. Dézipper l'archive, de préférence dans un chemin **sans accents** (ex. `C:\projets\`).
2. Ouvrir un terminal **dans le dossier du projet** (celui qui contient `requirements.txt`) :
   - Windows : ouvrir le dossier dans l'Explorateur, clic droit dans le vide → « Ouvrir dans le Terminal »,
     ou taper `cmd` dans la barre d'adresse ;
   - ou avec VS Code : `Fichier → Ouvrir le dossier`, puis `Terminal → Nouveau terminal`.

```bash
cd chemin/vers/comptage-vehicules-yolo
```

---

## 2. Créer l'environnement Python (une seule fois)

**Windows (PowerShell ou cmd)**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Le terminal affiche alors `(.venv)` au début de la ligne. **Il faudra réactiver l'environnement
(deuxième commande) à chaque nouveau terminal.**

> PowerShell refuse l'activation (« l'exécution de scripts est désactivée ») ?
> Lancez une fois `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (répondre `O`), ou utilisez
> `cmd` au lieu de PowerShell.

---

## 3. Installer les bibliothèques (une seule fois, 5 à 10 minutes)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Linux sans carte NVIDIA** : installez d'abord PyTorch en version CPU, sinon pip télécharge
> plusieurs Go inutiles :
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
> puis `pip install -r requirements.txt`. (Sous Windows et macOS, rien à faire.)

---

## 4. Vérifier que tout fonctionne

```bash
python -m pytest -q
```

Résultat attendu : `54 passed` (environ 30 secondes, sans GPU ni téléchargement).

---

## 5. Lancer le tableau de bord ⭐

```bash
streamlit run app/dashboard.py
```

Le navigateur s'ouvre sur http://localhost:8501 (sinon, ouvrez cette adresse à la main).
Pour arrêter : `Ctrl + C` dans le terminal.

| Page | À tester |
|---|---|
| **Vue d'ensemble** | indicateurs de toutes les analyses déjà faites |
| **Analyser une vidéo** | choisir `data/videos/demo_carrefour_feu.mp4` → la scène et le modèle sont sélectionnés **automatiquement** → « Lancer l'analyse » (1 à 3 min sur CPU) |
| **Résultats** | comptages par classe et par sens, tranches de 15 min, vitesses, **alerte feu rouge avec son clip vidéo**, vidéo annotée |
| **Évaluation** | vérité terrain `annotations/gt_counts_test.csv` + `gt_violations_test.csv`, systèmes `yolo/…` vs `baseline/…` → « Évaluer » |
| **Assistant IA (RAG)** | poser une question : « Combien de véhicules ont été comptés ? », « Comment la vitesse est-elle calculée ? » |

> Astuce vitesse : dans « Analyser une vidéo », mettre « Analyser 1 image sur N » à **2** divise le
> temps de calcul par deux sans perte de précision sur les vidéos de démo.

---

## 6. Assistant IA : trois modes au choix

L'assistant fonctionne dans tous les cas ; seule la qualité des réponses change.

**a) Sans rien configurer** : mode « extractif » (il affiche les phrases les plus pertinentes de la
documentation et des résultats). Rien à faire.

**b) Avec ChatGPT (recommandé pour la démo)** — il faut **votre propre** clé API OpenAI
(https://platform.openai.com/api-keys, facturation à l'usage, quelques centimes suffisent) :

1. Dans le dossier `.streamlit`, copier `secrets.toml.example` et renommer la copie en `secrets.toml` ;
2. Remplacer `sk-...votre-cle...` par votre clé, enregistrer ;
3. Relancer `streamlit run app/dashboard.py` → la barre latérale indique « LLM : ChatGPT ».

⚠️ Ne partagez jamais ce fichier ni votre clé (ni par message, ni sur GitHub).

**c) Avec Ollama (100 % local, gratuit, aucune donnée envoyée)** : installer https://ollama.com puis

```bash
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

Le modèle apparaît dans la liste « Modèle de langage » de la page Assistant IA (lent sans GPU).

---

## 7. Les mêmes traitements en ligne de commande (optionnel)

```bash
# Analyser une vidéo (la scène et le modèle conseillé sont retrouvés automatiquement)
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4

# Réglage « temps réel » : 1 image sur 2, sans écrire la vidéo annotée
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --stride 2 --no-video

# La baseline de comparaison (soustraction de fond MOG2)
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --method baseline

# Évaluer selon le critère d'acceptation
python scripts/evaluate.py --gt annotations/gt_counts_test.csv --gt-violations annotations/gt_violations_test.csv --pred outputs/yolo/demo_parking outputs/yolo/demo_carrefour_feu --baseline outputs/baseline/demo_parking outputs/baseline/demo_carrefour_feu --manifest annotations/manifest.csv --out reports/test

# Mesurer la vitesse de traitement sur VOTRE machine (ajouter --device 0 si GPU NVIDIA)
python scripts/benchmark.py --video data/videos/demo_carrefour_feu.mp4
```

Les résultats sont écrits dans `outputs/<méthode>/<vidéo>/` (CSV, vidéo annotée, clips des alertes)
et les rapports dans `reports/`.

**Tester avec votre propre vidéo** : une vidéo de caméra **fixe** a besoin de sa « scène » (lignes de
comptage, ligne d'arrêt, calibration) : `python scripts/calibrate_scene.py --video ma_video.mp4 --out config/scenes/ma_scene.json`,
puis ajouter `"videos": ["ma_video"]` dans le JSON. Détails : `README.md`, section 3.

---

## 8. Entraîner (fine-tuner) le modèle YOLO

Le modèle de base (COCO) ne connaît pas les **triporteurs** et voit mal certaines vues plongeantes.
Le fine-tuning l'adapte à 5 classes : `voiture, moto, bus, camion, triporteur`.
Un modèle déjà entraîné est fourni (`models/ft_vehicules.pt`) : pour simplement l'utiliser, passez
directement à l'étape 8.5. Détails et protocole complet : `docs/fine_tuning.md`.

### 8.1 Vérifier le GPU (fortement conseillé)

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- `True` → le GPU NVIDIA est utilisé, passez à 8.2.
- `False` alors que la machine a une carte NVIDIA → PyTorch « CPU » est installé ; le remplacer :

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

- Pas de carte NVIDIA → l'entraînement complet sur CPU prend des heures, voire des jours : faites
  seulement le test rapide de 8.2 (option A), ou entraînez sur Google Colab (GPU gratuit).

Ordres de grandeur : YOLO26n, ≈ 3 000 images, 50 époques → 20 à 40 min sur une RTX 3060/4060.

### 8.2 Les données d'entraînement

Les images d'entraînement sont volumineuses (≈ 2 Go) : elles ne sont dans l'archive que si
l'expéditeur l'a créée avec `--avec-dataset`. Vérifiez la présence de
`data/finetune/dataset_visdrone/data.yaml`.

**Option A — test rapide de la chaîne (quelques minutes, même sur CPU)** : 3 époques, petites images.
Sert à vérifier que tout fonctionne, pas à obtenir un bon modèle.

```bash
python scripts/train_finetune.py --data data/finetune/dataset_visdrone/data.yaml --model yolo26n.pt --name ft_test --epochs 3 --imgsz 416 --batch 8 --device cpu --workers 0
```

**Option B — entraînement complet sur le jeu fourni (GPU)** : VisDrone + images des vidéos du projet,
6 559 images d'entraînement, 652 de validation.

```bash
python scripts/train_finetune.py --data data/finetune/dataset_visdrone/data.yaml --model yolo26s.pt --name ft_visdrone_yolo26s --imgsz 960 --epochs 60 --batch -1 --device 0 --workers 2
```

**Option C — le jeu n'est pas dans l'archive : le reconstruire.** Télécharger
`VisDrone2019-DET-train` et `VisDrone2019-DET-val` (liens sur https://github.com/VisDrone/VisDrone-Dataset),
les décompresser dans `data/public/`, puis :

```bash
python scripts/build_dataset.py --visdrone data/public/VisDrone2019-DET-train --visdrone data/public/VisDrone2019-DET-val --max-side 1280 --out data/finetune/dataset_visdrone
```

et lancer l'option B.

**Option D — entraîner sur vos propres vidéos** (le plus pertinent pour un carrefour marocain) :

```bash
# 1. extraire des images des vidéos « reglage » (les vidéos « test » du manifeste sont ignorées)
python scripts/extract_frames.py --videos data/videos --out data/finetune/frames
# 2. pré-annoter avec un grand modèle → archive à corriger dans CVAT (https://app.cvat.ai)
python scripts/autolabel.py --images data/finetune/frames --weights yolo26x.pt --device 0
# 3. après correction dans CVAT, exporter au format YOLO dans data/finetune/cvat_export, puis :
python scripts/build_dataset.py --yolo data/finetune/cvat_export
# 4. entraîner
python scripts/train_finetune.py --data data/finetune/dataset/data.yaml --model yolo26n.pt --name ft_yolo26n --device 0
```

> Sous Windows, en cas d'erreur liée aux processus (« DataLoader worker », « BrokenPipe ») :
> ajouter `--workers 0`. Si la mémoire GPU déborde : `--batch 8` ou `--batch -1` (automatique).

### 8.3 Ce que l'entraînement produit

| Fichier | Contenu |
|---|---|
| `models/<nom>.pt` | le modèle entraîné (meilleures époques) |
| `models/<nom>_metrics.json` | mAP50, mAP50-95, précision, rappel sur la validation |
| `config/finetuned_<nom>.yaml` | configuration prête pour `run.py` (poids + classes) |
| `runs/finetune/<nom>/` | courbes d'apprentissage, matrice de confusion, exemples de prédictions |

### 8.4 Suivre l'entraînement

Le terminal affiche les pertes et le mAP à chaque époque. L'entraînement s'arrête seul si le modèle
ne progresse plus (`--patience`). Les courbes sont dans `runs/finetune/<nom>/results.png`.

### 8.5 Utiliser et comparer le modèle fine-tuné

- **Tableau de bord** : page « Analyser une vidéo » → « Poids YOLO » → choisir `<nom>.pt (fine-tuné)`
  (par ex. `ft_vehicules.pt (fine-tuné)`). Les résultats vont dans `outputs/yolo_<nom>/`.
- **Ligne de commande** :

```bash
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --config config/finetuned_ft_vehicules.yaml --name yolo_finetune
```

- **Comparer** pré-entraîné / fine-tuné / baseline sur les mêmes vidéos de test, en un tableau :

```bash
python scripts/run.py --video data/videos/demo_carrefour_feu.mp4 --weights yolo26n.pt --name yolo26n_pretrained
python scripts/compare.py --gt annotations/demo_carrefour_feu_gt_counts.csv --gt-violations annotations/demo_carrefour_feu_gt_violations.csv --manifest annotations/manifest.csv --baseline outputs/baseline --run "YOLO26n pré-entraîné=outputs/yolo26n_pretrained" --run "YOLO fine-tuné=outputs/yolo_finetune"
```

Règle à respecter : **n'évaluez jamais sur des vidéos qui ont servi à l'entraînement** (le manifeste
`annotations/manifest.csv` sépare les vidéos `reglage` et `test`, et les scripts l'appliquent).

---

## 9. Problèmes fréquents

| Problème | Solution |
|---|---|
| `python` n'est pas reconnu | réinstaller Python en cochant « Add to PATH », ou utiliser `py` |
| `streamlit` / `pytest` n'est pas reconnu | l'environnement n'est pas activé : `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` |
| Erreur pendant `pip install` | vérifier la version de Python (3.10 à 3.13), puis `python -m pip install --upgrade pip` et recommencer |
| Port 8501 déjà utilisé | `streamlit run app/dashboard.py --server.port 8502` |
| La vidéo ne se lit pas dans le navigateur | `pip install imageio-ffmpeg` (déjà dans requirements.txt), recharger la page |
| Analyse très lente | « 1 image sur 2 » (ou `--stride 2`), modèle `yolo26n.pt` |
| Assistant : « API OpenAI : erreur 401 » | clé invalide ou révoquée dans `.streamlit/secrets.toml` |
| Assistant : « erreur 429 » | quota ou crédit OpenAI épuisé |
| Entraînement : `data.yaml` introuvable | le jeu n'est pas dans l'archive : options C ou D de la section 8.2 |
| Entraînement : « CUDA out of memory » | `--batch 8` ou `--batch -1`, ou `--imgsz 640` |
| Message rouge « scène d'une autre caméra » | normal : le système refuse d'analyser une vidéo avec les lignes d'une autre caméra ; choisir la scène marquée « ✓ » |

---

## 10. Contenu du projet

```
app/            tableau de bord Streamlit (dashboard.py) et charte graphique (ui.py)
src/            le code : détection, suivi, comptage, vitesse, feu rouge, évaluation, RAG
scripts/        run, evaluate, benchmark, calibrate_scene, annotate_counts, line_scan, preparer_zip…
config/         paramètres (default.yaml) et scènes des caméras (scenes/*.json)
data/videos/    vidéos de démonstration
annotations/    vérité terrain (comptages, infractions) pour l'évaluation
outputs/        résultats des analyses déjà faites
reports/        rapports d'évaluation et de performance
docs/           étude de conception, fine-tuning, protocole du jeu de test
tests/          54 tests automatiques
models/         modèle fine-tuné fourni (ft_vehicules.pt) et vos futurs modèles
data/finetune/  jeux d'entraînement (si l'archive a été créée avec --avec-dataset)
yolo26n.pt …    poids des modèles YOLO (pré-entraînés COCO)
```

---

## Pour l'expéditeur : créer l'archive à envoyer

```bash
python scripts/preparer_zip.py
```

Crée `comptage-vehicules-yolo.zip` à côté du dossier du projet, **sans** l'environnement `.venv`,
les caches, les données lourdes de fine-tuning, et surtout **sans votre clé API**
(`.streamlit/secrets.toml` et `.env` sont toujours exclus).

| Option | Effet |
|---|---|
| `--avec-dataset` | ajoute les jeux prêts pour l'entraînement (`data/finetune/dataset_visdrone/`, ≈ 2 Go) : nécessaire pour les options A et B de la section 8 |
| `--sans-resultats` | archive plus légère, sans le dossier `outputs/` |

Exemple pour quelqu'un qui doit tout tester, entraînement compris :
`python scripts/preparer_zip.py --avec-dataset`. Au-delà de quelques centaines de Mo, envoyez
l'archive par Google Drive / WeTransfer plutôt que par messagerie.

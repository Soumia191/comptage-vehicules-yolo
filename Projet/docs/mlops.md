# Suivi des expériences (MLflow) et des données (DVC)

Ce que garde chaque outil : ADR 011. Les commandes se lancent dans le dossier du projet
(`Projet/` du dépôt du groupe), le `.venv` activé, après :

```cmd
pip install -r requirements-mlops.txt
```

## MLflow : un run par essai

Chaque évaluation ou entraînement peut écrire un run dans `mlflow.db` (fichier local, hors Git) :
paramètres, métriques, `data_md5` (empreinte des fichiers de données utilisés) et rapport.

| Commande | Ce qui est enregistré |
|---|---|
| `python scripts/seuils.py` | un run par seuil de confiance essayé, avec le coût (ADR 009) |
| `python scripts/evaluate.py ... --mlflow --run-name essai1` | les métriques du critère d'acceptation |
| `python scripts/train_finetune.py ...` | paramètres d'entraînement, mAP, chemin des poids |

Voir et comparer les runs :

```cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Puis ouvrir http://127.0.0.1:5000 (arrêter l'application web avant, elle utilise le même port, ou
ajouter `--port 5001`). Dans l'interface : expérience `trafficvision`, cocher deux runs, Compare.

**Retrouver le run d'une décision** : l'ADR 009 cite l'identifiant court de chaque run (par exemple
`b45e87c3` pour le seuil 0,10). Le `data_md5` d'un run dit sur quelles données il a été mesuré : si les
annotations changent, l'empreinte change, et les anciens runs ne sont plus comparables.

Sans MLflow installé, les scripts marchent quand même : `log_run` ne fait rien.

## DVC : les gros fichiers hors de Git

Git garde un petit reçu (`.dvc`) ; le fichier lui-même va dans un stockage partagé du groupe.

### Une seule fois, par la personne qui met en place DVC

```cmd
dvc init --subdir
dvc remote add -d stockage stockage-groupe
dvc remote add --local stockage "C:\Users\<vous>\OneDrive\trafficvision-dvc"
git add .dvc/config .dvc/.gitignore .dvcignore
git commit -m "DVC : stockage partagé du groupe"
```

La deuxième ligne déclare le nom du stockage dans `.dvc/config` (commité) ; la troisième met le chemin,
propre à chaque PC, dans `.dvc/config.local` (ignoré par Git). Le dossier `trafficvision-dvc` doit
exister et être partagé avec le groupe.

### Mettre un fichier sous DVC

Si le fichier était déjà suivi par Git (c'est le cas de `models/ft_vehicules.pt` sur `main`), le
retirer d'abord de Git sans le supprimer du disque :

```cmd
git rm --cached models/ft_vehicules.pt
dvc add models/ft_vehicules.pt
dvc add data/finetune
git add models/ft_vehicules.pt.dvc models/.gitignore data/finetune.dvc data/.gitignore
git commit -m "Poids fine-tunés et jeu de fine-tuning sous DVC"
dvc push
```

### Récupérer les fichiers sur un autre PC

```cmd
git pull
dvc remote add --local stockage "C:\Users\<vous>\OneDrive\trafficvision-dvc"
dvc pull
```

### Après un nouvel entraînement

```cmd
dvc add models/ft_vehicules.pt
git add models/ft_vehicules.pt.dvc
git commit -m "Nouveaux poids fine-tunés"
dvc push
```

Le reçu `.dvc` contient l'empreinte md5 du fichier : un `git checkout` d'un ancien commit suivi de
`dvc checkout` remet les poids de cette époque.

**Ne jamais mettre dans DVC** une vidéo dont les droits ne sont pas vérifiés si le stockage est public.
`data/videos/road_traffic.mp4` ne va que dans le stockage privé du groupe, ou reste sur le PC.

## Surveillance de la dérive

```cmd
trafficvision-drift --log logs/predictions.jsonl
```

Compare les images reçues par l'API (`POST /v1/detect`) à la référence `config/drift_reference.json`.
Pour comparer une vidéo plutôt que le journal : `trafficvision-drift --videos data/videos/demo_autoroute.mp4`.
Code de sortie 1 en cas de dérive, 2 s'il y a moins de 30 relevés. Mesures et limites : ADR 006.

Refaire la référence après un changement de caméra validé :

```cmd
trafficvision-drift --reference data/videos/demo_parking.mp4 data/videos/demo_carrefour_feu.mp4 --detect
```

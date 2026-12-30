# ADR 011 : ce que gardent Git, DVC et MLflow

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
Un modèle peut se dégrader sans qu'on touche au code, parce que les données changent. Il faut pouvoir
retrouver, pour chaque résultat, le code, les données et le réglage qui l'ont produit, sans mettre des
centaines de mégaoctets dans Git.

## Décision
| Quoi | Où | Pourquoi |
|---|---|---|
| code, configuration, scènes, annotations du jeu de test (CSV, quelques Ko) | Git | petits, relus en revue de code |
| 3 vidéos de démonstration (23 Mo ; sources et licences : `data/videos/ATTRIBUTION.md`) | Git | indispensables aux tests de l'interface (CI) et à la démonstration sur une machine propre |
| jeu de fine-tuning (`data/finetune/`, 4,2 Go), poids fine-tunés (`models/ft_*.pt`), vidéo non publiable (`road_traffic.mp4`) | DVC : un reçu `.dvc` dans Git, le fichier dans un stockage | volumineux, évoluent, ou ne doivent pas être publiés |
| chaque évaluation ou entraînement : paramètres, `data_md5`, métriques, rapport | MLflow (`mlflow.db`, hors Git) | comparer les runs et retrouver celui d'une décision (ADR 004, 009) |
| poids officiels YOLO26 | ni l'un ni l'autre | Ultralytics les télécharge ; version fixée par `requirements.txt` |

Le stockage DVC est un dossier partagé (par exemple un dossier OneDrive ou Google Drive synchronisé),
déclaré avec `dvc remote add --local` : son chemin, propre à chaque PC, reste dans `.dvc/config.local`,
hors de Git. Procédure : `docs/mlops.md`.

## Conséquences
Les 3 vidéos de démonstration grossissent un peu le dépôt ; si d'autres vidéos sont ajoutées, elles vont
dans DVC. La vidéo `road_traffic.mp4` (droits non vérifiés) n'est jamais poussée dans un stockage public.

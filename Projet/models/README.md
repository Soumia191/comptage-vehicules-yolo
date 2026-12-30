# Poids des modèles

Les poids YOLO pré-entraînés sur COCO sont téléchargés automatiquement par Ultralytics
au premier lancement (ex. `yolo26n.pt`, `yolo26s.pt`, `yolo11n.pt`). Si un fichier du même
nom est présent dans ce dossier, il est utilisé en priorité (utile hors connexion).

Licence : AGPL-3.0 (Ultralytics). Un projet académique publié en open source est conforme ;
un déploiement fermé ou commercial demande une licence Enterprise.

Accélération CPU (Intel) — export OpenVINO (crée le dossier `yolo26n_openvino_model/` à côté
du fichier .pt), puis passer ce dossier en `--weights` :

    cd models
    yolo export model=yolo26n.pt format=openvino
    cd ..
    python scripts/run.py --video ... --scene ... --weights models/yolo26n_openvino_model

"""Comptage de véhicules par vidéo avec YOLO pré-entraîné (EMSI — 5e année IA & Data Science).

Modules :
    config         configuration globale (YAML) et scène (JSON)
    detector       YOLO pré-entraîné COCO + ByteTrack
    baseline       soustraction de fond MOG2 + suivi par centroïdes
    counter        comptage au franchissement de lignes
    speed          vitesse par homographie
    traffic_light  état du feu (HSV, cycle, intervalles)
    violations     alertes feu rouge / vitesse + clips
    pipeline       boucle vidéo complète et fichiers de sortie
    evaluation     WAPE, F1 des franchissements, critères d'acceptation
"""

__version__ = "1.0.0"

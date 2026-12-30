# Fiche du modèle : TrafficVision AI

**Version : 1.0.0** (la même que `vehicle_counter.__version__` et `pyproject.toml`)
**Date** : décembre 2026
**Équipe** : 4 étudiants, EMSI, 5e année IA & Data Science

## Ce que fait le système
À partir de la vidéo d'une caméra fixe, il détecte les véhicules, les suit d'une image à l'autre, compte
ceux qui franchissent une ligne virtuelle (par classe et par sens), estime leur vitesse et signale les
franchissements au feu rouge. Chaque alerte part avec un clip de quelques secondes et attend la
validation d'un agent : **le système ne sanctionne personne seul**.

## Modèle
| Élément | Valeur |
|---|---|
| Détecteur | YOLO26n pré-entraîné sur COCO (Ultralytics, licence AGPL-3.0), sans ré-entraînement |
| Variante | YOLO26s pour les scènes vues de haut (le parking), conseillée par la scène |
| Suivi | ByteTrack (Ultralytics), sans apprentissage |
| Classes | voiture, moto, bus, camion (classes COCO 2, 3, 5, 7) |
| Entrée | images 640 px, une image sur deux |
| Seuil utilisé : 0,10 | `model.conf` de `config/default.yaml`, choisi par le coût (ADR 009) |
| Délai toléré après le rouge | 0,5 s (`violations.red_light.grace_s`, ADR 009) |
| Comptage | piste vue au moins 3 fois avant d'être comptée |

Le modèle fine-tuné sur nos images n'est pas retenu (ADR 004) : il perd des classes et ses bons
chiffres de validation venaient d'une fuite entre images voisines.

## Utilisation prévue
- **Pour** : l'ingénieur trafic de la commune, qui règle un plan de feux à partir des comptages par
  tranche de 15 minutes, et l'agent qui valide ou rejette les alertes de feu rouge.
- **Pas pour** : lire des plaques, identifier une personne, verbaliser sans contrôle humain, filmer
  hors de la voie publique autorisée.

## Données d'évaluation
Jeu de test fixé avant les mesures (`annotations/manifest.csv`) : 2 vidéos (carrefour à feux,
51,4 s ; parking vu de haut, 30,2 s), 15 franchissements et 2 infractions annotés à la main. Les
vidéos de test ne servent pas au réglage. Empreinte des annotations : `data_md5` = `b6803d32`.

## Résultats (critère d'acceptation de l'étude de conception)
| Critère | Seuil | Système | Baseline MOG2 |
|---|---|---|---|
| WAPE de comptage (jour) | ≤ 10 % | **0 %** (15 / 15) | 33,3 % |
| F1 des franchissements | ≥ 0,90 | **1,00** | 0,80 |
| Précision des alertes feu rouge | ≥ 0,90 | **1,00** (2 / 2) | 0,67 |
| Rappel des alertes feu rouge | ≥ 0,70 | **1,00** (2 / 2) | 1,00 |
| Débit, toutes les images | ≥ 25 img/s | 10,5 img/s, non atteint | 59,1 img/s |
| Débit, une image sur deux | ≥ 25 img/s | 26,7 img/s | |

Débits mesurés sur le PC de l'équipe (processeur, sans carte graphique). Sur une autre machine, ils
changent : 15 img/s sur le serveur de test.

**Conditions difficiles simulées** (10 conditions, carrefour) : WAPE 17,3 % toutes conditions
(baseline 58,2 %). Points faibles : nuit profonde (81,8 %) et pluie (27,3 %).

**Vitesse** : erreur moyenne 0,43 km/h sur une vidéo synthétique ; **non validée sur une vraie
route**. Sans calibration, la vitesse est approximative (la longueur du véhicule sert de règle).

## Limites connues
- Le jeu de test est très petit (15 franchissements, 2 infractions) : un WAPE de 0 % ne prouve
  presque rien. Plusieurs règles ont été mises au point en regardant le carrefour, qui est aussi une
  vidéo de test : ses résultats sont optimistes.
- Aucune vidéo de test filmée au Maroc ni de nuit.
- Les triporteurs et les charrettes, absents de COCO, ne sont pas reconnus.
- L'état du feu est lu par la couleur dans une zone de l'image : un feu masqué ou ébloui trompe le
  module.
- Une dérive des images (nuit, brouillard, autre caméra) est détectée par `trafficvision-drift`, mais
  la pluie légère ne l'est pas (ADR 006).

## Données personnelles et éthique
Les vidéos montrent des plaques et des visages (loi 09-08, CNDP). Le système ne lit aucune plaque,
floute les personnes détectées dans les vidéos et les clips produits (`privacy.blur_persons`) et ne
garde que des comptages et des identifiants de suivi anonymes. Le journal de l'API ne contient que des
statistiques d'image, jamais les pixels. Audit complet : `docs/audit_securite.md`.

## Tests liés
`tests/test_comportement.py` (sens de passage, invariance à l'ordre, vitesse proportionnelle, délai
du feu rouge), `tests/test_evaluation.py`, et `tests/test_livraison.py`, qui vérifie que cette fiche
porte la version du paquet.

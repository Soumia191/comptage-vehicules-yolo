# ADR 002 : validation des entrées de l'API et modèle absent

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
L'API (`/v1/detect`, `/v1/count`, `/v1/question`) reçoit des fichiers et du texte de programmes que nous
ne contrôlons pas. Une entrée impossible ne doit jamais atteindre le modèle, et le message d'erreur doit
dire quoi corriger.

## Bornes retenues (schémas Pydantic et contrôles de `api/main.py`)
| Entrée | Borne | Raison | Code si refusée |
|---|---|---|---|
| image | JPEG, PNG, BMP ou WebP, 10 Mo au plus | une image de caméra 1080p fait moins de 1 Mo | 415, 413 |
| image illisible | décodée par OpenCV | un fichier renommé en .png n'est pas une image | 422 |
| vidéo | MP4, AVI, MOV, MKV, 200 Mo au plus | une vidéo de 10 min en 720p fait environ 150 Mo | 415, 413 |
| `stride` | entier de 1 à 5 | au-delà de 5, un véhicule à 50 km/h saute plus de 2 m entre deux images analysées | 422 |
| `scene` | clé existante dans `config/scenes/` ou `auto` | une scène d'une autre caméra donne des comptages faux | 404 |
| `question` | 3 à 1000 caractères | limite le texte envoyé au LLM (coût, injection) | 422 |
| `k` | 1 à 10 | au-delà, la consigne dépasse ce que lit un petit modèle | 422 |
| champ inconnu | refusé (`extra="forbid"`) | un client ne peut pas glisser `"role": "admin"` | 422 |

## Modèle absent : 503 ou refuser de démarrer ?
- **Refuser de démarrer** : l'erreur se voit tout de suite, mais `/health` et `/v1/question` deviennent
  injoignables, et un conteneur qui redémarre en boucle cache la cause.
- **Démarrer et répondre 503** (retenu) : `/health` dit `"model_loaded": false`, l'assistant et la
  liste des scènes restent disponibles, le message dit quoi faire (« vérifiez les poids YOLO »).

## Conséquences
Un client doit lire le code de retour. La surveillance (`/health`) doit vérifier `model_loaded`, pas
seulement le code 200. Tests : `tests/test_api.py` (10 requêtes refusées, 503 sans modèle).

# ADR 010 : Flask pour les personnes, FastAPI pour les programmes

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
Le cours construit l'interface d'un modèle avec FastAPI (API REST) et Streamlit. Notre application doit
en plus gérer des comptes, des rôles, un historique d'analyses, la validation des alertes et une caméra
en direct, pour plusieurs agents en même temps.

## Options étudiées
| Option | Gain | Perte |
|---|---|---|
| Streamlit seul (premier prototype, `app/dashboard.py`) | une page en Python, prête en une séance | un seul utilisateur, pas de comptes ni de rôles, tout le script relancé à chaque clic |
| FastAPI seule + une page JavaScript | une seule pile | sessions, formulaires, CSRF et pages à écrire à la main |
| **Flask (pages, sessions) + FastAPI (API)** | chaque outil pour ce qu'il fait bien ; le même pipeline derrière les deux | deux serveurs à lancer (un `compose.yaml` les démarre ensemble) |

## Décision
L'application web Flask sert les personnes (comptes, pages Jinja2, flux MJPEG, validation des alertes).
L'API FastAPI sert les programmes : `/v1/detect`, `/v1/count`, `/v1/question`, avec schémas Pydantic,
clé `X-API-Key` et documentation `/docs`. Les deux appellent `vehicle_counter` comme une bibliothèque.

## Conséquences
Deux jeux de tests (`tests/test_web.py`, `tests/test_api.py`). Une évolution du pipeline profite aux deux
sans changement. Streamlit reste dans le dépôt comme premier prototype, il n'est pas déployé.

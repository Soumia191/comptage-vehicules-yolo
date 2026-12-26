# ADR 006 — Déploiement et retour arrière de MaintAI



**Date :** 16 décembre 2026

**Statut :** Décision proposée — validation du déploiement en attente

**Projet :** MaintAI — TP7

**Étudiante :** Soumia Abbassi — EMSI Anfa, G1



## 1. Contexte



MaintAI comprend une API FastAPI, une interface Streamlit et un modèle de Machine Learning.



Le déploiement doit être reproductible, permettre la surveillance du service et faciliter le retour à une version précédente en cas de problème.



## 2. Décision



Nous retenons Docker, Docker Compose et GitHub Actions pour construire, vérifier et publier l'application.



Le workflow GitHub Actions doit exécuter les contrôles automatiques avant la publication d'une image versionnée sur GitHub Container Registry (GHCR).



Le modèle entraîné et les données de référence sont conservés séparément de l'image Docker.



## 3. Livraison sur le PC de déploiement



Le PC de déploiement doit disposer de Docker et des fichiers suivants :



\- `compose.yaml`

\- `.env` contenant la version de l'image et la clé API

\- `models/` contenant le modèle téléchargé depuis les artefacts CI

\- `data/` contenant les données de référence



L'application est téléchargée depuis GHCR avec `docker compose pull`, puis démarrée avec `docker compose up -d`.



Le code source Python et les outils d'entraînement ne sont pas nécessaires sur le PC de déploiement.



## 4. Gestion des versions et retour arrière



Chaque version publiée possède un tag identifiable, par exemple `v0.5.0` ou `v0.5.1`.



Pour mettre à jour MaintAI, on modifie `MAINTAI\_IMAGE` dans `.env`, puis on télécharge et démarre la nouvelle version.



En cas de problème, on restaure la valeur précédente de `MAINTAI\_IMAGE` ainsi que les artefacts du modèle compatibles avec cette version, puis on relance Docker Compose.



Les versions précédentes doivent rester disponibles pour permettre le retour arrière.



## 5. Sécurité et surveillance



La clé API reste dans `.env` et ne doit jamais être publiée sur GitHub.



Le service est surveillé à trois niveaux :



1\. Disponibilité du service avec `/health`.

2\. Requêtes HTTP, erreurs et latences avec les journaux Docker et `/stats`.

3\. Évolution des données avec `maintai.drift`.



## 6. Validation



Le déploiement local a été vérifié avec une image construite sur le PC de développement.



La publication de l'image sur GHCR, le déploiement depuis un autre PC et le retour arrière réel restent à valider.



Aucune publication GHCR ni aucun retour arrière réel ne sont déclarés comme effectués.

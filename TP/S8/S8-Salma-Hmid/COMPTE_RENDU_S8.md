# Compte rendu — Exercices S8 : Docker

**Étudiante :** Salma Hmid  
**Groupe :** G1 — EMSI Anfa  
**Date :** à confirmer
**Environnement de référence :** macOS, Docker 29.9.3, Docker Compose 5.7.0

**Provenance :** adapté du compte rendu de Soumia Abbassi. Les résultats expérimentaux ci-dessous proviennent de son exécution. Tests personnels non réexécutés.

## 1. Objectif

L'objectif de ces exercices est d'analyser quatre variantes d'un Dockerfile pour l'application MaintAI, d'identifier les problèmes et de proposer les corrections nécessaires.

## 2. Exercice A — Configuration réseau

**Problème identifié :**

La commande CMD utilise l'adresse `127.0.0.1`. Cette adresse limite l'écoute du serveur à l'intérieur du conteneur.

**Correction :**

Remplacer `127.0.0.1` par `0.0.0.0` dans la commande Uvicorn.

**Résultat :** correction validée par une construction Docker et un test HTTP.

## 3. Exercice B — Copie de l'interface

**Problème identifié :**

L'instruction `COPY ui ./ui` est absente.

**Correction :**

Ajouter cette instruction après `COPY maintai ./maintai`.

**Résultat :** Dockerfile corrigé et vérifié.

## 4. Exercice C — Chemin du module Python

**de MaintAI est copié dans `/app/maintai_code`, alors que la commande Uvicorn utilise `maintai.api.main:app`.

**Correction :**

Remplacer `COPY maintai ./maintai_code` par `COPY maintai ./maintai`.

**Résultat :** Dockerfile corrigé et vérifié.

## 5. Exercice D — Optimisation du cache Docker

**Problème identifié :**

Le code applicatif est copié avant l'installation des dépendances. Cela réduit l'efficacité du cache Docker lors des modifications du code.

**Correction :**

Organiser les instructions dans l'ordre suivant :

1. Copier `requirements-docker.txt`.
2. Installer les dépendances avec pip.
3. Copier le dossier `maintai`.
4. Copier le dossier `ui`.

**Résultat :** ordre des instructions corrigé et vérifié.

## 6. Tests pratiques

La variante A corrigée a été utilisée pour construire l'image `s8-maintai:test`.

**Construction :**


```bash
docker build -t s8-maintai:test .
```

**Résultat :** construction réussie en 575,5 secondes, avec 11/11 étapes terminées.

### Démarrage du conteneur

```bash
docker run --rm --name s8-maintai-test -p 18000:8000 s8-maintai:test
```

**Résultat :** le serveur Uvicorn a démarré correctement.

### Test de l'API

```bash
curl -i http://localhost:18000/health
```

**Résultat :** HTTP 200 OK.

```json
{"status":"ok","model_loaded":false}
```

L'API fonctionne, mais aucun modèle entraîné n'a été chargé.

### Arrêt du conteneur

Le conteneur a été arrêté avec Ctrl+C. La commande `docker ps` a confirmé qu'il n'était plus en cours d'exécution.

## 7. Limites des tests

Seule la variante A corrigée a été construite et exécutée.

Les variantes B, C et D ont été corrigées et comparées, mais n'ont pas été construites individuellement.

## 8. Conclusion

Les quatre exercices ont permis de comprendre la configuration réseau Docker, la copie des fichiers, les chemins des modules Python et l'optimisation du cache.

La construction Docker et le test HTTP ont confirmé le fonctionnement de la variante A corrigée.


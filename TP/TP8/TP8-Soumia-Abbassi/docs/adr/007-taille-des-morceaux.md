# ADR 007 : Choix de la taille des morceaux pour le RAG

**Date :** 23/12/2026
**Auteure :** Soumia Abbassi — EMSI Anfa, G1

## Contexte

Le système RAG de MaintAI recherche des informations dans les documents techniques de maintenance grâce aux embeddings Ollama `qwen3-embedding:0.6b`.

La taille des morceaux et leur chevauchement influencent le nombre de vecteurs, le temps d'indexation et la précision de la recherche.

L'objectif est d'améliorer la pertinence des passages retrouvés, mesurée par `hit@1` et `hit@3` sur 15 questions.

## Options étudiées

### Option A — 60 mots, chevauchement de 15 mots

- 55 morceaux.
- Indexation en 36 secondes.
- `hit@1` : 0,53 (8/15).
- `hit@3` : 0,87 (13/15).

**Avantage :** passages courts et ciblés.

**Inconvénient :** certains éléments de contexte peuvent être séparés entre plusieurs morceaux.

### Option B — 150 mots, chevauchement de 30 mots

- 22 morceaux.
- Indexation en 32 secondes.
- `hit@1` : 0,67 (10/15).
- `hit@3` : 0,87 (13/15).

**Avantage :** davantage de contexte par passage, moins de morceaux à indexer et amélioration de `hit@1`.

**Inconvénient :** les passages sont moins ciblés et certaines réponses restent difficiles à retrouver.

### Option C — 30 mots, chevauchement de 10 mots

- 118 morceaux.
- Indexation en 40 secondes.
- hit@1 : 0,53 (8/15).
- hit@3 : 0,73 (11/15).

Les morceaux courts permettent une recherche ciblée,
mais peuvent séparer les informations utiles.

Cette configuration est moins performante que 150/30
sur le jeu de 15 questions étudié.

## Décision

Nous retenons **150 mots avec un chevauchement de 30 mots** pour le prototype MaintAI.

Cette configuration améliore `hit@1` de 0,53 à 0,67, soit deux questions supplémentaires correctement retrouvées en première position, tout en conservant `hit@3` à 0,87.

Elle utilise également 22 vecteurs contre 55 dans la configuration initiale.

Cette décision repose sur les mesures réalisées sur les 15 questions du TP8 ; elle devra être réévaluée sur un corpus plus large.

## Conséquences

La configuration retenue réduit le nombre de morceaux, mais ne supprime pas toutes les erreurs de recherche.

Par exemple, la question « Où faut-il jeter les chiffons pleins d'huile ? » reste ratée à `hit@3`.

La recherche renvoie notamment `manuel_atelier.md` avec un score de 0,432, puis `procedure_lubrification.md` avec 0,367 et `notice_tour.md` avec 0,345. Ces passages sont liés au domaine de la maintenance, mais ne satisfont pas le critère attendu par l'évaluation.

Les prochaines améliorations possibles sont l'analyse des questions ratées, l'ajustement des frontières des morceaux et la comparaison sur davantage de questions.

La mesure `hit@k` doit être conservée pour vérifier que toute modification apporte un gain réel.
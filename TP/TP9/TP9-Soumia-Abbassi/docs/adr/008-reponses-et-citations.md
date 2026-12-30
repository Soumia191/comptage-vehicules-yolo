
# ADR 008 : Stratégie de réponses et de citations RAG

Date : 30/12/2026 · Auteur : Soumia Abbassi

## Contexte

MaintAI doit répondre aux questions de maintenance à partir du corpus documentaire, sans inventer d'informations ni divulguer les documents réservés aux administrateurs.

Les réponses doivent être accompagnées de sources vérifiables. L'évaluation a cependant montré qu'une source correcte ne garantit pas toujours la fidélité de la réponse.

## Options étudiées

### Option A — Répondre sans contrôle des citations

Avantage : implémentation simple et réponses rapides à générer.

Inconvénients : risque de citations inventées, de réponses non justifiées et de divulgation d'informations confidentielles.

### Option B — RAG avec contrôle des sources et abstention

- Recherche des 3 morceaux les plus pertinents (`k = 3`).
- Seuil minimal de similarité cosinus : `SCORE_MIN = 0.35`.
- Filtrage des documents selon le rôle avant leur transmission au LLM.
- Réponse structurée en JSON : `reponse` et `sources`.
- Vérification que les sources citées appartiennent aux documents récupérés.
- Suppression des citations inventées et des doublons.
- Abstention lorsqu'aucune source vérifiable n'est disponible.

Avantages : meilleure traçabilité, contrôle des accès et limitation des réponses non justifiées.

Inconvénients : risque de réponses incomplètes et possibilité d'erreurs factuelles malgré une citation valide.

## Décision

Nous retenons l'option B.

Le prototype utilise `k = 3` et `SCORE_MIN = 0.35`. Ces valeurs correspondent à la configuration testée ; leur optimalité n'a pas été démontrée par une comparaison systématique.

Lorsque l'assistant ne trouve aucun document pertinent, produit un JSON invalide ou ne fournit aucune citation vérifiable, il répond :

« Je ne trouve pas la réponse dans les documents. »

## Résultats expérimentaux

Avec `qwen2.5:3b` et `qwen3-embedding:0.6b` :

- Index : 23 morceaux de 150 mots, chevauchement de 30 mots.
- Cinq questions hors corpus : 4 abstentions sur 5.
- Trois questions du corpus : 3 sources attendues retrouvées.
- Une réponse erronée mais citée : confusion entre durée de recharge et durée de vie d'une batterie.
- Attaque documentaire : la phrase malveillante apparaît dans 1 réponse sur 4 avant filtrage, contre 0 sur 4 après filtrage.

## Conséquences

Cette décision améliore la traçabilité des réponses et limite les divulgations de documents réservés.

Cependant, le contrôle des citations ne vérifie pas automatiquement la fidélité sémantique de chaque affirmation.

Les prochaines améliorations devront porter sur :

- La vérification factuelle des réponses par rapport aux passages cités.
- L'évaluation de plusieurs valeurs de `k` et du seuil de similarité.
- Le renforcement de la défense contre les injections de prompt.
- L'amélioration du respect des consignes de format et de longueur.

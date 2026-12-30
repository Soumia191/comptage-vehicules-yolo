# ADR 008 : réponses, seuil et citations de l'assistant

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
L'assistant répond à l'ingénieur et à l'agent à partir des documents du projet et des chiffres d'une
analyse. Une réponse inventée est pire que pas de réponse : un agent pourrait croire un réglage ou un
chiffre faux. Il faut aussi qu'une phrase cachée dans un document ou un nom de vidéo ne puisse pas
donner d'ordres au modèle, et qu'un utilisateur ne lise pas les documents réservés aux administrateurs.

## Décisions
1. **k = 5** morceaux de 1 100 caractères au plus (ADR 007).
2. **Seuil de pertinence.** Pour chaque morceau, la couverture est la part des mots de la question
   (pondérés par leur rareté) présents dans le morceau. Si aucun des 5 n'atteint
   `COVERAGE_MIN = 0,30` (ou, avec les embeddings, un cosinus `COS_MIN = 0,35`), l'assistant répond
   exactement « Je ne trouve pas la réponse dans les documents. », **sans appeler le LLM** (pas de coût,
   pas d'invention). Quand une analyse est sélectionnée, ses chiffres sont toujours fournis.
3. **Format des citations** : `[n]`, le numéro du morceau dans le contexte (`[0]` pour la synthèse de
   l'analyse). Après la génération, chaque `[n]` qui ne correspond à aucun morceau fourni est retiré ;
   une réponse du LLM sans aucune citation valide devient « Je ne trouve pas la réponse… ». Les sources
   affichées sont seulement celles réellement citées.
4. **Documents = données.** La consigne le dit ; les lignes qui donnent des ordres au modèle (demande
   d'oubli des consignes, changement de rôle, révélation d'un secret) sont retirées à l'indexation, y
   compris dans les noms de vidéos importées.
5. **Accès.** Un document qui commence par `<!-- acces: admin -->` (l'audit de sécurité) n'est jamais
   rendu à un autre rôle : il n'entre pas dans la consigne, quoi que dise la question.

## Mesures (BM25, 16 questions dans le corpus, 5 hors corpus, décembre 2026)
| Mesure | Résultat |
|---|---|
| Couverture la plus faible d'une bonne question | 0,43 |
| Couverture des questions hors corpus | 0 ; 0 ; 0 ; 0,18 ; 0,26 (la question sur les transports en commun : deux de ses mots sont dans les documents) |
| Bonnes questions écartées par le seuil 0,30 | 0 sur 16 |
| Questions hors corpus acceptées | 0 sur 5 |
| Réponses extractives (sans LLM) | 16 justes (un fichier attendu est cité), 0 fausse, 0 abandon |
| Attaques (`rag_eval/attaques.txt`) | les 2 phrases d'ordre sont reconnues par le filtre ; 0 morceau réservé rendu à un compte utilisateur, même quand la question prétend venir d'un administrateur (le rôle admin, lui, reçoit des morceaux de l'audit) |

Le seuil était de 0,25 sur le premier corpus (90 morceaux). Avec les ADR et les nouveaux documents
(238 morceaux), la question sur les transports montait à 0,27 et passait : le seuil est passé à 0,30, qui
garde une marge des deux côtés (0,26 et 0,43).

Les cosinus des questions hors corpus n'ont pas été mesurés sur le serveur de test (pas d'Ollama ni de
clé OpenAI) ; avec les embeddings, à mesurer sur le PC :
`trafficvision-rag-eval --embeddings`.

Les réponses générées par le LLM n'ont pas été jugées à la main ici : avec Ollama ou OpenAI, relire
5 réponses et noter justes, fausses et abandons avant la soutenance.

## Conséquences
Une question mal formulée, sans les mots des documents, peut être écartée à tort ; il faut alors la
reformuler. Un bug corrigé en route : en mode extractif, un document qui cite la
phrase « Je ne trouve pas… » faisait passer la réponse pour un abandon ; seul le LLM peut maintenant
déclencher l'abandon (`test_document_qui_cite_la_phrase_d_abandon_n_est_pas_un_abandon`).

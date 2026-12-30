# ADR 007 : taille des morceaux de l'assistant

- **Statut** : acceptée
- **Date** : 2026-12

## Contexte
L'assistant cherche dans la documentation (README, `docs/`, ADR, rapports, configuration, docstrings des
modules) les passages à donner au LLM. Des morceaux trop petits coupent une explication en deux ; trop
grands, ils noient la réponse et allongent la consigne envoyée au LLM (temps, coût).

## Découpage
Par titres Markdown d'abord : chaque section devient un morceau, avec le fil d'Ariane de ses titres
(« Interface web › Sécurité »). Une section plus longue que la taille maximale est coupée entre deux
paragraphes. **Pas de chevauchement** : le fil d'Ariane redonne le contexte qu'un chevauchement
apporterait, et une section reste entière quand elle tient dans la taille. Le chevauchement n'a pas été
mesuré.

## Mesures
`rag_eval/questions.jsonl` : 16 questions, chacune avec les fichiers qui contiennent la réponse.
Recherche lexicale BM25 (sans embeddings, comme sur une machine sans Ollama), décembre 2026.

| Taille maximale | Morceaux | Taille moyenne | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|---|
| 500 caractères | 321 | 450 | 75 % | 88 % | 94 % |
| **1 100 caractères** | 238 | 607 | 75 % | 94 % | **100 %** |
| 2 000 caractères | 206 | 702 | 75 % | 100 % | 100 % |

À 500 caractères, la question sur les performances n'a plus sa réponse dans les 5 premiers morceaux.

## Décision
**1 100 caractères, k = 5.** Le LLM reçoit 5 morceaux : c'est hit@5 qui compte, et 1 100 et 2 000 font
tous les deux 100 %. À égalité, 1 100 donne une consigne plus courte (environ 3 000 caractères de
contexte contre 3 500), donc une réponse plus rapide avec Ollama sur processeur et moins chère avec
OpenAI. La différence de hit@3 (94 % contre 100 %) tient à une seule question sur 16.

## Conséquences
16 questions, c'est peu : une question change hit@k de 6 points. À refaire avec
`trafficvision-rag-eval` à chaque ajout de documents. Limite connue : un tableau Markdown sans ligne
vide n'est pas coupé (la section 4 et 5 de l'étude de conception fait 6 100 caractères) ; il reste un
seul gros morceau.

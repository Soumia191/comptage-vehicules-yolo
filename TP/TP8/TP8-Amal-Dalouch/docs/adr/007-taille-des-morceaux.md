# ADR 007 : Choix de la taille des morceaux pour la recherche sémantique de MaintAI

- **Date :** 30/12/2026 (mesures initiales du 23/12/2026, reproduites le 30/12/2026)
- **Membre :** Amal Dalouch
- **Auteure :** Amal Dalouch
- **Groupe :** G1 — 5IADATA
- **Établissement :** EMSI
- **Module :** Déploiement d'applications intelligentes — TP8
- **Dossier :** `TP8-Amal-Dalouch`
- **Branche Git :** `tp8-amal-dalouch`
- **Chemin GitHub :** `TP/TP8/TP8-Amal-Dalouch/`
- **Statut :** Accepté
- **Sources :** gabarit `000-modele.md`, corpus et jeu d'évaluation fournis avec le starter du cours ; mesures réalisées sur mon projet.

## Contexte

MaintAI intègre la brique de recherche d'un système RAG afin de retrouver, dans la documentation de maintenance, les passages utiles pour répondre à la question d'un technicien. Le corpus fourni compte 17 documents Markdown (notices, procédures, rapports d'incident, registre, manuel d'atelier), soit 2 367 mots au total. Les documents sont courts : de 77 à 478 mots, et 14 d'entre eux ne dépassent pas 150 mots.

Chaque document est découpé en morceaux (*chunks*) par la fonction `decouper`, puis chaque morceau est transformé en un vecteur de 1 024 dimensions par le modèle `qwen3-embedding:0.6b`, servi localement par Ollama. La recherche classe les morceaux par similarité cosinus avec la question.

La taille des morceaux impose un compromis. Un morceau court représente une seule idée, mais risque de séparer la réponse des éléments qui permettent de la retrouver. Un morceau long conserve ce contexte, au prix d'une représentation moins ciblée. Il faut donc fixer une taille et un chevauchement à partir de mesures réalisées sur le corpus du projet.

## Configurations étudiées et chevauchement

Deux configurations ont été comparées, conformément aux tailles proposées par le sujet du TP8 :

| Configuration | Taille | Chevauchement | Taux de chevauchement | Pas d'avancement |
|---|---:|---:|---:|---:|
| A — morceaux courts | 30 mots | 6 mots | 20 % | 24 mots |
| B — morceaux longs | 150 mots | 30 mots | 20 % | 120 mots |

Le chevauchement est le nombre de mots partagés par deux morceaux consécutifs d'un même document. La fenêtre avance de `taille − chevauchement` mots, ce qui réduit le risque de couper une information située à la frontière. Le taux a été fixé à 20 % dans les deux cas pour que la comparaison porte principalement sur la taille.

La configuration par défaut du starter (60 mots, chevauchement de 15) a servi à un premier essai de recherche, sans mesure de `hit@k`. Elle n'entre donc pas dans cette comparaison.

## Résultats des expérimentations

L'évaluation porte sur les 15 questions de `rag_eval/questions.jsonl`. Une question est réussie si l'un des *k* premiers morceaux provient du document attendu **et** contient l'expression attendue.

| Indicateur | A — 30 / 6 | B — 150 / 30 |
|---|---:|---:|
| Nombre de morceaux | 103 | 22 |
| Longueur moyenne d'un morceau | 28,0 mots | 114,4 mots |
| Mots indexés (doublons compris) | 2 883 | 2 517 |
| Mémoire des vecteurs (float32) | ≈ 412 Kio | 88 Kio |
| Durée d'indexation (30/12/2026) | 53 s | 43 s |
| `hit@1` | 0,60 (9/15) | **0,67 (10/15)** |
| `hit@3` | 0,67 (10/15) | **0,87 (13/15)** |
| Questions sans réponse dans le top 3 | 5 | 2 |
| MRR (moyenne de l'inverse du rang) | 0,69 | **0,80** |

Les quatre valeurs de `hit@k` sont identiques à celles consignées dans la première version de cet ADR le 23/12/2026. Ce jour-là, l'indexation de la configuration B avait duré 46 s ; la durée de la configuration A n'avait pas été conservée. Le MRR et les rangs détaillés ont été calculés en complément, à partir des mêmes index ; le détail par question figure dans le [compte rendu](../../COMPTE_RENDU.md). Les durées du tableau proviennent d'une seule exécution par configuration et restent indicatives.

L'analyse par question montre que les deux configurations ne réussissent pas les mêmes cas :

| Résultat à `hit@3` | Nombre de questions |
|---|---:|
| Réussies par A et B | 8 |
| Réussies par B seulement | 5 |
| Réussies par A seulement | 2 |
| Ratées par A et B | 0 |

## Avantages et inconvénients

### Configuration A — 30 mots, chevauchement de 6 mots

**Avantages**

- Chaque vecteur représente une information précise. Les deux questions portant sur un fait isolé dans un long document hétérogène (emplacement des chiffons huilés dans le manuel, date de remplacement de la courroie de C1 dans le registre) sont trouvées au premier rang, alors que B les manque.
- Le volume transmis au LLM reste faible : environ 88 mots en moyenne pour les trois premiers morceaux.
- Le bruit apporté par des informations sans rapport est limité.

**Inconvénients**

- La réponse est souvent séparée de son contexte. Pour trois des cinq échecs, le premier résultat provient du bon document mais ne contient pas l'expression attendue. Par exemple, pour « Pourquoi la presse 3 est-elle tombée en panne en 2024 ? », le début du rapport d'incident arrive en tête (0,703), tandis que le passage qui donne la cause, où « presse 3 » n'apparaît plus, tombe au 6e rang (0,434).
- Élargir la recherche aide peu : passer de k = 1 à k = 3 ne récupère qu'une question.
- Un chevauchement de 6 mots ne protège pas toujours une expression courte : « l'arrêt d'urgence à câble » est tronqué à la fin du premier résultat de la question sur la bande transporteuse.
- L'index contient près de cinq fois plus de vecteurs et 516 mots dupliqués.

### Configuration B — 150 mots, chevauchement de 30 mots

**Avantages**

- Le titre du document, la machine concernée et la réponse restent généralement dans le même morceau. Les cinq échecs de la configuration A sont corrigés.
- Le `hit@3` gagne 20 points, soit trois questions de plus, ce qui compte pour un RAG où le LLM reçoit plusieurs passages.
- L'index est compact (22 vecteurs) et son indexation a été un peu plus rapide.
- Avec 30 mots de chevauchement, une expression attendue de quelques mots ne peut pas disparaître à une frontière.

**Inconvénients**

- Un fait isolé se dilue dans un morceau qui mélange plusieurs sujets. Les deux échecs concernent `manuel_atelier.md` et `registre_maintenance_2025.md`, les deux documents les plus longs et les plus hétérogènes ; dans les deux cas, le bon passage est au 4e rang.
- Le contexte transmis au LLM est près de quatre fois plus volumineux (environ 330 mots en moyenne pour les trois premiers morceaux), ce qui augmentera le coût et la latence de génération.
- Le chevauchement ne suffit pas toujours : pour la courroie de C1, l'entrée du registre est coupée et le morceau classé premier commence après la date attendue.

## Décision

Je retiens **des morceaux de 150 mots avec un chevauchement de 30 mots**.

Le critère principal est `hit@3`, car la recherche est destinée à alimenter un LLM avec plusieurs passages : une réponse absente du contexte ne pourra pas être produite de façon fiable. La configuration B couvre 13 questions sur 15 contre 10 sur 15. Elle fait aussi légèrement mieux à `hit@1` (une question d'écart) et demande un index plus léger. Ce choix est cohérent avec la forme du corpus, où la plupart des documents traitent d'un seul sujet en une centaine de mots.

## Conséquences

- L'index doit être construit avec `python -m maintai.rag.index --taille 150 --chevauchement 30`. Les valeurs par défaut du code restent 60 et 15 : omettre ces options produirait un autre index.
- La recherche doit renvoyer au moins trois morceaux. Avec un seul, trois questions supplémentaires seraient perdues.
- Tout changement de taille, de chevauchement ou de modèle d'embedding impose de reconstruire l'index et de relancer l'évaluation.
- Le budget de contexte du futur LLM doit prévoir jusqu'à 450 mots pour trois morceaux (402 au maximum observé sur les 15 questions).

## Limites

- **Échantillon réduit.** Sur 15 questions, une seule question vaut 6,7 points. L'écart à `hit@1` n'est pas significatif, et celui à `hit@3` reste fragile.
- **Biais de sélection.** Les mêmes questions servent à choisir la configuration et à mesurer sa qualité. Le score obtenu est probablement optimiste.
- **Dépendance au corpus.** Avec 150 mots, 14 documents sur 17 tiennent dans un seul morceau. Le résultat pourrait changer sur des notices industrielles de plusieurs pages.
- **Exploration partielle.** Seules deux tailles et un taux de chevauchement ont été évalués. L'effet propre du chevauchement n'a pas été isolé.
- **Métrique imparfaite.** Le critère exige une source unique et une sous-chaîne exacte. Il pénalise une réponse équivalente présente dans un autre document et peut valider un passage où le mot attendu apparaît hors du contexte utile. Ainsi, en configuration A, la question sur la pompe à sec est comptée réussie alors que le morceau s'arrête à « détruit » et que le mot « garniture » provient de la ligne d'entretien précédente.
- **Périmètre.** Seule la recherche est évaluée. La qualité des réponses générées à partir de ces morceaux reste à mesurer.

## Pistes de révision

Comme les erreurs des deux configurations ne se recouvrent pas, un découpage qui suit la structure des documents (sections du manuel, entrées du registre), éventuellement préfixé par le titre, mérite d'être testé. Une recherche hybride combinant mots-clés et embeddings, ou un réordonnancement des résultats, pourrait aussi aider pour les identifiants comme « C1 ». Cette décision sera réexaminée si le corpus s'enrichit ou si un jeu de questions plus large devient disponible.

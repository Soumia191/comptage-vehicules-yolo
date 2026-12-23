# Compte rendu · TP8, partie 1 : un LLM dans MaintAI, et la recherche par le sens

**Groupe :** …  ·  **Membres :** …  ·  **Date :** …

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP8.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).
> Quand une partie demande une **prédiction**, écrivez-la **avant** d'exécuter, et ne la corrigez pas ensuite.

---

## 1. Mise en place (dans `TP/TP8`)

Sortie de `ollama list` (les deux modèles) :

```
(collez ici)
```

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
(collez ici)
```

## 2. Sprint 1 : du message du technicien à un incident vérifié

**Prédiction.** Sur les 5 messages de `messages.txt`, combien de réponses du LLM seront valides **sans** le schéma imposé ? Et avec ?

Sans : …  ·  Avec : …

Votre classe `Incident` et votre fonction `extraire_incident` :

```python
(collez ici)
```

Sortie de `python -m maintai.llm "..."` pour deux messages, et le temps de réponse :

```
(collez ici)
```

Un incident **valide mais faux** que vous avez obtenu : le message, la réponse, et ce qui est faux.

…

## 3. Sprint 2 : chercher par le sens

**Prédiction.** Avec des morceaux de 30 mots, puis de 150 mots : lequel aura le meilleur hit@3 ? le meilleur hit@1 ? Pourquoi ?

…

Vos fonctions `decouper` et `chercher` :

```python
(collez ici)
```

Sorties de `python -m maintai.rag.index` et `python -m maintai.rag.evaluate` (et `-k 1`) pour vos deux tailles :

```
(collez ici)
```

| Taille, chevauchement | Morceaux | Durée de l'index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| … | … | … | … | … |
| … | … | … | … | … |

Une question ratée : quel morceau la recherche a-t-elle rendu à la place, et pourquoi selon vous ?

…

## 4. Décision : l'ADR 007 « taille des morceaux »

Copiez `docs/adr/000-modele.md` en `docs/adr/007-taille-des-morceaux.md` et remplissez-le avec **vos** mesures.

## 5. Questions de compréhension

1. Pourquoi `extraire_incident` reçoit-elle le LLM en paramètre ? Que se passerait-il dans la CI de GitHub sinon ?
2. Votre test `test_une_reponse_invalide_est_renvoyee_une_fois_avec_l_erreur` passe. Prouve-t-il que le vrai modèle corrige ses erreurs ?
3. Pourquoi faut-il le même modèle d'embedding pour l'index et pour les questions ?
4. Un score de 0,40 entre une question et un morceau : est-ce une bonne correspondance ?

## 6. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?) :

…

## 7. Ce qui reste flou

…

# Compte rendu · TP8, partie 1 : un LLM dans MaintAI, et la recherche par le sens

**Groupe :** G1 — 5IADATA
**Membre :** Soumia Abbassi
**Établissement :** EMSI Anfa
**Date :** 23 décembre 2026

> Les observations ci-dessous proviennent des commandes réellement exécutées. Les prédictions qui devaient être écrites avant l'expérience n'ont pas été consignées à temps : elles ne sont pas reconstituées après coup.

---

## 1. Mise en place (dans `TP/TP8`)

**Dossier de travail :** `TP/TP8/TP8-Soumia-Abbassi` ; branche `tp8-soumia` dans un worktree Git indépendant.

**Sortie de `ollama list` :**

```text
NAME                    ID              SIZE      MODIFIED
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    7 seconds ago
qwen2.5:3b              357c53fb659c    1.9 GB    4 weeks ago
```

**Dernière ligne de `python -m pytest` avant de modifier le code :**

```text
21 failed, 52 passed, 4 warnings in 58.08s
```

Les échecs initiaux portaient sur le workflow CI à la racine (5 tests), l'extraction LLM et la validation Pydantic (8 tests), et le découpage/recherche RAG (8 tests).

**Contrôle local après les corrections :**

```text
73 passed, 4 warnings in 31.88s
All checks passed!  (ruff check maintai tests ui)
```

Ce résultat est local. La CI GitHub du TP8 n'a pas encore été exécutée.

## 2. Sprint 1 : du message du technicien à un incident vérifié

**Prédiction à écrire avant l'expérience :** combien de réponses seraient valides sans schéma, et avec schéma, sur les 5 messages de `messages.txt` ?

**Non consignée avant exécution.** Aucune comparaison systématique des cinq messages avec/sans schéma n'a été réalisée. Il serait incorrect d'inventer ces taux après l'expérience.

**Classe `Incident` et fonction `extraire_incident` implémentées :**

```python
class Incident(BaseModel):
    """Formulaire validé d'un incident de maintenance."""
    machine: str
    symptome: Literal["surchauffe", "vibration", "bruit", "fuite", "arret", "autre"]
    urgence: int = Field(ge=1, le=3)
    temperature_c: float | None = Field(default=None, ge=-20, le=150)


def extraire_incident(message: str, llm: LLM) -> Incident:
    """Valide la réponse LLM et autorise une seule correction."""
    consigne = (
        "Extrais l'incident du message du technicien.\n"
        "Réponds uniquement avec un objet JSON valide.\n"
        "Champs obligatoires : machine, symptome, urgence.\n"
        "Symptome : surchauffe, vibration, bruit, fuite, arret, autre.\n"
        "Urgence : entier compris entre 1 et 3.\n"
        "temperature_c : nombre entre -20 et 150, ou null.\n\n"
        f"Message du technicien : {message}"
    )
    for tentative in range(2):
        brut = llm(consigne)
        try:
            return Incident.model_validate_json(brut)
        except ValidationError as erreur:
            if tentative == 0:
                consigne += (
                    "\n\nRéponse invalide.\n"
                    f"Erreur de validation : {erreur}\n"
                    "Corrige la réponse et renvoie uniquement "
                    "un objet JSON valide, sans Markdown."
                )
    raise ValueError("Le LLM n'a pas produit de JSON valide")
```

Le modèle est appelé via `ollama_incident`, avec `Incident.model_json_schema()` transmis au champ `format`, `temperature=0` et un seul nouvel essai si Pydantic rejette la réponse.

**Deux messages exécutés avec Ollama `qwen2.5:3b` et chronométrés :**

```text
MESSAGE 1 : la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin
{"machine": "presse", "symptome": "surchauffe", "urgence": 1, "temperature_c": 85.0}
Durée : 15.94 secondes

MESSAGE 2 : Compresseur C2 : bruit métallique au démarrage, rien d'urgent
{"machine": "Compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}
Durée : 8.26 secondes
```

**Exemple d'incident valide mais faux :** pour le premier message, la réponse est conforme au schéma Pydantic mais `machine` vaut `"presse"` au lieu de `"presse 3"`. L'identifiant de la machine a été perdu. Cela montre qu'une validation syntaxique et de domaine ne garantit pas l'exactitude de l'extraction.

**Tests du Sprint 1 :** `10 passed in 0.29s` avec le faux LLM (tests unitaires), puis appels réels Ollama réussis pour les deux messages ci-dessus. Les deux appels ne suffisent pas à mesurer le taux de validité sur l'ensemble des cinq messages.

## 3. Sprint 2 : chercher par le sens

**Prédiction préalable demandée (30 mots contre 150 mots) :** non consignée avant les expériences. Les expériences réellement menées comparent **60 mots / chevauchement 15** à **150 mots / chevauchement 30**, et non 30 mots contre 150 mots. La distinction est maintenue.

**Fonctions `decouper` et `chercher` implémentées :**

```python
def decouper(texte: str, taille: int = 60, chevauchement: int = 15) -> list[str]:
    """Découpe un texte en morceaux avec chevauchement."""
    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")
    mots = texte.split()
    pas = taille - chevauchement
    return [
        " ".join(mots[i:i + taille])
        for i in range(0, len(mots), pas)
        if i == 0 or i + chevauchement < len(mots)
    ]


def chercher(question: str, index: Index, embed: Embedder, k: int = 3) -> list[dict]:
    """Renvoie les k morceaux les plus proches de la question."""
    if k <= 0:
        return []
    vecteur_question = normaliser(embed([question]))[0]
    scores = index.vecteurs @ vecteur_question
    indices = np.argsort(scores)[::-1][:k]
    return [
        {
            "source": index.morceaux[i]["source"],
            "texte": index.morceaux[i]["texte"],
            "score": round(float(scores[i]), 3),
        }
        for i in indices
    ]
```

**Embeddings réels :** `qwen3-embedding:0.6b` via Ollama, dimension **1 024**. **Tests unitaires RAG :** `13 passed in 0.24s`.

**Résultats des indexations et évaluations :**

```text
60 mots, chevauchement 15 :
55 morceaux, vecteurs de 1024 nombres, 36 s
hit@1 = 0.53 (8/15 questions)
hit@3 = 0.87 (13/15 questions)

150 mots, chevauchement 30 :
22 morceaux, vecteurs de 1024 nombres, 32 s
hit@1 = 0.67 (10/15 questions)
hit@3 = 0.87 (13/15 questions)
```

Taille / chevauchement	Morceaux	Durée	hit@1	hit@3
30 / 10	118	40 s	0,53	0,73
60 / 15	55	36 s	0,53	0,87
150 / 30	22	32 s	0,67	0,87


Trois configurations ont été évaluées sur 15 questions avec le modèle qwen3-embedding:0.6b. La configuration 150/30 a été retenue, car elle obtient le meilleur hit@1 (10/15), maintient un hit@3 de 13/15 et nécessite seulement 22 morceaux. L'index final 150/30 a été restauré et son hit@3 a été vérifié.

**Décision provisoire :** retenir **150/30**, qui retrouve deux réponses supplémentaires en première position, avec le même `hit@3` et moins de morceaux. Ces résultats ne concernent que 15 questions et ne démontrent pas une supériorité générale.

**Question ratée — « Où faut-il jeter les chiffons pleins d'huile ? » (index 150/30) :**

```text
0.432  manuel_atelier.md          les poubelles ordinaires. Les huiles usagées sont vidées dans la cuve ...
0.367  procedure_lubrification.md # Procédure : lubrification des roulements Un roulement mal graissé ch...
0.345  notice_tour.md             # Notice : tour à commande numérique TN-400 (tours T1 et T2) ## Descri...
```

Les documents récupérés parlent de gestion des déchets, d'huiles ou de maintenance et sont donc proches sémantiquement, mais les morceaux affichés ne satisfont pas la condition de l'évaluation : **bonne source et présence de la réponse attendue dans le passage**. Le score de similarité n'est pas une preuve que la réponse est présente.

## 4. Décision : ADR 007 « taille des morceaux »

L'ADR a été créé dans `docs/adr/007-taille-des-morceaux.md` (présence vérifiée par `Test-Path` → `True`). Il compare 60/15 à 150/30 et retient provisoirement **150/30** sur la base de `hit@1 = 0,67`, `hit@3 = 0,87` et 22 morceaux. Cette décision reste révisable avec un jeu d'évaluation plus grand.

## 5. Questions de compréhension

**1. Pourquoi `extraire_incident` reçoit-elle le LLM en paramètre ? Que se passerait-il dans la CI de GitHub sinon ?**

Il s'agit d'une injection de dépendance. On peut remplacer l'appel réseau par une fonction simulée qui renvoie des réponses prédéfinies : les tests sont ainsi rapides, reproductibles et ne nécessitent pas de serveur Ollama dans le runner GitHub Actions. Sans cette séparation, les tests dépendraient d'un service externe et pourraient échouer même si la logique Python est correcte.

**2. Le test de nouvelle tentative passe. Prouve-t-il que le vrai modèle corrige ses erreurs ?**

Non. Le test utilise un faux LLM programmé pour renvoyer successivement une réponse invalide puis une réponse valide. Il prouve que notre code envoie une deuxième consigne et valide sa réponse ; il ne mesure pas la capacité réelle du modèle Ollama à corriger ses propres erreurs. Cette capacité nécessiterait un protocole expérimental avec plusieurs réponses invalides et leurs résultats observés.

**3. Pourquoi faut-il le même modèle d'embedding pour l'index et les questions ?**

Pour que les vecteurs des documents et ceux des questions soient dans le même espace vectoriel, avec une dimension et une géométrie compatibles. Sinon, les produits scalaires peuvent être impossibles à calculer ou les similitudes dépourvues de sens. Le même prétraitement et la même version de modèle doivent aussi être conservés.

**4. Un score de 0,40 entre une question et un morceau : est-ce une bonne correspondance ?**

Pas nécessairement. Le score cosinus n'est pas une probabilité de bonne réponse ; son interprétation dépend du modèle, du corpus et de la distribution des scores. Il faut examiner les passages et mesurer les résultats sur des questions annotées, par exemple avec `hit@1` et `hit@3`. L'erreur sur les chiffons montre qu'un passage classé premier à 0,432 peut manquer la réponse attendue.

## 6. Le rendu Git

- **Dépôt :** `Soumia191/comptage-vehicules-yolo`.
- **Branche de travail :** `tp8-soumia`, créée depuis `origin/main` dans un worktree séparé.
- **État local :** 73 tests réussis, 4 avertissements, Ruff réussi ; workflow `ci.yml` copié à la racine `.github/workflows/ci.yml` et 6 tests CI locaux réussis.
- **Commits TP8 :** non encore créés dans les opérations présentées.
- **Pull Request TP8 :** non encore créée ; aucun lien à renseigner.
- **CI distante :** non vérifiée ; aucun run GitHub Actions TP8 confirmé.

## 7. Ce qui reste flou

Les prédictions demandées avant les expériences n'ont pas été consignées et ne peuvent donc pas être reconstituées. Le taux de réponses JSON valides **avec et sans schéma sur les cinq messages** n'a pas encore été mesuré. Le test demandé à 30 mots n'a pas été exécuté : seules les configurations 60/15 et 150/30 ont été comparées. Il reste à vérifier le comportement du workflow sur GitHub après publication, à compléter éventuellement les expériences manquantes et à ouvrir la Pull Request du TP8.

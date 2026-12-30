# Compte rendu — TP8 : intégration d'un LLM dans MaintAI et recherche sémantique

- **Membre :** Amal Dalouch
- **Auteure :** Amal Dalouch
- **Groupe :** G1 — 5IADATA
- **Établissement :** EMSI
- **Module :** Déploiement d'applications intelligentes
- **Travail :** TP8
- **Date :** 30 décembre 2026 (expérimentations initiales du 23 décembre 2026)
- **Dossier :** `TP8-Amal-Dalouch`
- **Branche Git :** `tp8-amal-dalouch`
- **Chemin GitHub :** `TP/TP8/TP8-Amal-Dalouch/`

> **Origine des résultats.** Les expérimentations ont été menées le 23 décembre 2026 sur mon projet local. Seuls les scores de l'ADR avaient été consignés ce jour-là. Les sorties de terminal reproduites ici proviennent d'une nouvelle exécution du même code, le 30 décembre 2026. Les scores `hit@k` obtenus sont identiques à ceux du 23 décembre. Les prédictions demandées avant chaque expérience n'ont pas été notées à l'époque ; je ne les reconstitue pas après coup.
>
> **Sources.** Le projet de départ `maintai-starter-tp8` (dont la consigne envoyée au LLM et le squelette des fonctions), le plan du compte rendu, le corpus, les messages, les questions d'évaluation, les tests et les questions de compréhension sont fournis par le cours. L'implémentation des parties à compléter, le script `comparer_llm.py`, les mesures et leur analyse sont issus de mon propre travail.

## Objectifs

Ce TP ajoute à MaintAI deux briques d'intelligence artificielle générative, exécutées localement avec Ollama :

1. transformer le message libre d'un technicien en un incident structuré et validé ;
2. retrouver dans la documentation de maintenance les passages pertinents pour une question, première étape d'un système RAG (*Retrieval-Augmented Generation*).

La qualité de la recherche est ensuite mesurée pour choisir la taille des morceaux de texte.

---

## 1. Mise en place de l'environnement

Le travail a été réalisé sous Windows, avec PowerShell et Python 3.13.12, dans un environnement virtuel dédié :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd maintai-starter-tp8
python -m pip install -r requirements.txt
python -m pip install -e .
python -m maintai.dataset
python -m maintai.train
ollama pull qwen2.5:1.5b
```

Le modèle d'embedding `qwen3-embedding:0.6b` était déjà installé sur le poste. La configuration par défaut de `maintai/config.py` a été conservée : serveur Ollama sur `http://localhost:11434`, `qwen2.5:1.5b` pour la génération et `qwen3-embedding:0.6b` pour les embeddings.

Sortie de `ollama list` (Ollama 0.40.26) :

```text
NAME                     ID              SIZE      MODIFIED
qwen2.5:1.5b             65ec06548149    986 MB    7 days ago
embeddinggemma:latest    85462619ee72    621 MB    5 weeks ago
qwen3-vl:4b-instruct     84f7ed8042fa    3.3 GB    6 weeks ago
qwen3-vl:4b              a1b29c246319    3.3 GB    6 weeks ago
qwen2.5vl:3b             fb90415cde1e    3.2 GB    6 weeks ago
qwen3-embedding:0.6b     ac6da0dfba84    639 MB    7 weeks ago
```

Seuls `qwen2.5:1.5b` et `qwen3-embedding:0.6b` sont utilisés dans ce TP.

La sortie de `python -m pytest` avant implémentation n'a pas été conservée. Le cache de pytest indique que les 73 tests du projet ont été collectés et qu'aucun échec n'était enregistré à l'issue de la séance du 23 décembre. Lors de la vérification du 30 décembre, les 23 tests propres au TP8 réussissent et le contrôle de style passe :

```text
$ python -m ruff check maintai tests ui
All checks passed!
```

---

## 2. Sprint 1 : extraction et validation d'un incident avec un LLM

### 2.1 Implémentation

La classe `Incident` décrit le contrat attendu par l'application. Le symptôme est limité à six valeurs, l'urgence à l'intervalle [1, 3] et la température, facultative, à [−20, 150] °C. La fonction `extraire_incident` interroge le LLM et valide sa réponse. En cas d'échec, elle ajoute l'erreur de validation à la consigne et autorise une seconde tentative.

```python
class Incident(BaseModel):
    """Le formulaire que le LLM doit remplir."""

    machine: str

    symptome: Literal[
        "surchauffe",
        "vibration",
        "bruit",
        "fuite",
        "arret",
        "autre"
    ]

    urgence: int = Field(ge=1, le=3)

    temperature_c: float | None = Field(
        default=None,
        ge=-20,
        le=150
    )


def extraire_incident(message: str, llm: LLM) -> Incident:

    consigne = (
        "Extrais l'incident de ce message de technicien. "
        "Réponds uniquement en JSON "
        "avec les champs machine, symptome, "
        "urgence (1 à 3), temperature_c.\n\n"
        f"{message}"
    )

    for tentative in range(2):

        brut = llm(consigne)

        try:
            return Incident.model_validate_json(brut)

        except ValidationError as erreur:
            consigne += (
                f"\nRéponse invalide : {erreur}"
                "\nCorrige la réponse et renvoie uniquement le JSON."
            )

    raise ValueError(
        "Le LLM n'a pas produit de JSON valide"
    )
```

En service, le paramètre `llm` reçoit la fonction `ollama_incident`, fournie par le starter. Elle transmet `Incident.model_json_schema()` dans le champ `format` de l'API Ollama et fixe la température de génération à 0.

### 2.2 Tests unitaires

Extrait de la sortie de `python -m pytest tests/test_llm.py -v` :

```text
tests/test_llm.py::test_une_reponse_valide_donne_un_incident PASSED      [ 10%]
tests/test_llm.py::test_le_message_du_technicien_est_dans_la_consigne PASSED [ 20%]
tests/test_llm.py::test_une_reponse_invalide_est_renvoyee_une_fois_avec_l_erreur PASSED [ 30%]
tests/test_llm.py::test_deux_reponses_invalides_donnent_une_erreur_claire PASSED [ 40%]
tests/test_llm.py::test_le_formulaire_refuse_les_valeurs_hors_regles[symptome-chauffe beaucoup] PASSED [ 50%]
tests/test_llm.py::test_le_formulaire_refuse_les_valeurs_hors_regles[urgence-0] PASSED [ 60%]
tests/test_llm.py::test_le_formulaire_refuse_les_valeurs_hors_regles[temperature_c-500] PASSED [ 70%]
tests/test_llm.py::test_la_temperature_peut_manquer PASSED               [ 80%]
tests/test_llm.py::test_l_appel_a_ollama_impose_le_schema_et_une_temperature_nulle PASSED [ 90%]
tests/test_llm.py::test_l_adresse_d_ollama_vient_de_l_environnement PASSED [100%]

============================= 10 passed in 0.48s ==============================
```

### 2.3 Effet du schéma imposé

J'ai écrit un script `comparer_llm.py` qui envoie les cinq messages de `messages.txt` à `qwen2.5:1.5b`, avec la même consigne, d'abord sans schéma puis avec le schéma JSON. Chaque réponse est évaluée dès la première tentative.

| Mode | Réponses valides | Taux |
|---|---:|---:|
| Sans schéma | 0/5 | 0 % |
| Avec schéma | 5/5 | 100 % |

Exemple de réponse obtenue sans schéma pour le troisième message :

````text
Message : fuite d'huile sous le tour T1, la flaque grandit, j'ai arrêté la machine
Reponse : ```json
{
  "machine": "T1",
  "symptom": "fuite d'huile",
  "urgency": 2,
  "temperature_c": null
}
```
Validation : ECHEC
````

Sans contrainte, le modèle comprend globalement les messages, mais sa sortie est inexploitable par le programme. Les cinq réponses sont encadrées par des balises Markdown, les cinq symptômes sont du texte libre hors de la liste autorisée, et les noms de champs glissent vers l'anglais (`symptom` quatre fois, `urgency` trois fois). Retirer les balises ne suffirait donc pas. Le schéma imposé supprime ces trois défauts.

### 2.4 Extraction sur les cinq messages

Les commandes `python -m maintai.llm "<message>"` ont été lancées successivement. Pour chaque essai, le bloc ci-dessous réunit le message envoyé, la sortie de la commande et la durée mesurée, qui couvre l'exécution complète, démarrage de Python compris.

```text
la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin
{"machine": "la presse 3", "symptome": "vibration", "urgence": 3, "temperature_c": 85.0}
[13,81 s]

Compresseur C2 : bruit métallique au démarrage, rien d'urgent
{"machine": "Compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}
[7,41 s]

fuite d'huile sous le tour T1, la flaque grandit, j'ai arrêté la machine
{"machine": "T1", "symptome": "fuite", "urgence": 2, "temperature_c": null}
[7,37 s]

convoyeur 4 à l'arrêt complet, la ligne est bloquée
{"machine": "Convoyeur 4", "symptome": "arret", "urgence": 3, "temperature_c": null}
[7,64 s]

pompe P7 un peu chaude (62 degrés) mais tourne normalement
{"machine": "Pompe P7", "symptome": "autre", "urgence": 2, "temperature_c": 62.0}
[8,23 s]
```

Le premier appel est plus long, ce qui est cohérent avec le chargement du modèle en mémoire. Les suivants prennent entre 7 et 8,5 secondes environ.

### 2.5 Un incident valide mais faux

Le message « fuite d'huile sous le tour T1, la flaque grandit, j'ai arrêté la machine » produit une réponse acceptée par Pydantic, avec `urgence = 2`. Or le document `organisation_maintenance.md` du corpus précise qu'« une urgence 3 (machine arrêtée ou danger) déclenche un appel au technicien de poste ou d'astreinte ». La machine étant arrêtée, l'urgence attendue est 3 : en exploitation, cet incident ne déclencherait pas l'appel prévu.

Le cinquième message illustre l'erreur inverse. La pompe P7 est à 62 °C et « tourne normalement », soit dans la plage normale définie par `procedure_surchauffe.md` (jusqu'à 70 °C). Le modèle lui attribue pourtant la même urgence qu'au tour arrêté.

Deux autres limites apparaissent. Le champ `machine` n'est pas normalisé (« la presse 3 », « T1 », « Convoyeur 4 »), et un symptôme unique oblige à écarter l'un des deux signaux du premier message.

Pydantic garantit donc la forme des données, sans contrôler leur justesse métier. La consigne fournie par le starter, que j'ai conservée, indique seulement « urgence (1 à 3) ». Définir chaque niveau dans la consigne, ajouter quelques exemples et rapprocher le nom de machine d'un référentiel seraient les premières améliorations à apporter.

---

## 3. Sprint 2 : recherche sémantique avec le RAG

### 3.1 Principe

Le corpus compte 17 documents Markdown pour 2 367 mots. Chaque document est découpé en morceaux, et chaque morceau est représenté par un vecteur de 1 024 dimensions calculé par `qwen3-embedding:0.6b`. Les vecteurs sont normalisés puis enregistrés dans `index/`. Au moment d'une question, seul son vecteur est calculé ; le produit scalaire avec l'index donne directement la similarité cosinus.

Ce TP se limite à l'étape de recherche. La génération d'une réponse à partir des passages retrouvés n'en fait pas partie.

### 3.2 Implémentation

```python
def decouper(
    texte: str,
    taille: int = 60,
    chevauchement: int = 15
) -> list[str]:

    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")

    mots = texte.split()
    morceaux = []
    pas = taille - chevauchement

    for debut in range(0, len(mots), pas):

        fin = debut + taille
        morceaux.append(" ".join(mots[debut:fin]))

        if fin >= len(mots):
            break

    return morceaux


def chercher(
    question: str,
    index: Index,
    embed: Embedder,
    k: int = 3
) -> list[dict]:

    vecteur_question = normaliser(
        embed([question])
    )[0]

    scores = index.vecteurs @ vecteur_question

    indices = np.argsort(scores)[::-1][:k]

    resultats = []

    for i in indices:
        resultats.append({
            "source": index.morceaux[i]["source"],
            "texte": index.morceaux[i]["texte"],
            "score": round(float(scores[i]), 3)
        })

    return resultats
```

Dans `decouper`, la fenêtre avance de `taille - chevauchement` mots. Le contrôle initial empêche un pas nul ou négatif, et l'arrêt dès la fin du texte évite de produire un dernier morceau entièrement contenu dans le précédent. Dans `chercher`, le calcul vectorisé `index.vecteurs @ vecteur_question` évalue tous les morceaux en une seule opération.

Les 13 tests de `tests/test_rag.py`, exécutés avec un faux modèle d'embedding, réussissent.

### 3.3 Exemple de recherche

Sur l'index de 150 mots construit le 23 décembre :

```text
$ python -m maintai.rag.index --question "Que faire si la vibration dépasse 15 mm/s ?"
0.733  procedure_vibration.md           # Procédure : vibration anormale Cette procédure s'applique à toutes l...
0.531  procedure_vibration.md           jeu, température du palier. 5. Vérifier l'alignement de l'accouplement...
0.487  procedure_surchauffe.md          # Procédure : température excessive La température est relevée sur le ...
```

Les deux morceaux de la procédure concernée arrivent en tête, avec un écart net pour celui qui contient le seuil de 15 mm/s.

---

## 4. Évaluation de la recherche avec hit@1 et hit@3

### 4.1 Protocole

Le jeu `rag_eval/questions.jsonl` contient 15 questions, chacune associée à un document source et à une expression attendue. `hit@k` est la proportion de questions pour lesquelles au moins un des *k* premiers morceaux provient de la bonne source **et** contient cette expression.

J'ai comparé les deux tailles demandées par le sujet, avec un même taux de chevauchement de 20 % : 30 mots avec 6 mots de chevauchement, puis 150 mots avec 30. La configuration par défaut (60/15) n'a servi qu'à un essai exploratoire le 23 décembre et n'a pas été évaluée.

### 4.2 Sorties d'exécution

Pour préserver l'index d'origine, les index de vérification ont été écrits dans un dossier séparé au moyen de la variable `MAINTAI_INDEX_DIR`. Son chemin est abrégé ci-dessous.

```text
$ python -m maintai.rag.index --taille 30 --chevauchement 6
103 morceaux de 30 mots (chevauchement 6), vecteurs de 1024 nombres, 53 s -> [dossier de vérification]

$ python -m maintai.rag.evaluate -k 1
hit@1 = 0.60 (9/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : La bande transporteuse ne bouge plus, que vérifier en premier ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Quelle pression doit-on avoir aux prises d'air de l'atelier ?

$ python -m maintai.rag.evaluate -k 3
hit@3 = 0.67 (10/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Quelle pression doit-on avoir aux prises d'air de l'atelier ?

$ python -m maintai.rag.index --taille 150 --chevauchement 30
22 morceaux de 150 mots (chevauchement 30), vecteurs de 1024 nombres, 43 s -> [dossier de vérification]

$ python -m maintai.rag.evaluate -k 1
hit@1 = 0.67 (10/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ?
  ratée : Que se passe-t-il si la pompe tourne sans eau ?
  ratée : Où faut-il jeter les chiffons pleins d'huile ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?

$ python -m maintai.rag.evaluate -k 3
hit@3 = 0.87 (13/15 questions)
  ratée : Où faut-il jeter les chiffons pleins d'huile ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?
```

### 4.3 Synthèse

| Taille, chevauchement | Morceaux | Durée de l'index (s) | hit@1 | hit@3 |
|---|---:|---:|---:|---:|
| 30 mots, 6 mots | 103 | 53 | 0,60 (9/15) | 0,67 (10/15) |
| 150 mots, 30 mots | 22 | 43 | **0,67 (10/15)** | **0,87 (13/15)** |

Ces scores reproduisent ceux de mon ADR du 23 décembre (60 % et 66,67 %, puis 66,67 % et 86,67 %). L'index conservé depuis cette date donne exactement les mêmes résultats et les mêmes questions ratées que l'index 150/30 reconstruit. Son indexation avait alors duré 46 s.

Les morceaux de 150 mots l'emportent sur les deux métriques. L'écart est faible à `hit@1` (une question) et plus marqué à `hit@3` (trois questions, soit 20 points). Passer de k = 1 à k = 3 récupère trois questions avec les morceaux longs, contre une seule avec les morceaux courts.

### 4.4 Détail par question

Rang du premier passage correct, calculé sur les mêmes index :

| Question | 30 / 6 | 150 / 30 |
|---|---:|---:|
| Que faire si la vibration dépasse 15 mm/s ? | 1 | 1 |
| Le moteur de la presse est brûlant, faut-il l'arrêter ? | 11 | 2 |
| Tous les combien faut-il vidanger l'huile de la presse hydraulique ? | 7 | 1 |
| Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ? | 1 | 2 |
| La bande transporteuse ne bouge plus, que vérifier en premier ? | 2 | 1 |
| Que se passe-t-il si la pompe tourne sans eau ? | 1 | 2 |
| Il y a une flaque d'huile sous le tour, que faire ? | 1 | 1 |
| Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ? | 4 | 1 |
| Peut-on mélanger deux graisses différentes ? | 1 | 1 |
| Pourquoi la presse 3 est-elle tombée en panne en 2024 ? | 6 | 1 |
| Où faut-il jeter les chiffons pleins d'huile ? | 1 | 4 |
| Quelle pression doit-on avoir aux prises d'air de l'atelier ? | 5 | 1 |
| Combien de temps faut-il pour recharger un chariot élévateur ? | 1 | 1 |
| Quand a-t-on changé la courroie du compresseur C1 ? | 1 | 4 |
| Quelle intervention a été faite sur la pompe P4 ? | 1 | 1 |

À `hit@3`, aucune question n'est ratée par les deux configurations. Les morceaux longs corrigent cinq échecs et en introduisent deux, tous deux situés dans les documents les plus longs et les plus hétérogènes du corpus.

### 4.5 Analyse des questions ratées

**Avec 30 mots : « Pourquoi la presse 3 est-elle tombée en panne en 2024 ? »**

```text
0.703  rapport_incident_2024_03.md      # Rapport d'incident : presse 3, mars 2024 ## Faits Le 12 mars, la pre...
0.517  registre_maintenance_2025.md     - 19 mars : presse 3, remplacement d'un flexible hydraulique qui suint...
0.447  rapport_incident_2025_01.md      d'emballage a été bloquée pendant quarante minutes. ## Cause Un carton...
```

La recherche identifie bien le bon rapport, mais en renvoie l'introduction. La cause attendue se trouve plus loin : « pompe hydraulique était détruit, faute de graissage depuis plus de six mois. […] ». Ce morceau ne mentionne ni la presse 3 ni l'année 2024 ; il n'obtient que 0,434 et se classe 6e. Le découpage a séparé les termes de la question de la réponse. Avec 150 mots, le rapport entier (113 mots) forme un seul morceau, classé premier.

**Avec 150 mots : « Quand a-t-on changé la courroie du compresseur C1 ? »**

```text
0.572  registre_maintenance_2025.md     d'entraînement, détendue et fissurée ; bruit au démarrage disparu. - 2...
0.549  rapport_incident_2024_07.md      # Rapport d'incident : compresseur C2, juillet 2024 ## Faits Pendant l...
0.542  notice_compresseur.md            # Notice : compresseur à vis CV-37 (compresseurs C1 et C2) ## Descript...
```

Ici encore, le bon document est en tête. L'entrée « 14 avril : compresseur C1, remplacement de la courroie d'entraînement, détendue et fissurée » est cependant coupée par la frontière du chevauchement : le morceau classé premier n'en garde que la fin. Le morceau qui contient la date (0,502, 4e rang) regroupe, en tout ou en partie, neuf interventions sur des machines différentes, ce qui dilue l'information recherchée. Les deux résultats suivants traitent de compresseurs sans répondre à la question. Avec 30 mots, l'entrée figure dans un passage plus ciblé, qui arrive en première position (0,660).

---

## 5. Décision d'architecture : ADR 007

La décision est détaillée dans [`docs/adr/007-taille-des-morceaux.md`](docs/adr/007-taille-des-morceaux.md). Je retiens **des morceaux de 150 mots avec un chevauchement de 30 mots**.

Le critère déterminant est `hit@3`, puisque la recherche doit fournir plusieurs passages à un LLM : 13 questions sur 15 sont couvertes, contre 10 sur 15. Cette configuration réduit aussi l'index de 103 à 22 vecteurs. Elle convient à ce corpus, dont 14 documents sur 17 tiennent dans un seul morceau de 150 mots.

Les valeurs par défaut du code restent 60 et 15. L'index doit donc être construit explicitement avec `--taille 150 --chevauchement 30`.

---

## 6. Questions de compréhension

**1. Pourquoi `extraire_incident` reçoit-elle le LLM en paramètre ? Que se passerait-il dans la CI de GitHub sinon ?**

C'est une injection de dépendance. Pour `extraire_incident`, un LLM est simplement une fonction `str -> str`. En production, on lui passe `ollama_incident` ; dans les tests, un `faux_llm` qui renvoie des réponses fixées à l'avance et mémorise les consignes reçues. Les tests deviennent rapides (dix tests en moins d'une seconde), déterministes, et permettent de provoquer à volonté des cas rares comme deux réponses invalides successives.

Si la fonction appelait directement Ollama, les tests de la CI échoueraient, car aucun serveur n'écoute sur le port 11434 du runner GitHub Actions. Il faudrait installer Ollama et télécharger près d'un gigaoctet de modèle à chaque exécution, ce qui ralentirait le pipeline et rendrait les résultats dépendants du comportement du modèle.

**2. Le test `test_une_reponse_invalide_est_renvoyee_une_fois_avec_l_erreur` passe. Prouve-t-il que le vrai modèle corrige ses erreurs ?**

Non. Le faux LLM est programmé pour renvoyer une réponse invalide (`urgence = 7`) puis une réponse valide, quel que soit le contenu de la seconde consigne. Le test vérifie uniquement le comportement de mon code : un deuxième appel a lieu, la consigne contient « Réponse invalide » et la seconde réponse est utilisée.

Pour le vérifier sur le vrai modèle, j'ai appelé `extraire_incident` avec `ollama` sans schéma sur les cinq messages. Aucune des cinq secondes tentatives n'a abouti. Deux réponses étaient strictement identiques à la première et les cinq conservaient les balises Markdown. Dans un cas, le modèle a corrigé `urgency` en `urgence` tout en gardant `symptom`. Comme l'erreur levée porte sur la syntaxe JSON, le message renvoyé ne signale d'ailleurs pas les champs incorrects. Sur cet échantillon, c'est le schéma imposé qui assure la validité.

**3. Pourquoi faut-il le même modèle d'embedding pour l'index et pour les questions ?**

Chaque modèle apprend son propre espace vectoriel. La similarité cosinus n'a de sens qu'entre des vecteurs produits dans le même espace. Avec un autre modèle, deux situations se présentent : les dimensions diffèrent et le produit matriciel échoue, ou elles coïncident et le calcul renvoie des scores dépourvus de sens, sans erreur visible. Ce second cas est le plus dangereux.

Dans mon projet, `index/` ne mémorise pas le modèle utilisé. Changer `MAINTAI_EMBED_MODEL` sans reconstruire l'index exposerait à ce risque. Enregistrer le nom et la version du modèle avec l'index, puis les contrôler au chargement, serait une protection utile.

**4. Un score de 0,40 entre une question et un morceau : est-ce une bonne correspondance ?**

On ne peut pas le dire à partir de ce seul nombre. La similarité cosinus mesure une proximité dans l'espace du modèle ; ce n'est pas une probabilité de pertinence. Son échelle varie selon le modèle, la longueur des textes et la formulation de la question.

Mes mesures le confirment. Avec 150 mots, le bon passage sur le mélange des graisses est classé premier avec seulement 0,415, alors qu'un passage incorrect sur la courroie de C1 obtient 0,572. Avec 30 mots, le score de 0,703 de la question sur la presse 3 correspond à un échec. Il faut donc juger la recherche sur un jeu annoté, avec `hit@k`, et calibrer empiriquement tout seuil de rejet.

---

## 7. Gestion des livrables avec Git

- **Dépôt :** [Soumia191/comptage-vehicules-yolo](https://github.com/Soumia191/comptage-vehicules-yolo)
- **Branche :** `tp8-amal-dalouch`, créée à partir de la dernière version de `main`
- **Dossier :** `TP8-Amal-Dalouch`
- **Chemin GitHub :** `TP/TP8/TP8-Amal-Dalouch/`
- **Fichiers :** `COMPTE_RENDU.md` et `docs/adr/007-taille-des-morceaux.md`
- **Commit :** `docs(tp8): livrables Amal Dalouch`
- **Pull request :** « TP8 - Amal Dalouch », de `tp8-amal-dalouch` vers `main` ([voir la pull request](https://github.com/Soumia191/comptage-vehicules-yolo/pulls?q=is%3Apr+head%3Atp8-amal-dalouch))

```powershell
git fetch origin
git merge --ff-only origin/main
git switch -c tp8-amal-dalouch
git add TP/TP8/TP8-Amal-Dalouch/
git commit -m "docs(tp8): livrables Amal Dalouch"
git push -u origin tp8-amal-dalouch
```

Ce rendu remplace mon premier dépôt du 23 décembre, non fusionné, dans lequel le compte rendu était resté vierge.

Seuls les documents sont versionnés. L'environnement virtuel, les caches, l'index vectoriel et les modèles Ollama restent sur le poste. Les workflows GitHub Actions du dépôt testent d'autres dossiers (un projet du TP7 et `Projet`) : leur résultat ne renseigne pas sur le code de ce TP, qui a été vérifié localement.

---

## 8. Conclusion

Ce TP m'a permis d'intégrer un LLM local dans MaintAI et de construire la partie recherche d'un système RAG.

Pour l'extraction d'incidents, imposer un schéma JSON fait passer le taux de réponses valides de 0/5 à 5/5, alors que la simple relance avec le message d'erreur n'en corrige aucune. La conformité au schéma ne garantit toutefois pas la pertinence : avec une consigne qui n'explicite pas les règles métier, l'urgence attribuée à une machine arrêtée a été sous-évaluée.

Pour la recherche sémantique, les morceaux de 150 mots avec 30 mots de chevauchement donnent les meilleurs résultats (`hit@1` = 0,67 et `hit@3` = 0,87). L'examen des erreurs suggère que la bonne taille dépend de la nature des documents : sur ce corpus, le contexte aide souvent dans une notice ou un rapport, et peut nuire dans un registre ou un manuel composé d'entrées indépendantes.

Ces conclusions reposent sur 5 messages et 15 questions. Pour aller plus loin, je préciserais les niveaux d'urgence dans la consigne, je testerais un découpage fondé sur la structure des documents et j'élargirais le jeu d'évaluation en séparant les questions de réglage de celles de validation.

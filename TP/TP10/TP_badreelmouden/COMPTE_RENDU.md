# Compte rendu · TP10 : MaintAI 1.0, mesuré, expliqué, documenté

**Groupe :** …  ·  **Membres :** …  ·  **Date :** 30/12/2026

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP10.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).
> Quand une partie demande une **prédiction**, écrivez-la **avant** d'exécuter, et ne la corrigez pas ensuite.

---

## 1. Mise en place (dans `TP/TP10`)

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
27 failed, 106 passed, 4 warnings in 11.84s
```

## 2. Sprint 1 : mesurer, puis choisir le seuil par le coût

**Prédiction.** Avec une panne ratée à 10 000 DH et une fausse alerte à 1 500 DH, le seuil le moins cher sera-t-il plus haut ou plus bas que 0,3 ? Pourquoi ?

Plus bas. Une panne ratée coûte presque 7 fois plus qu'une fausse alerte. On a donc intérêt à alerter plus souvent, même si on se trompe plus, et pour avoir plus d'alertes il faut baisser le seuil.

Vos fonctions `matrice_confusion`, `metriques`, `cout`, `meilleur_seuil` et `seuil_theorique` :

```python
def matrice_confusion(y_vrai, proba, seuil: float) -> dict:
    """Les quatre cases : vrais positifs, faux positifs, faux négatifs, vrais négatifs."""
    m = {"vp": 0, "fp": 0, "fn": 0, "vn": 0}
    for y, p in zip(y_vrai, proba):
        alerte = p >= seuil
        if alerte and y == 1:
            m["vp"] += 1
        elif alerte:
            m["fp"] += 1
        elif y == 1:
            m["fn"] += 1
        else:
            m["vn"] += 1
    return m


def metriques(m: dict) -> dict:
    """Rappel, précision et F1 à partir de la matrice ; 0 quand la division est impossible."""
    pannes = m["vp"] + m["fn"]
    alertes = m["vp"] + m["fp"]
    rappel = m["vp"] / pannes if pannes else 0.0
    precision = m["vp"] / alertes if alertes else 0.0
    somme = rappel + precision
    f1 = 2 * rappel * precision / somme if somme else 0.0
    return {"rappel": round(rappel, 3), "precision": round(precision, 3), "f1": round(f1, 3)}


def cout(m: dict, cout_panne: float, cout_alerte: float) -> float:
    """Une panne ratée coûte cout_panne ; une fausse alerte coûte cout_alerte."""
    return m["fn"] * cout_panne + m["fp"] * cout_alerte


def meilleur_seuil(lignes: list[dict]) -> dict:
    """Le seuil de plus faible coût ; à coût égal, le plus haut (moins d'alertes)."""
    return min(lignes, key=lambda ligne: (ligne["cout"], -ligne["seuil"]))


def seuil_theorique(cout_panne: float, cout_alerte: float) -> float:
    """Le seuil qui minimise le coût si les probabilités du modèle sont justes (bien calibrées)."""
    # p × cout_panne > (1 - p) × cout_alerte  <=>  p > cout_alerte / (cout_alerte + cout_panne)
    return cout_alerte / (cout_alerte + cout_panne)
```

Sortie de `python -m maintai.evaluation` :

```
 seuil   VP   FP   FN   VN  rappel précision     F1   coût (DH)
  0.05  132  229    4  635   0.971     0.366  0.531     383,500
  0.10  125  163   11  701   0.919     0.434  0.590     354,500
  0.15  119  119   17  745   0.875     0.500  0.636     348,500  <- le moins cher
  0.20  114   96   22  768   0.838     0.543  0.659     364,000
  0.25  108   78   28  786   0.794     0.581  0.671     397,000
  0.30  102   62   34  802   0.750     0.622  0.680     433,000
  0.35   98   53   38  811   0.721     0.649  0.683     459,500
  0.40   93   47   43  817   0.684     0.664  0.674     500,500
  0.45   87   37   49  827   0.640     0.702  0.669     545,500
  0.50   78   28   58  836   0.574     0.736  0.645     622,000
  0.55   72   22   64  842   0.529     0.766  0.626     673,000
  0.60   65   18   71  846   0.478     0.783  0.594     737,000
  0.65   62   15   74  849   0.456     0.805  0.582     762,500
  0.70   55   10   81  854   0.404     0.846  0.547     825,000
  0.75   49    5   87  859   0.360     0.907  0.516     877,500
  0.80   37    4   99  860   0.272     0.902  0.418     996,000
  0.85   33    2  103  862   0.243     0.943  0.386   1,033,000
  0.90   22    1  114  863   0.162     0.957  0.277   1,141,500
  0.95   13    0  123  864   0.096     1.000  0.174   1,230,000
Seuil théorique : 0.130 ; seuil mesuré le moins cher : 0.15
Pour l'adopter : python -m maintai.train --threshold 0.15
```

| | Seuil 0,3 (avant) | Meilleur F1 | Le moins cher |
|---|---|---|---|
| seuil | 0,30 | 0,35 | 0,15 |
| rappel / précision | 0,750 / 0,622 | 0,721 / 0,649 | 0,875 / 0,500 |
| coût pour 1 000 relevés (DH) | 433 000 | 459 500 | 348 500 |

Pourquoi le seuil du meilleur F1 n'est-il pas le moins cher ?

Le F1 ne connaît pas les prix : pour lui, une panne ratée et une fausse alerte comptent pareil. Au seuil 0,35, on a 53 fausses alertes mais 38 pannes ratées, soit 380 000 DH rien que pour les pannes. Au seuil 0,15, on a 66 fausses alertes de plus (+99 000 DH) mais 21 pannes ratées de moins (−210 000 DH) : on gagne 111 000 DH.

## 3. Sprint 2 : expliquer le modèle

Sortie de `python -m maintai.explain` :

```
Coefficients (effet d'un écart-type sur le logit) : {'temperature_c': 1.37, 'vibration_mm_s': 2.164, 'load_pct': 1.248, 'runtime_hours': 0.718}
Importance par permutation (baisse de l'average precision) : {'temperature_c': 0.171, 'vibration_mm_s': 0.519, 'load_pct': 0.162, 'runtime_hours': 0.055}
Relevé : {'temperature_c': 72.5, 'vibration_mm_s': 6.1, 'load_pct': 85.0, 'runtime_hours': 15000}
  base (relevé moyen) : -3.728
  vibration_mm_s   +3.125
  temperature_c    +1.733
  load_pct         +1.313
  runtime_hours    +0.619
  logit = +3.062  ->  probabilité 0.9553
  le modèle donne : 0.9553
```

L'ordre des variables (coefficients, puis permutation) est-il le même ? Est-il celui que vous attendiez en lisant `maintai/dataset.py` ?

**Prédiction :** vibration, température, charge, heures. Il ne faut pas comparer directement les coefficients de la règle, car les unités sont différentes. On multiplie chacun par l'écart-type de sa variable :

| Variable | Règle × écart-type | Effet |
|---|---|---|
| vibration | 0,6 × 2,12 | 1,27 |
| température | 0,08 × 10 | 0,80 |
| charge | 0,03 × 23,1 | 0,69 |
| heures | 0,00008 × 5 774 | 0,46 |

**Résultat :** l'ordre est le même avec les coefficients et avec la permutation, et c'est celui attendu. La température et la charge sont très proches dans les deux cas (1,370 et 1,248 ; 0,171 et 0,162).

Vos fonctions `importance_globale`, `contributions` et la route `/v1/explain` :

```python
def importance_globale(model) -> dict:
    """Le coefficient de chaque variable standardisée : l'effet d'un écart-type sur le logit."""
    coefs = model.named_steps["clf"].coef_[0]
    return {f: round(float(c), 3) for f, c in zip(FEATURES, coefs)}


def contributions(model, releve: dict) -> dict:
    """Valeurs SHAP exactes d'un relevé, sur l'échelle du logit."""
    clf = model.named_steps["clf"]
    z = model.named_steps["scale"].transform(pd.DataFrame([releve])[FEATURES])[0]
    contrib = {f: float(c * v) for f, c, v in zip(FEATURES, clf.coef_[0], z)}
    base = float(clf.intercept_[0])
    logit = base + sum(contrib.values())      # on arrondit seulement à la fin
    triees = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return {
        "base": round(base, 3),
        "contributions": {f: round(v, 3) for f, v in triees},
        "logit": round(logit, 3),
        "probabilite": round(1 / (1 + math.exp(-logit)), 4),
    }


# maintai/api/main.py
@router.post("/explain", response_model=ExplicationOut)
def explain(reading: SensorReading) -> ExplicationOut:
    """TP10 : la probabilité, et ce que chaque variable y a contribué."""
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez python -m maintai.train puis redémarrez l'API",
        )
    return ExplicationOut(**contributions(predictor.model, reading.model_dump()))
```

Un relevé de votre choix envoyé à `/v1/explain` (dans `/docs`), et ce que vous diriez au chef d'équipe en une phrase :

```
Relevé envoyé :
{"temperature_c": 58, "vibration_mm_s": 5.2, "load_pct": 70, "runtime_hours": 12000}

Réponse de /v1/explain :
{"probabilite": 0.2672, "base": -3.728,
 "contributions": {"vibration_mm_s": 2.214, "load_pct": 0.514, "temperature_c": -0.255, "runtime_hours": 0.246}}
```

Au chef d'équipe : « Cette machine est signalée surtout à cause de sa vibration (5,2 mm/s), alors que sa température est normale : le risque estimé est de 27 %, allez vérifier la vibration en premier. »

Avec l'ancien seuil 0,30, cette machine n'aurait pas été signalée.

## 4. Sprint 3 : tester le comportement, documenter, livrer

Vos tests de `tests/test_comportement.py` :

```python
@pytest.mark.parametrize("variable", FEATURES)
def test_plus_d_usure_ne_fait_jamais_baisser_le_risque(model, variable):
    # Une seule variable change ; les trois autres restent à leur valeur normale
    plus_use = {**NORMAL, variable: NORMAL[variable] + HAUSSES[variable]}
    assert proba(model, plus_use) > proba(model, NORMAL)


def test_l_ordre_des_champs_ne_change_rien(model):
    inverse = dict(reversed(list(NORMAL.items())))
    assert list(inverse) != list(NORMAL)
    assert proba(model, inverse) == pytest.approx(proba(model, NORMAL))


def test_une_machine_tres_usee_declenche_une_alerte(model):
    usee = {"temperature_c": 85.0, "vibration_mm_s": 9.0, "load_pct": 95.0, "runtime_hours": 19000}
    assert proba(model, usee) >= get_settings().threshold
```

Classez les fichiers de `tests/` par niveau (un fichier peut apparaître deux fois) :

| Niveau | Fichiers |
|---|---|
| données (colonnes attendues, fichier refusé, découpage stratifié) | `test_data`, `test_monitoring` |
| modèle (meilleur que la baseline, qualité minimale, direction, invariance, explications) | `test_train`, `test_tracking`, `test_evaluation`, `test_explain`, `test_comportement` |
| API (une requête HTTP, son code et sa réponse : 200, 401, 403, 422, 503) | `test_api`, `test_security`, `test_assistant_api`, `test_explain_api` |
| client et interface (le client Python, l'application Streamlit) | `test_client`, `test_ui`, `test_cli` |
| RAG et LLM (recherche, réponses citées, injections, avec un faux LLM) | `test_rag`, `test_answer`, `test_llm`, `test_securite_rag` |
| livraison (paquet, Docker, CI, fiche du modèle) | `test_package`, `test_docker`, `test_ci`, `test_model_card` |

La fiche `docs/model_card.md` est remplie (`tests/test_model_card.py` passe) : oui.

Dernière ligne de `python -m pytest` : `133 passed`.

Le tag `v1.0.0` et l'image publiée sur `ghcr.io` (lien) :

(à compléter après la publication)

## 5. Décision : l'ADR 009 « le seuil par le coût »

Copiez `docs/adr/000-modele.md` en `docs/adr/009-seuil-par-le-cout.md`. Les coûts retenus, le seuil choisi, ce qu'il coûte et ce qu'il change pour l'atelier (nombre d'alertes, pannes encore ratées).

Voir `docs/adr/009-seuil-par-le-cout.md`.

- Coûts retenus : 10 000 DH pour une panne ratée, 1 500 DH pour une fausse alerte.
- Seuil choisi : 0,15, au lieu de 0,30. Seuil théorique : 0,13.
- Coût : 348 500 DH pour 1 000 relevés au lieu de 433 000, soit 84 500 DH de moins.
- Pour l'atelier : 238 alertes au lieu de 164, dont 119 fausses, et 17 pannes ratées au lieu de 34.

## 6. Questions de compréhension

1. Le modèle a une exactitude de 0,864, exactement comme la méthode qui ne prédit jamais de panne. Est-il inutile ?

   Non. L'exactitude trompe parce que les pannes sont rares (13,6 %). « Jamais de panne » rate les 136 pannes et coûte 1 360 000 DH. Au seuil 0,15, le modèle en trouve 119 et coûte 348 500 DH. Il a la même exactitude parce que ses 119 fausses alertes compensent les 119 pannes trouvées.
2. Un collègue propose le seuil 0,5 « parce que c'est le milieu ». Que lui répondez-vous, chiffres à l'appui ?

   0,5 serait le bon seuil si les deux erreurs coûtaient pareil. Ici, à 0,5, on rate 58 pannes sur 136 et le coût est de 622 000 DH, contre 17 pannes ratées et 348 500 DH à 0,15. Son choix coûte 273 500 DH de plus.
3. Pour ce modèle, base + contributions = logit. Pourquoi ce calcul exact ne marcherait-il pas tel quel pour une forêt aléatoire ?

   La régression logistique additionne : chaque variable a un seul coefficient, donc sa contribution ne dépend pas des autres. Une forêt fait la moyenne de beaucoup d'arbres. Elle n'a ni coefficient ni intercept, et l'effet d'une variable dépend des autres (par exemple, la température ne joue que si la vibration est déjà forte). Il faut une autre méthode pour calculer les valeurs SHAP, comme TreeSHAP.
4. Un test de comportement échoue après un nouvel entraînement, alors que tous les tests unitaires passent. Que s'est-il probablement passé ?

   Le code n'a pas changé de comportement, c'est le modèle appris qui est différent. Le plus probable est un problème de données : une colonne inversée, une mauvaise unité, des étiquettes fausses ou trop peu de pannes. Il faut regarder les données avant de livrer ce modèle.

## 7. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?), tag :

- Branche : `tp10`
- Commits : (à compléter)
- Pull request : (lien à compléter)
- CI : (à compléter)
- Tag : `v1.0.0` (à créer après la fusion)

## 8. Ce qui reste flou

(à compléter)

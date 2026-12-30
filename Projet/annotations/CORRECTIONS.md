# Corrections de la vérité terrain

Toute modification d'une vérité terrain après coup doit être justifiée ici, avec la preuve visuelle,
et revérifiée par un second annotateur (risque de biais : on ne corrige jamais une annotation pour
« faire passer » le système).

## demo_carrefour_feu — infraction au feu rouge : 16,50 s → 18,20 s (19/12/2026)

- **Constat** : image par image (`docs/img/verif_feu_rouge_demo_carrefour.jpg`, ligne d'arrêt en rouge),
  le SUV blanc devant le pick-up est **arrêté avant la ligne d'arrêt de 12 s à ≈ 17,9 s**. Il franchit la
  ligne **entre ≈ 18,0 s et 18,4 s**, masqué par le pick-up puis par un piéton qui traverse (feu
  véhicules rouge). À 16,5 s, aucun véhicule ne franchit la ligne d'arrêt dans le sens interdit.
- **Correction** : horodatage de l'infraction porté à **18,20 s** (milieu de l'intervalle observé).
  Avec la tolérance de ±1 s de l'évaluation, l'ancienne valeur comptait comme une alerte manquée.
- **Indépendance** : l'instant du franchissement a été relevé sur les images **avant** de connaître la
  sortie du nouveau détecteur d'occultation (qui place l'alerte à 18,10 s avec YOLO26n).
- **À faire** : un membre de l'équipe revoit le passage (16–19 s) et confirme ou corrige.

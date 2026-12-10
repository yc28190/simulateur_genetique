# Consignes pour Claude Code

* **Langue** : l'utilisateur écrit en français ; répondre en français. Docstrings, commentaires et
  documentation en français ; identifiants en anglais.
* **Avant toute chose, lire `docs/reprise.md`** : état du projet, décisions de l'utilisateur, résultats des
  essais, mesures de coût et tâches restantes (§ 9, par ordre de priorité).
* **Principes** : pas de raccourci inspiré de la Terre (un passage bloqué se règle par un mécanisme réel, pas
  par une règle ad hoc) ; **la justesse du calcul passe avant le temps de calcul** ; objectif de 24 à 48 h de
  calcul pour une planète entière en préréglage `complet`.
* **Documentation** : chaque changement de modèle se reporte dans `docs/modeles_physiques.md` (équations,
  références, limites en section 18) ; mettre à jour `docs/reprise.md` quand l'état du travail change.
* **Tests** : `python -m pytest -q` (tout) ; `python -m pytest -q tests/test_popgen.py` (génétique des
  populations, rapide). Ajouter des tests pour chaque mécanisme nouveau.
* **Calculs longs** : un cœur par processus (`OMP_NUM_THREADS=1`) ; outils d'expérience dans `outils/`
  (voir `outils/README.md`) ; sorties dans `sorties/` (ignoré par git).
* **Commits** : messages en français, descriptifs ; ne pas y mettre d'identifiant de modèle.
* Sujets mis de côté par l'utilisateur : organes au-delà du modèle actuel (épinglé) ; biochimies non
  carbonées (reportées).

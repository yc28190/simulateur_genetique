# Outils d'expérience

À lancer depuis la racine du dépôt. Chaque calcul utilise un cœur ; les sorties vont dans `sorties/`
(ignoré par git).

| outil | rôle |
|---|---|
| `python -m outils.essai_cols --graine 5 --mode B` | une planète dans le monde d'essai à environnement fixe (`monde_test.py`), 1 Ga par défaut ; `--etat` garde l'état et le génome de chaque lignée |
| `outils/lancer_essais.sh B 500 sorties/essais 2 3 4 5 6 7` | plusieurs planètes en parallèle (un cœur chacune ; `ETAT=1` pour `--etat`, `PARALLELE=n` pour limiter) |
| `python -m outils.resume_essais sorties/essais` | tableau récapitulatif (photosynthèse oxygénique, multicellularité, adhésine, organes, cols) |
| `python -m outils.lignee sorties/essais/B5.pkl` | évolution d'une lignée qui porte un organe, de la première cellule à ses descendants : figure et récit |
| `python -m outils.diag_organes sorties/essais/B5.pkl` | avantage sélectif qu'aurait chaque organe pour les lignées pluricellulaires et prédatrices |
| `outils/lancer_par_tranches.sh sorties/terre_100 20 --seed 100 --preset rapide` | une planète par tranches de 20 min avec sauvegarde de l'état : après un redémarrage de la machine, relancer la même commande reprend à la dernière tranche |
| `python -m outils.banc_cout --graine 2` | coût d'un pas stable de la biosphère seule (réglages `complet`) |
| `python -m outils.cout_complet lancer --seed 1 --minutes 900` puis `analyser` | temps de calcul d'une vraie planète `complet`, par tranche de temps simulé, et extrapolation |

Le monde d'essai : grille 32 × 64, océan tempéré (300 K), quelques terres, 60 sources hydrothermales, sans
géologie ni climat variables. Mode `A` sans oxygène ; mode `B` avec 21 % d'O2 imposés après 300 Ma. Toutes
les planètes voient le même environnement : seules leur biochimie (tirée de la graine) et le hasard de
l'évolution diffèrent.

Les résultats des essais de décembre 2026 sont dans `docs/essais_cols/` et commentés dans `docs/reprise.md`.

Durées indicatives sur un cœur à 2,3 GHz (4 calculs simultanés) : un essai de 1 Ga, 17 à 35 min ; 200 pas du
banc de coût, 20 à 35 min.

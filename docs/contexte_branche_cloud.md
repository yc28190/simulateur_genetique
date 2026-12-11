# Contexte des échanges sur la branche `cloud`

Ce fichier transmet à une session de travail sur une autre branche le contexte des échanges menés sur la
branche `cloud`, du 10 au 11 décembre 2026. Il contient :

* les demandes de l'utilisateur, dans ses mots ;
* les décisions prises ;
* ce qui a été construit, ce qui a été mesuré, et ce qui reste ouvert.

Il complète `docs/reprise.md`, qui reste la note de référence du projet : son § 5, points 9 à 19, résume le
même travail plus brièvement. `CLAUDE.md` demande de lire `docs/reprise.md` en premier.

## 1. Récupérer ce travail sur l'autre branche

`cloud` part du commit `913f1f3` (« Lignées à organe : figure et récit pour les planètes B5 et B2… »), le
dernier commit de `claude/jolly-shannon-vu5xq7`. Le 11 décembre, cette branche n'avait, sur GitHub, aucun
commit après `913f1f3` : `cloud` s'y intègre donc par simple avance rapide.

```bash
git fetch origin cloud
```

```bash
git merge --ff-only origin/cloud
```

S'il y a des commits locaux non poussés, faire un `git merge origin/cloud` ordinaire. Les fichiers les plus
exposés aux conflits sont `simulateur/simulation.py`, `simulateur/realtime.py`, `simulateur/climate.py`,
`docs/reprise.md`, `docs/modeles_physiques.md` et `README.md`.

Pour seulement lire ce fichier sans changer de branche :

```bash
git show origin/cloud:docs/contexte_branche_cloud.md
```

## 2. Consignes et décisions de l'utilisateur, toujours valables

* Répondre en français. Docstrings, commentaires et documentation en français ; identifiants en anglais.
* **Pas de raccourci inspiré de la Terre** : un passage bloqué se règle par un mécanisme réel.
  **La justesse du calcul passe avant le temps de calcul.** Objectif : 24 à 48 h pour une planète complète en
  préréglage `complet`.
* Chaque changement de modèle est reporté dans `docs/modeles_physiques.md` (limites : section 18).
  `docs/reprise.md` est mis à jour quand l'état du travail change. Des tests accompagnent chaque mécanisme.
* Le travail de la session cloud allait sur `cloud`. La branche locale `claude/jolly-shannon-vu5xq7` n'y a
  jamais été modifiée.
* **Sujets mis de côté** :
  * les organes au-delà du modèle actuel (épinglés) ;
  * les biochimies non carbonées (reportées).
* **Décision du 11 décembre** : ne pas compléter pour l'instant le message « Premier ensemble
  autocatalytique (RAF de 36 réactions)… ». Il a été convenu qu'un réseau autocatalytique n'est pas encore la
  vie : il manque la membrane et la division.
* Pour « l'étape suivante » du rendu, l'utilisateur a choisi **« La vie visible »** parmi les options
  proposées.

## 3. Chronologie des demandes et de ce qui a été fait

Les citations reprennent les messages de l'utilisateur (orthographe d'origine).

| # | date | demande | réponse et commits |
|---|---|---|---|
| 1 | 10/12 | « creer une nouvelle branche, cloud pour séparé des travaux de la branch en local » | Branche `cloud` créée depuis `913f1f3`. |
| 2 | 10/12 | Idée venue des vidéos de la chaîne YouTube SimLog_exe : « j'aimerai pouvoir avoir un moyen de rendre visuellement de manière similaire le résultats de la simulation », avec 20 captures dans l'ordre chronologique d'une planète. | Film en pixel art : `simulateur/film.py`, `python -m simulateur.film DOSSIER`. Commit `bdca182`. |
| 3 | 10/12 | « on passe dirrectement de magma en fusion à 3 Ma à une croute grise à 5Ma […] est ce que la les propriété de l'etoile sont simulé ? », puis « oui, lance-toi sur la naissance de la planète » | Naissance pas à pas (`birth.py`) : étoile T Tauri en contraction de Kelvin-Helmholtz, impacts géants datés, océan de magma, eau dissoute puis dégazée, vapeur, pluie, premiers océans. Commit `e9f5b2e`. |
| 4 | 10/12 | « de la seconde 18 à 20, on skip 600 000 ans durant lesquelle la croute initiale se forme […] le film n'as pas à faire que 1 minutes » | La naissance a sa propre durée dans le film ; étapes enregistrées selon le temps écoulé. Commit `ef475c7`. |
| 5 | 10/12 | « est ce que la mechanique de techtonique des plaques est simulé à partir des champ de convection et effet de marée ou est ce que c'est un calcule probabilistique ? », puis « oui, lance-toi sur les trois mécanismes et une fois fait relance la planete 7 et sa vidéo » | Réponse : les mouvements étaient imposés et les ruptures tirées au sort. Remplacés par l'équilibre des forces sur chaque plaque, la convection du manteau de bas degré et le chauffage de marée d'un manteau de Maxwell (`mantle.py`). Commit `c076771` ; film `docs/film/exemple_planete_7.mp4`. |
| 6 | 10/12 | « lance une simulation sur une planete avec les meme parametre que la terre […] je ne m'attend pas à retrouvé le meme continant que la terre, mais une planette moins gelée » | Options `--moon`, `--day`, `--final-orbit`, `--eccentricity` (`87a825e`). Six graines, film et courbes (`e2631ea`). Calculs longs par tranches (`fb44a5b`, `outils/lancer_par_tranches.sh`). Graine 101 (`ba71299`). Résultats au § 6. |
| 7 | 10/12 | « modifier cette génération de vidéo en un outil de rendu interactif […] je ralentis le calcule de l'etat actuel à 10000 ans par seconde ou meme moins pour voir la croute se former puis je réaccelére quand je veux » | Visionneuse interactive (`visionneuse.py`, `visionneuse.html`) ; recalcul fin des passages vus au ralenti (`affinage.py`), depuis des points de reprise. Commit `ab029fa`. |
| 8 | 10/12 | « un appli web que l'on peu ouvrir en navigateur, selectionner et parameter une simulation qui avancera à la vitesse de la visionneuse […] et la possibilité de faire pause à n'importe quel moment » | Appli web `python -m simulateur.appli` (`appli.py`, `accueil.html`, `direct.py`) : formulaire, bouton « paramètres de la Terre », simulation en direct au rythme de la lecture, pause, arrêt et reprise. Commit `6c1cf6a`. |
| 9 | 10/12 | « Attel toi a ajouter au rendu du nouveau moteur l'étape suivante » ; choix : « La vie visible » | Panneau « Êtres vivants » : six espèces dominantes et portraits en pixel art tirés du corps simulé (`portraits.py`). Calque des territoires ; couleurs suivant l'espèce, validées pour les daltoniens. Commit `29393d5`. |
| 10 | 11/12 | « la temperature indiquée avant l'an 5 938 377 […] indique 26.9 °C sur la seed 100 avec les parametres de la terre ce qui me parrait incoherant » | Bug : la surface de l'embryon valait 300 K, une constante. Elle suit maintenant l'équilibre radiatif (−28 puis −51 °C) ; le CO2 reste dans les roches jusqu'à la première fusion globale. |
| 11 | 11/12 | « on a un lissage de la monté en temperature en plusieurs miliard d'année, il faudrai que l'aug:mantation de temperature soit rapide et apres l'impact » | Image juste avant chaque impact, et image d'ancrage quand on revient en arrière : plus de montée de température avant un impact. Avec le point 10 : commit `030089d`. |
| 12 | 11/12 | « lors de la chute d'un asteroide qui ne fond pas le manteau, le message afficher est une répétition du dernier grand message (allumage de l'etoile en l'ocurence) » | Les grands titres étaient rattachés par la date seule ; ils le sont maintenant par date et message. Commit `8c5d38a`. |
| 13 | 11/12 | Question : le message RAF représente-t-il déjà la vie ? | Réponse : non, c'est la première des trois étapes (réseau, vésicules, encapsulation et division). Décision : ne pas compléter le message (§ 2). |
| 14 | 11/12 | « des zoom sur des éléments plus petit comme sur ces capture » (6 captures SimLog : cheminées noires, molécules dans un pore, première cellule, cellules) | Vues rapprochées « site », « molécules », « première cellule » et « cellules » (`zooms.py`), tirées de l'état réel des réacteurs (`PrebioticWorld.summary`) et de la première cellule. Commit `e364e2d`. |
| 15 | 11/12 | « la vitesse de la simulation ne se réduit pas en dessous de 1000 ans par pas de calcule quand rien d'important ne se passe meme avec une vitesse de 2 ans par seconde » | **Suivi au ralenti** (§ 4). Défaut de modèle trouvé au passage : climat saisonnier. Commits `5aa6cac`, `015e51e`. |
| 16 | 11/12 | Trois problèmes en direct : calculer le pas suivant pendant que la visionneuse affiche le pas courant ; « Hiver d'impact (bolide de 59 km) : 89 % de la biomasse périt […] pas de glace, la temperature ne chute pas » ; « 100 % de l'océan est vaporisé […] pas de modification visuel, toujour une boule d'eau » | Calcul en avance, hiver d'impact, vapeur d'impact (§ 4). Commits `25d3b3a`, `6197b53`, `b69df39`. |
| 17 | 11/12 | « Ajoute le contexte de conversation de nos echanges au dépot sur la branche courante que je puisse l'utiliser dans la conversation sur l'autre branche du projet » | Ce fichier. |

## 4. Ce que la branche `cloud` ajoute au simulateur

### Rendu et outils

| module | rôle |
|---|---|
| `film.py` | film en pixel art ; rendu du globe partagé avec la visionneuse : relief, mer, glace, nuages, magma, vapeur, éclair d'impact, territoires |
| `birth.py`, `star.py` | naissance pas à pas et étoile avant la séquence principale ; générateur `birth_steps` pour le direct |
| `mantle.py`, `tectonics.py` | forces sur les plaques, convection de bas degré, marées |
| `affinage.py` | recalcul fin d'un passage : naissance refaite à l'identique ; vie géologique depuis un point de reprise ; sous 1 000 ans par image, suivi au ralenti jusqu'à un jour par image |
| `visionneuse.py`, `visionneuse.html` | relecture interactive ; la page sert aussi au direct |
| `appli.py`, `accueil.html` | appli web : liste, formulaire, direct, relecture |
| `direct.py` | moteur du direct, détaillé ci-dessous |
| `portraits.py`, `zooms.py` | portraits des espèces ; vues rapprochées |
| `vapeur.py` | atmosphère de vapeur après un impact qui vaporise l'océan |
| `outils/lancer_par_tranches.sh` | calculs longs par tranches, qui survivent aux redémarrages de la machine |

### Moteur du direct (`direct.py`)

* **Pas.** Δt = clip(v · max(1/12 s, 1,25 c), Δt_min, Δt_naturel), avec v la vitesse de lecture et c le coût
  de calcul d'un pas. Les coûts des pas géologiques et des pas du suivi au ralenti sont mesurés à part. Un pas
  plus coûteux que la moyenne est pris en compte aussitôt ; un pas moins coûteux, peu à peu.
* **Calcul en avance.** Le pas suivant se calcule pendant qu'on regarde le pas courant : le moteur repart dès
  que la lecture entre dans le dernier pas envoyé. L'instant regardé est prolongé entre deux envois de la page
  (toutes les ~0,3 s).
* **Retour en arrière sur net ralentissement.** Pendant la naissance, le moteur la refait jusqu'à l'instant
  regardé. Pendant la vie de la planète, il repart d'un cliché en mémoire (`Simulation.snapshot`), pris au plus
  une fois par seconde.
* **Suivi au ralenti.** Sous 1 000 ans par pas, le moteur des épisodes (`realtime.Episode(watch=True)`) suit la
  planète avec ou sans vie : climat transitoire, saisons, jusqu'à un jour par pas.
  * La géologie est gelée par tranches de 1 000 ans, puis rattrapée par un pas sans durée. Aucune année
    suivie n'est perdue, ni dans les épisodes ordinaires (`_geo_owed_myr`).
  * Le suivi n'est choisi que s'il tient la moitié de la vitesse de lecture. Avec la vie, au-delà de
    ~46 ans/s, des pas géologiques plus longs tiennent la vitesse demandée.

### Corrections de modèle faites en route (elles changent aussi les simulations en ligne de commande)

* **Glace et neige avec saisons résolues.** Elles suivent maintenant la moyenne de l'année écoulée
  (`Climate.T_run`), et non la température du moment. Avant, un climat suivi mois par mois dérivait de +13 °C
  en quinze ans sur l'analogue terrestre.
* **Impacts dans un épisode.** Ils ont maintenant leurs conséquences géologiques complètes : cratère, eau
  apportée, vaporisation, destruction de la planète. Le carbone subduit pendant un épisode retourne au manteau
  (`_c_mantle_pending`).
* **Calendrier unique** des saisons (`realtime.year_phase`).
* **Hiver d'impact.** L'épisode qui suit un impact meurtrier commence avec les poussières de cet impact.
  Les grands impacts font un éclair dans les images.
* **Vapeur d'impact** (`vapeur.py`). Même physique que la naissance (Sleep et al. 1989).
  * La vapeur se refroidit, puis retombe en pluie au rythme de ce qu'elle rayonne au-delà de ce qu'elle
    absorbe (limite de Simpson-Nakajima).
  * Pendant ce temps, le fond des mers est à sec sous un voile de vapeur.
  * La surface est stérilisée, avec un refuge possible en profondeur, si la zone éclairée (~200 m d'eau) est
    vaporisée. En dessous, la vie est suspendue pendant la pluie.
  * À la fin, le climat reprend son état d'avant l'impact.
  * Une vapeur de quelques bar, incapable de se condenser seule, reste au climat ordinaire.

## 5. Mesures utiles

| mesure | valeur |
|---|---|
| pas géologique, grille 48 × 96, sans vie | 31 ms |
| pas géologique avec la vie (grille 32 × 64, graine 37, 180 Ma) | 6 à 8,5 s, quelle que soit sa durée |
| pas du régime des populations (même planète) | 0,44 s |
| pas du suivi au ralenti, sans vie (48 × 96) | 7 à 15 ms |
| cliché de l'état en mémoire | 5 ms et 3,3 Mo sans vie ; 0,08 s et 20 Mo avec la vie |
| pluie après vaporisation d'un océan terrestre entier | ~8 700 ans (Soleil actuel), ~2 500 ans (Soleil jeune) |
| direct à 1 000 ans/s avec la vie (essai de 120 s) | attente seulement pendant les ~15 premières secondes, puis aucune ; pas de ~7 000 ans |
| suite de tests (`python -m pytest -q`) | 84 tests, ~7 à 22 min selon la charge |

## 6. Simulations analogues de la Terre (rappel de `docs/reprise.md`, § 5, point 12)

* **Paramètres** : 1 M☉, 1 UA, e = 0,017, obliquité 23,4°, lune de 1,23 %, jour initial de 5 h, préréglage
  `rapide`.
* **Graine 37** : jamais de glaciation globale après 120 Ma ; vie dès 121 Ma. Film, planche et courbes dans
  `docs/film/analogue_terre_37*` ; données d'exemple dans `docs/exemples/terre_37`.
* **Graine 101** : 40 à 60 % de terres émergées, mais boule de neige permanente dès 2,9 Ga, alors que le CO2
  baisse sous la glace. Piste : l'altération du plancher océanique sous la banquise.
* **Graine 100** : tempérée, mais quasi bloquée vers 180 Ma (un épisode d'impact tous les ~2 Ma). Son calcul
  par tranches, lancé depuis une copie figée du code, a été arrêté par un redémarrage de la machine. Il n'a
  pas été relancé.
* **Constats ouverts** :
  * le Soleil jeune impose 0,1 à 0,3 bar de CO2 ;
  * l'eau livrée par l'accrétion décide des terres émergées ;
  * le jour atteint 29 h à 4,6 Ga (loi de freinage par la lune à revoir) ;
  * les épisodes rapides dominent le coût des planètes vivantes.

## 7. Limites connues et pistes ouvertes

Les limites sont détaillées dans `docs/modeles_physiques.md`, section 18.

* **Direct.**
  * Avec la vie, le suivi au ralenti ne dépasse pas ~23 ans/s, car son pas est plafonné à 10 ans par le régime
    des populations. Entre ~46 ans/s et 1 000 ans par pas, ce sont des pas géologiques.
  * Si l'on recule dans l'histoire déjà calculée puis qu'on ralentit, le passé n'est pas recalculé (on le
    recalcule en relecture).
* **Climat.**
  * Avec saisons résolues, la banquise ne s'étend pas en hiver pour reculer en été : elle suit la moyenne
    annuelle.
  * Un petit saut de température peut apparaître quand on passe au suivi au ralenti : le climat géologique
    est moins convergé.
* **Vapeur d'impact.**
  * Ni vapeur de roche ni fonte de la surface (plafond à 1 300 K), et pas de CO2 libéré.
  * L'océan revient sans refroidir peu à peu depuis ~150 °C.
  * Le modèle n'a pas de profondeur : sous le seuil de la zone éclairée, la vie est suspendue au lieu de
    survivre en profondeur.
* **Hiver d'impact.** Il dure quelques années : il est invisible aux vitesses des pas géologiques (au moins
  1 000 ans par pas). C'est physique.
* **Coût des épisodes** : la comparaison avant et après la correction du climat saisonnier, sur la graine 13,
  ne permet pas de conclure. À mesurer sur plusieurs planètes.

## 8. Lancer et tester

```bash
python -m simulateur.appli
```

L'appli s'ouvre sur http://localhost:8765 : liste des simulations du dossier `sorties/`, formulaire et direct.

```bash
python -m simulateur.visionneuse sorties/terre_37
```

```bash
python -m pytest -q
```

Tests ajoutés sur `cloud` : `test_film.py`, `test_naissance.py`, `test_tectonique.py`, `test_visionneuse.py`,
`test_appli.py`, `test_vie_visible.py`, `test_zooms.py`, `test_suivi.py`, `test_vapeur.py` ;
`test_physique.py` a été complété.

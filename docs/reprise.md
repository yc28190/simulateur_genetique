# Reprise du travail : état du projet, décisions, résultats et suite

Cette note permet de reprendre le projet sur une autre machine (ou avec une nouvelle session de Claude Code)
sans rien perdre. Elle résume ce qui a été demandé, ce qui a été fait et pourquoi, les résultats des essais,
les mesures de coût, et ce qui reste à faire. Elle date du 10 décembre 2026 (branche
`claude/jolly-shannon-vu5xq7`, après le commit 529ef17).

Documents à lire ensuite, dans l'ordre :

1. `README.md` : ce que fait le simulateur et comment le lancer ;
2. `docs/modeles_physiques.md` : chaque modèle, ses équations et ses limites (sections 13 à 16 et 18 pour la
   vie et l'évolution) ;
3. `outils/README.md` : les outils d'expérience (essais multi-planètes, lignées, coût, organes) ;
4. `docs/contexte_branche_cloud.md` : les échanges menés sur la branche `cloud` (10 et 11 décembre 2026) :
   demandes de l'utilisateur, décisions, rendu, appli web en direct, corrections de modèle, et comment
   récupérer ce travail sur une autre branche.

## 1. Le projet

Un « simulateur de réalité » d'une planète entière, de l'accrétion à la destruction : géologie, climat,
océans, atmosphère, chimie prébiotique, apparition de la vie, évolution génétique, organismes et organes.
Tout repose sur la physique et la chimie, **sans raccourci inspiré de la Terre** : rien n'est scénarisé, chaque
graine donne une planète différente, et une innovation biologique n'arrive que si les gènes, l'écologie et le
hasard la rendent possible.

Principes fixés par l'utilisateur :

* **la justesse du calcul passe avant le temps de calcul** ;
* objectif de durée : **24 à 48 h de calcul pour une planète entière** en préréglage `complet` ;
* pas de raccourci terrestre : quand un passage est bloqué, on cherche le mécanisme réel (population
  efficace, tunnel stochastique, activités secondaires...) plutôt qu'une règle ad hoc ;
* biochimie carbone-eau seulement pour l'instant (voir § 6).

## 2. Conventions

* L'utilisateur écrit et lit en **français** : réponses, docstrings, commentaires et documentation en
  français ; identifiants (variables, fonctions, classes) en anglais.
* Messages de commit en français, descriptifs (voir `git log`).
* Les tests sont dans `tests/` (pytest) ; la documentation des modèles dans `docs/modeles_physiques.md` doit
  suivre chaque changement de modèle, limites comprises (section 18).
* Chaque processus de calcul utilise un cœur : lancer avec `OMP_NUM_THREADS=1` quand plusieurs tournent en
  parallèle (les outils le font).

## 3. Lancer

```bash
pip install -r requirements.txt pytest
python -m simulateur --seed 1 --preset rapide             # aperçu
python -m simulateur --seed 1 --preset complet --duree-max 600 --no-animation
python -m simulateur --continuer sorties/planete_1 --duree-max 600
python -m simulateur --seed 1 --preset rapide --points-reprise 100   # prête pour les calculs fins
python -m simulateur.visionneuse sorties/planete_1        # visionneuse interactive (navigateur)
python -m simulateur.appli                                # appli web : lancer, regarder en direct, relire
python -m pytest -q                                       # tous les tests
python -m pytest -q tests/test_popgen.py                  # génétique des populations (rapide)
```

## 4. Architecture (`simulateur/`)

| module | rôle |
|---|---|
| `star.py`, `accretion.py`, `formation.py` | étoile, accrétion N-corps, océan de magma |
| `interior.py`, `tectonics.py`, `volcanism.py` | manteau, noyau, dynamo ; plaques ; volcans, sources hydrothermales |
| `climate.py`, `ocean.py`, `atmosphere.py`, `impacts.py`, `vapeur.py` | climat 2D, courants, cycles C-O-CH4-H, impacts, atmosphère de vapeur après un impact qui vaporise l'océan |
| `prebiotic.py` | chimie prébiotique aléatoire, réseaux autocatalytiques, vésicules |
| `biochem.py` | biochimie propre à chaque planète : réactions redox universelles, protéines tirées au hasard, activité des gènes (rayon d'activité, activités secondaires), flux des voies (enzymes en série) |
| `genetics.py` | génome (traits 16 bits, gènes 128 bits exprimés ou silencieux, organes), décodage du phénotype, plan du corps |
| `mutations.py` | énumération des mutations possibles d'un génome et de leurs taux |
| `popgen.py` | taille efficace Ne, fixation (Kimura), dérive, tunnel stochastique, tirage des premières mutations d'un col |
| `biosphere.py` | écologie (ressources, compétition, prédation, dispersion), évaluation et fixation des mutations, cols, transitions, bestiaire |
| `morphology.py` | forme du corps et organes : physique de la nage, de la marche, de la vue, de la saisie, coûts |
| `lineage.py`, `individuals.py`, `names.py` | registre des lignées, individus suivis, noms d'espèces |
| `simulation.py`, `realtime.py` | boucle principale, horloge adaptative, épisodes rapides, suivi au ralenti (pas de moins de 1 000 ans demandés par la lecture) |
| `config.py` | préréglages (`rapide`, `standard`, `fin`, `complet`) |
| `report.py`, `viz.py`, `events.py` | rapport HTML, figures, chronique |
| `film.py` | film en pixel art (`python -m simulateur.film DOSSIER`) ; rendu du globe partagé avec la visionneuse |
| `birth.py`, `mantle.py` | naissance pas à pas (océan de magma, croûte, pluie) ; convection et forces des plaques, marées |
| `affinage.py`, `visionneuse.py` (+ `visionneuse.html`) | recalcul fin d'un passage ; visionneuse interactive dans le navigateur (`python -m simulateur.visionneuse DOSSIER`) |
| `appli.py` (+ `accueil.html`), `direct.py` | appli web (`python -m simulateur.appli`) : liste, formulaire, simulation en direct au rythme de la lecture |
| `portraits.py` | portraits en pixel art des espèces, d'après leur corps simulé (la vie visible) |
| `zooms.py` | vues rapprochées de la visionneuse : site, molécules, première cellule, cellules |

## 5. Historique

Étapes réalisées, dans l'ordre (voir `git log`) :

1. simulateur de planète complet (accrétion à destruction), abiogenèse, oxygénation ;
2. phase en temps réel après l'apparition de la vie, puis **horloge adaptative** unique (du jour au Ma) ;
3. **biochimie planétaire** et génome de taille variable (étape 2) ;
4. **organisation du vivant**, lignées et individus (étape 3) ;
5. préréglage **`complet`** (24 à 48 h visés) ;
6. **organes positionnés** et forme du corps calculés par la physique ;
7. correction « photosystème b » : chaque photosystème suffit seul à une photosynthèse sans oxygène ;
8. **cols évolutifs** (§ 7) ;
9. **film de la planète** en pixel art (`simulateur/film.py`, `python -m simulateur.film DOSSIER`), sur le
   modèle des vidéos de la chaîne SimLog_exe que l'utilisateur a montrées (branche `cloud`) ;
10. **naissance de la planète pas à pas** (`simulateur/birth.py`) et **étoile avant la séquence principale**
    (`star.py`) : impacts géants datés, océan de magma, atmosphère de vapeur, pluie, premiers océans ; le
    manteau commence la boucle principale à ~1850 K au lieu de 2300 à 4000 K (voir
    `docs/modeles_physiques.md`, sections 2 et 4). Demandé après que l'utilisateur a remarqué, dans le film,
    un saut brutal du magma à la croûte : les premiers millions d'années n'étaient pas simulés ;
11. **tectonique mue par les forces** (`simulateur/mantle.py`) : équilibre des moments sur chaque plaque
    (traction des panneaux, poussée des dorsales, frottement basal, collisions, entraînement par le manteau),
    convection du manteau de bas degré (isolation sous les continents, panneaux froids, panaches) qui décide
    des ruptures, chauffage de marée d'un manteau de Maxwell ; croûte felsique suivie sur les plaques (les
    continents se définissent par leur composition). Remplace les mouvements imposés et les ruptures tirées au
    sort (branche `cloud`).
12. **analogue de la Terre** (branche `cloud`) : options `--moon`, `--day`, `--final-orbit` et
    `--eccentricity` (conditions initiales imposées après l'accrétion, la graine garde ses collisions), puis
    six planètes de masse terrestre à 1 M☉, 1 UA, e = 0,017, 23,4°, lune de 1,23 %, jour initial de 5 h,
    préréglage `rapide`, jusqu'à 4,6 Ga (`sorties/terre_<graine>`) :

    | graine | M (M⊕) | eau (océans) | résultat |
    |---|---|---|---|
    | 1 | 1,15 | 4,0 | monde-océan sans terre ; boule de neige de 2,2 à 4,2 Ga ; jamais de vie |
    | 37 | 0,94 | 3,5 | jamais de glaciation globale après 120 Ma : ~0 °C pendant 3 Ga, 11 °C et 20 % de glace à la fin ; CH4 biologique ~10⁻⁴ bar ; continents sous 6 à 10 km d'eau ; vie dès 121 Ma, 30 741 espèces, pas d'O2 (88 min de calcul) |
    | 89 | 0,90 | 0,6 | trop sèche : vie apparue à 287 Ma, éteinte à 303 Ma |
    | 30 | 0,92 | 2,0 | boule de neige répétée ; arrêtée à 298 Ma (épisodes de 1000 ans au pas mensuel) |
    | 101 | 0,93 | 0,9 | 40 à 60 % de terres émergées (plus que la Terre), vie dès 27 Ma, mais glaciations à répétition puis boule de neige permanente dès 2,9 Ga (−55 °C à 4,6 Ga) alors que le CO2 baisse de 0,3 à 0,06 bar sous la glace (5,6 h de calcul, 69 épisodes rapides ; `sorties/terre_101`) |
    | 100 | 0,94 | 1,0 | tempérée (13 à 15 °C sous ~1 bar de CO2) mais quasi bloquée vers 180 Ma : un épisode d'impact tous les ~2 Ma, chacun suivi mois après mois (~1 h de calcul par épisode) |
    | 137 | 0,91 | 3,7 | gelée à 1 Ga ; abandonnée |

    Film, planche et courbes de la graine 37 : `docs/film/analogue_terre_37*`. Constats : (a) le Soleil
    jeune (72 % de la luminosité actuelle) impose 0,1 à 0,3 bar de CO2 dans le modèle de climat (voir
    `docs/modeles_physiques.md`, section 8, seuils mesurés) ; (b) l'eau totale décide des terres émergées :
    l'accrétion livre souvent 2 à 4 océans, et le manteau n'en garde que 0,3 à 0,6 ; (c) la durée du jour
    atteint 29 h à 4,6 Ga (loi de freinage par la lune P^2,5 ∝ t, non documentée en détail, à revoir) ;
    (d) la graine 101 reste en boule de neige 1,7 Ga alors que le CO2 *baisse* sous la glace : l'altération du
    plancher océanique continue à 20 % (`sea_open`) et dépasse le dégazage. Le Hir et al. (2008) discutent ce
    puits pendant une Terre boule de neige ; à examiner (échange océan-atmosphère sous la banquise, dégazage
    des dorsales dans l'océan isolé) ; (e) les épisodes rapides (un par impact au début de l'histoire)
    dominent le coût des planètes vivantes : à rendre plus économes sans changer leurs résultats.
13. **visionneuse interactive** (branche `cloud`, `simulateur/visionneuse.py`, `affinage.py`) : demandée
    pour remplacer le film figé. On y règle soi-même la vitesse (années par seconde), et un passage regardé au
    ralenti est recalculé avec un pas plus fin. L'utilisateur prenait l'exemple de la croûte qu'on regarde se
    former à 10 000 ans par seconde ou moins.
    * Naissance : refaite à l'identique, en plus fin.
    * Vie géologique : refaite depuis un point de reprise (`--points-reprise`), puis au pas fin, au plus court
      1 000 ans.
    * Corrigé au passage :
      * une suspension ne change plus l'état (les biographies de fin ne s'écrivent qu'à la vraie fin) ;
      * la chimie prébiotique ne va plus 1 000 fois trop vite aux pas courts ;
      * les points de reprise sont compressés (35 Mo → 6 Mo) et écrits de façon atomique.
    * Tests : `tests/test_visionneuse.py`.
14. **appli web, simulation en direct** (branche `cloud`, `simulateur/appli.py`, `direct.py`) : demandée pour
    réunir le simulateur et la visionneuse dans un seul outil.
    * On choisit et règle une simulation dans le navigateur, puis on la regarde se calculer pas à pas.
    * L'écart entre les pas suit la vitesse de lecture, et l'on peut faire pause à tout moment.
    * La naissance est devenue un générateur (`birth_steps`). La mise en place est scindée
      (`_setup_formation`, `_setup_after_birth`). La simulation fournit l'image de son état courant
      (`frame_now`, y compris pendant les épisodes).
    * Tests : `tests/test_appli.py`.
15. **la vie visible** (branche `cloud`) : à la demande de l'utilisateur, « l'étape suivante » du rendu.
    * Chaque image du film (`Simulation._frame_dict`) garde le résumé du vivant (`Biosphere.life_summary`) :
      les six espèces dominantes (biomasse des souches réunie par espèce, corps, organes, métabolisme, date
      d'apparition), la carte de l'espèce dominante par cellule et les grandes transitions. Ces données sont
      enregistrées dans `film.npz` (`life`, `life_map`).
    * Dans l'appli, un panneau « Êtres vivants » affiche les portraits (`portraits.py`), et un calque colore
      les territoires sur le globe. La couleur suit l'espèce, pas son rang (`visionneuse.ColorBook`), et les
      trois couleurs ont été validées pour les daltoniens.
    * Tests : `tests/test_vie_visible.py`.
16. **correction signalée par l'utilisateur** : avant le premier impact géant, la visionneuse affichait 26,9 °C
    (graine 100, paramètres de la Terre).
    * Cause : la surface de l'embryon était une constante de 300 K, et non un calcul.
    * Elle suit désormais l'équilibre radiatif avec la jeune étoile (−28 °C puis −51 °C à 1 UA). Le carbone
      reste dans les roches jusqu'à la première fusion globale, comme l'eau ; une planète sèche se met à
      l'équilibre entre deux impacts.
    * Vérifié sur 9 graines : les résultats de la naissance sont inchangés, seules les températures affichées
      de l'embryon changent.
    * Limite qui demeure : entre deux impacts, un océan « installé » garde la température qu'il avait à
      l'installation (le climat n'est pas recalculé avant la boucle principale).
    * Autre défaut signalé : un astéroïde affichait de nouveau le grand titre précédent (« L'ÉTOILE
      S'ALLUME »). Les titres étaient rattachés aux événements par leur seule date, que partagent tous les
      événements d'un même pas. Ils le sont maintenant par date et message. Les événements d'épisode
      (« [épisode 3, an 4, mai] … ») sont titrés sur leur contenu.
17. **vues rapprochées** (branche `cloud`), sur le modèle des captures de vidéos fournies par l'utilisateur
    (cheminées, pore, première cellule, cellules).
    * Chaque image enregistre l'état des réacteurs prébiotiques (`PrebioticWorld.summary`) et, après
      l'apparition de la vie, la première cellule (`Simulation.first_cell`, avec les catalyseurs de son réseau :
      `AbiogenesisEvent.catalysts`).
    * Dans l'appli, quatre vues dessinées par `zooms.py`, avec un sélecteur et les touches 1 à 5.
    * Tests : `tests/test_zooms.py`.
    * L'utilisateur a choisi de ne pas compléter le message « Premier ensemble autocatalytique » : un réseau
      autocatalytique n'est pas encore la vie (il manque la membrane et la division).
18. **suivi au ralenti** (branche `cloud`), demandé par l'utilisateur. En direct, le pas ne descendait jamais
    sous 1 000 ans pendant la vie de la planète, même à 2 ans par seconde de lecture.
    * Sous 1 000 ans par pas, la planète est suivie par le moteur des épisodes (`realtime.Episode(watch=True)`),
      avec ou sans vie. Le climat est transitoire, avec saisons, jusqu'à un jour par pas.
    * La géologie est gelée par tranches de 1 000 ans et rattrapée par un pas qui ne touche pas au temps.
      Les épisodes ordinaires ne font plus perdre leurs années à la géologie (`_geo_owed_myr`). Leurs impacts
      ont les conséquences géologiques complètes, et leur carbone subduit retourne au manteau.
    * Un net ralentissement fait revenir le moteur en direct à un cliché en mémoire (`Simulation.snapshot`).
      Sans cela, l'avance prise au pas grossier, jusqu'à 5 Ma, durerait des jours à regarder.
    * Les calculs fins de la relecture descendent eux aussi sous 1 000 ans (`affinage.MIN_WATCH_STEP_MYR`).
    * Les épisodes suivent un calendrier unique (`realtime.year_phase`).
    * **Défaut de modèle trouvé en regardant au ralenti** : quand les saisons sont résolues, la glace et la neige
      réagissaient à la température du moment, alors que leur paramétrisation est calée sur la moyenne annuelle.
      Sur l'analogue terrestre, un épisode dérivait ainsi de +13 °C en quinze ans. Elles suivent désormais la
      moyenne de l'année écoulée (`Climate.T_run`). Les épisodes ordinaires en souffraient aussi.
    * Comparaison sur la graine 13 (`_petite`, eau 6 × 10⁻⁴, jusqu'à 200 Ma), six premiers épisodes :

      | climat | durées des épisodes | durée du calcul |
      |---|---|---|
      | ancien | 49, 386, 52, 61, 48 et 54 ans | 412 s |
      | nouveau | 49, 50, 49, 48, 48 et 1 000 ans (durée maximale) | 763 s |

      Les histoires divergent après le premier épisode : on ne peut pas conclure sur le coût. À mesurer sur
      plusieurs planètes (§ 5, point 12 (e), coût des épisodes).
19. **défauts signalés par l'utilisateur en regardant en direct** (branche `cloud`).
    * **Calcul en avance.** Le pas suivant ne se calculait qu'à 0,5 s de la fin du pas affiché. Il se calcule
      maintenant pendant qu'on regarde le pas courant, et un pas dure à l'écran 1,25 fois son temps de calcul.
      Les coûts des pas géologiques et des pas suivis sont tenus à part. Le suivi au ralenti n'est choisi que
      s'il tient la moitié de la vitesse : avec la vie, au-delà de ~46 ans/s, on prend des pas géologiques.
      * Mesures (grille 32 × 64, analogue terrestre avec la vie, 180 Ma) : un pas géologique coûte 6 à 8,5 s
        quelle que soit sa durée ; un pas des populations, 0,44 s ; un cliché, 0,08 s (20 Mo).
      * Essai à 1 000 ans/s : plus d'attente après le premier pas.
    * **Hiver d'impact** : l'épisode qui suit un impact meurtrier commence avec ses poussières. Aux vitesses
      des pas géologiques, un hiver de quelques années reste invisible ; c'est physique.
    * **Océan vaporisé** : rien ne se passait, l'eau restait dans l'océan. Le nouveau module `vapeur.py` suit
      l'atmosphère de vapeur, avec la physique de la naissance. On voit le fond des mers à sec, puis la pluie
      pendant quelques milliers d'années.
      * La surface est stérilisée, avec un refuge possible en profondeur, si la zone éclairée (~200 m) est
        vaporisée. En dessous, la vie est suspendue pendant la vapeur.
      * À la fin de la pluie, le climat reprend son état d'avant l'impact.
      * Conséquence sur la graine d'essai 13 (`_petite`) : à 127 Ma, un impact de 120 km (13 bar de vapeur)
        suspend la vie pendant la pluie ; elle reprend ensuite.
    * Les grands impacts font un éclair dans les images (frise et écran).
    * Tests : `tests/test_vapeur.py`.
    * Les simulations en ligne de commande changent un peu après le premier épisode : années rendues à la
      géologie, impacts, carbone, calendrier.
    * Détails : `docs/modeles_physiques.md`, section 15, « Le suivi au ralenti ». Tests : `tests/test_suivi.py`
      et `tests/test_visionneuse.py`.

Demandes successives de l'utilisateur (résumées) :

* passer à l'étape 3 ; viser 24 à 48 h pour une simulation complète, quitte à calculer plus finement ;
* question : le modèle peut-il produire de vrais multicellulaires avec organes (yeux, membres, dents) ? →
  organes ajoutés, avec une forme définie (un bras de 1 cm derrière le genou ne doit servir à rien) ;
* question : d'autres biochimies (soufre, silicium, méthane liquide) ? → reportée (§ 6) ;
* test de 5 h sur une planète pour voir de plus grosses créatures (interrompu par la demande suivante) ;
* **remplacer les raccourcis terrestres par un mécanisme général de franchissement des cols** (§ 7) ;
* questions sur les capacités de calcul, la carte graphique (§ 10) et la reprise en local (cette note).

## 6. Sujets mis de côté par l'utilisateur

* **Organes au-delà du modèle actuel** (développement embryonnaire, anatomie interne) : épinglé, à reprendre.
* **Biochimies non carbonées** (soufre, silicium, méthane liquide) : reportées. Le modèle actuel ne les
  permet pas : réactions, solvant et protéines sont ceux d'une chimie carbone-eau.

## 7. Le travail en cours : franchir les cols évolutifs

### La demande

La simulation empêchait des passages qu'un monde réel permettrait par hasard, avec assez d'individus et de
temps (réunir deux gènes inutiles un à un, comme le second photosystème et le transporteur pour l'eau ;
faire naître une bouche, une adhésine ou un œil). Causes relevées par l'utilisateur : Kimura avec l'effectif
total (10²⁵) au lieu d'une taille efficace ; ni réserve de variants légèrement nuisibles ni double mutation ;
lignées rares (< 0,5 %) ni mutées ni gardées ; pas de gène silencieux presque gratuit ; pas d'activité
secondaire des protéines. Demandé : Ne réaliste et justifiée, tunnel stochastique général (gènes, traits,
organes), gènes silencieux et activités secondaires, avis sur la correction « photosystème b », coût mesuré
compatible avec 24 à 48 h, essais montrant des passages possibles mais non automatiques et variables d'une
planète à l'autre, documentation, tests, commit.

### Ce qui est fait (commits 6198eb6 à 7bfba97)

* **Ne** (`popgen.effective_size`) : Ne ≈ 5 × 10⁸ × (M / 10⁻¹⁵ kg)^(−0,27), plafonnée par N (loi ajustée sur
  Lynch et Conery 2003, Lynch 2007). N fournit les mutants et π ≈ 2s ; Ne fixe la dérive (f(Ne s) si
  Ne s ≤ 1).
* **Tunnel stochastique** (Iwasa, Michor et Nowak 2004 ; Weissman et al. 2009) : R = N μ₁ μ₂ π₂ T,
  T = 1 / max(|s₁|, √(μ₂ π₂), 1/Ne), validé contre Wright-Fisher. Pour toutes les sortes de mutations. Un col
  exige que la seconde mutation, seule, ne soit pas sélectionnée et que la paire montre une épistasie positive
  visible.
* **Gènes silencieux** (coût 10⁻⁶/V contre 3 × 10⁻⁴/√V pour un gène exprimé ; séquence qui dérive librement,
  réexpression possible) et **activités secondaires** faibles (au-delà du rayon d'activité d'une protéine).
* **Lignées rares** : tirage des lignées évaluées pondéré par leur production de mutants, chacune comptée avec
  l'inverse de sa probabilité (sans biais).
* Trois défauts trouvés et corrigés en cours de route :
  1. l'avantage s était mesuré contre la croissance moyenne de la communauté ; il l'est maintenant contre le
     **parent** (s = g_mutant / g_parent − 1), car un mutant doit remplacer son parent ;
  2. le flux d'une voie était le **minimum** des enzymes : deux enzymes à égalité formaient un plateau
     (photosynthèse oxygénique bloquée à 0,25) ; il suit maintenant les **enzymes en série** de Kacser et
     Burns (n / Σ 1/aᵢ) ;
  3. le tirage des premières mutations d'un col sous-échantillonnait les mutations rares suivies d'une seconde
     très avantageuse ; il est maintenant **défensif** (moitié selon μ₁T, moitié uniforme ; Hesterberg 1995),
     sans biais (test `test_tirage_defensif_des_premieres_mutations_sans_biais`).
* **Photosystème b** : la correction reste physiquement justifiée (des centres réactionnels de type I seul ou
  de type II seul fonctionnent chez les héliobactéries, les bactéries vertes sulfureuses, les bactéries
  pourpres) ; la retirer créerait un col artificiel.
* Tests : `tests/test_popgen.py` (8 tests).

### Résultats des essais (monde d'essai fixe, 1 Ga, `docs/essais_cols/`)

Série A sans oxygène, série B avec oxygène imposé à 300 Ma ; même graine = même planète jusqu'à 300 Ma.
Tableau produit par `python -m outils.resume_essais docs/essais_cols` :

| planète | O2 photo (Ma) | ≥16 cellules (Ma) | adhésine max | cellules max | lignées à organe | cols franchis |
|---|---|---|---|---|---|---|
| A2 | — | 78 | 0,16 | 1412 | 25 | 3889 |
| A3 | — | 64 | 0 | 147 | 22 | 1423 |
| A4 | — | 0 | 0 | 147 | 123 | 366 |
| A5 | 104 | 204 | 0,11 | 2401 | 136 | 205 |
| A6 | — | — | 0 | 1 | 12 | 53 |
| A7 | — | 396 | 0 | 147 | 4 | 650 |
| B2 | — | 78 | 0,09 | 154 | 39 | 2025 |
| B3 | — | 64 | 0,03 | 171 | 62 | 2620 |
| B4 | — | 0 | 0 | 147 | 9 | 325 |
| B5 | 104 | 204 | 0,05 | 147 | 21 | 305 |
| B6 | — | — | 0 | 1 | 6 | 27 |

* **Photosynthèse oxygénique** : sur 1 planète sur 6 (A5, à 104 Ma), jamais ailleurs en 1 Ga → possible,
  pas automatique, variable.
* **Adhésine** : activité faible (0,03 à 0,16) sur 5 planètes sur 11 ; colonies de 1400 à 2400 cellules sur
  A2 et A5. Sans adhésine, les grappes plafonnent à ~147 cellules (2^7,2).
* **Organes** : des organes naissent sur toutes les planètes (bouches, yeux, branchies, appendices), mais
  aucun n'atteint un stade fonctionnel en 1 Ga (développement effectif 0 parmi les souches de plus de 0,5 %).
  Diagnostic (`python -m outils.diag_organes`, état B5 à 1 Ga) : pour un prédateur de 23 cellules, une bouche
  d'une demi-longueur de corps est **avantageuse même sans développement** (s ≈ +4 à +10 %) ; ce n'est donc
  pas un col. Le frein est ailleurs : les prédateurs pluricellulaires sont rares (1 à 3 lignées, moins de 2 %
  de la biomasse), les lignées dominantes sont unicellulaires (pour elles tout organe coûte), et les corps
  restent petits faute d'adhésine. Un œil exige en plus une protéine photoréceptrice (activité > 0,3), qui
  reste à ~0,002.
* **Lignées à organe** (`python -m outils.lignee`, `docs/essais_cols/lignees/`). Les essais sont
  reproductibles : relancés le 10 décembre avec enregistrement des génomes, B2 à B5 redonnent exactement les
  mêmes nombres.
  * B5 : la lignée part de la première cellule (photosynthèses sans oxygène), acquiert la photosynthèse
    oxygénique (30 à 130 Ma), la respiration aérobie et plusieurs oxydations (130 à 190 Ma), la
    méthanogenèse et la méthanotrophie (220 à 300 Ma), surtout par transferts horizontaux puis affinages.
    Après l'oxygène imposé (300 Ma), elle forme des grappes de 2, puis 6, puis 12 cellules (302 à 338 Ma),
    puis des branchies naissent sur le dos (342 Ma). Sa descendance à branchies tient environ 4 % de la
    biomasse pendant 400 Ma, puis disparaît vers 800 Ma. Les branchies restent à un développement effectif
    nul : un organe de quelques cellules ne peut pas être élaboré.
  * B2 : deux cols franchis par tunnel dans l'ascendance : le programme de colonie (0 → 0,5) après une
    ébauche de transport interne inutile seule (312 Ma), puis les branchies après un changement de forme
    inutile seul (410 Ma) ; la descendance atteint 0,2 % de la biomasse et disparaît vers 490 Ma.
  * B3 : branchies ; B4 : un œil à l'arrière du dos, sans photorécepteur actif.
* **Gènes silencieux** : 0 à la fin des essais (perte rapide chez les microbes, Ne ≈ 10⁸ ; attendu).
* Premiers essais, avant les corrections (flux au minimum, s contre la communauté) : aucune photosynthèse
  oxygénique sur A2 à A7 ; multicellularité entre 0 et 840 Ma.

### Coût mesuré

* **Biosphère seule, pas stable de 2,5 Ma, réglages `complet`** (`python -m outils.banc_cout`, graine 2,
  200 pas, 4 calculs simultanés sur 4 cœurs à 2,3 GHz) : médiane des pas 101 à 200 de **5,8 s avant les cols
  (c4bbe01) et 9,0 s après (edb5d98)**, soit 1,55 fois plus ; 1,8 fois plus sur le total (1148 s contre 2091 s).
* **Pas des épisodes** (mois par mois) dans une vraie planète : 0,7 à 1,4 s avant, 1,3 à 2,4 s après.
* **Planète `complet` graine 1** (`python -m outils.cout_complet analyser`), même charge : en 3,2 h, l'ancienne
  version atteint 451 Ma, la nouvelle 171 Ma. Sur les 150 premiers Ma (pas de 1 Ma, impacts fréquents,
  nombreux épisodes) : 4165 s contre 10 832 s (2,6 fois). L'ancienne version tombe ensuite à ~11 s par Ma
  (pas de 2,5 Ma après 300 Ma). Les deux calculs ont été tués par un redémarrage du conteneur : **la phase
  tardive (après 300 Ma) de la nouvelle version n'a pas été mesurée**.
* **Estimation** : le README annonçait 15 à 25 h avant les cols. Avec une biosphère 1,6 à 1,8 fois plus chère
  et une phase initiale 2,6 fois plus chère, une planète entière demanderait de l'ordre de **25 à 40 h** sur une
  machine non chargée. À confirmer par une mesure complète en local (§ 9, point 1).

### Profil d'un pas stable (nouvelle version, 10 pas, 81 s)

* évaluation des mutations : 67 % (dont tunnel 33 %) — `_mutate_neighbors`, `_tunnels`, `enumerate_moves`,
  `_fitness` ; beaucoup de petites opérations pilotées par Python (24 millions d'appels de fonction) ;
* écologie (`_equilibrate` : compétition, prédation, dispersion) : 29 % ; grands tableaux lignées × cellules ;
* reste : 4 %.

## 8. Limites connues et pistes

* Ne est une loi empirique en fonction de la masse, pas le résultat des balayages simulés.
* Le tunnel ne traite que les **paires** : un col de trois ou quatre pas dont aucun n'aide seul ne passe que
  par dérive ou par une séquence nouvelle (naissance de gène, transfert), alors qu'une population microbienne
  réelle (10²³ individus par cellule de grille) le franchirait vite.
* Pas d'effet de dose : l'activité d'une fonction est le maximum sur les gènes, pas la somme ; le scénario
  innovation-amplification-divergence n'est donc pas représenté.
* Des gènes inutiles persistent par interférence clonale (leur perte, s ≈ +8 × 10⁻⁴, perd la course contre de
  plus grands gains) : noté, non corrigé.
* Échantillonnage : l'espérance est juste, mais un passage très probable mal tiré peut attendre plusieurs pas.
* 160 à 300 lignées suivies au plus, élagage sous 10⁻⁹ de la biomasse.
* Les prédateurs pluricellulaires rares sont rarement évalués comme parents : à examiner (voir § 9, point 3).

## 9. Ce qui reste à faire (par ordre de priorité)

1. **Mesurer le coût réel d'une planète `complet`**, au moins jusqu'à 1 Ga, sur une machine qui ne redémarre
   pas, puis mettre à jour le tableau des durées du README (préréglage `complet`, colonne « avec la vie ») et
   le § « Coût mesuré » ci-dessus :

   ```bash
   python -m outils.cout_complet lancer --seed 1 --minutes 900 --out sorties/cout_s1
   python -m outils.cout_complet analyser sorties/cout_s1/chronique_horodatee.txt
   ```

2. **Lignées à organe** : fait pour B2 à B5 (figures et récits dans `docs/essais_cols/lignees/`, voir § 7,
   « Lignées à organe »). Pour d'autres planètes ou une durée plus longue :

   ```bash
   ETAT=1 outils/lancer_essais.sh B 500 sorties/essais 5 2 3 4
   python -m outils.lignee sorties/essais/B5.pkl
   ```

3. **Organes** : prolonger des planètes oxygénées au-delà de 1 Ga (`--pas 1500`) pour voir si un organe
   devient fonctionnel ; examiner pourquoi les prédateurs pluricellulaires restent rares et si leur tirage
   comme parents (`Biosphere._sample_parents`) leur laisse assez de chances, sans introduire de biais.
4. **Accélérer sans changer les résultats** : évaluer les mutations de toutes les lignées d'une manche par
   gros lots, répartir les lignées entre les cœurs, puis, en option, porter l'écologie sur carte graphique
   (CuPy, NVIDIA) en gardant Kimura et le tunnel en double précision. Gain attendu de l'ordre de 2 à 4 fois sur
   4 à 8 cœurs, à mesurer. Le portage de la seule écologie sur carte graphique ne donnerait que ~1,3 fois.
5. Lancer toute la suite de tests après chaque changement, documenter (`docs/modeles_physiques.md`), commiter.

## 10. Environnement de calcul

Le travail a été fait dans un conteneur en ligne : 4 cœurs Intel Xeon à 2,3 GHz, 15 Go de mémoire, pas de
carte graphique. Ce conteneur a redémarré deux fois pendant des calculs longs (mesures de coût, prolongations,
traçage de lignée perdus), puis une troisième fois pendant les analogues de la Terre : les calculs de
plusieurs heures sont à faire sur une machine locale, ou par tranches avec `outils/lancer_par_tranches.sh`
(état sauvegardé toutes les N minutes, écriture atomique ; relancer la même commande reprend). Un essai de
1 Ga en taille `essai` prend 17 à 35 min par cœur ; une planète `complet`, 25 à 40 h estimées.

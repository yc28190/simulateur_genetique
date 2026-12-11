# Simulateur de planète — de la poussière à la destruction

Ce simulateur suit **une planète entière**, de l'agglomération de ses morceaux jusqu'à sa fin. Il s'appuie sur des
modèles physiques et chimiques simplifiés mais quantitatifs :

* formation du système stellaire, accrétion de la planète par collisions (N-corps), océan de magma ;
* évolution de l'étoile : séquence principale, géante rouge, naine blanche ou supernova ;
* convection du manteau, refroidissement du noyau, dynamo et champ magnétique ;
* **dérive des continents** : tectonique des plaques sur la sphère, avec dorsales, subduction, collisions,
  supercontinents et rifts ;
* **volcans terrestres et sous-marins**, points chauds, grandes provinces magmatiques et sources hydrothermales ;
* **climat** : bilan d'énergie 2D, effet de serre (CO2, vapeur d'eau, CH4), glaciations, « boules de neige »,
  emballement de l'effet de serre ;
* **courants marins** : gyres, courants de bord ouest et remontées d'eau froide ;
* atmosphère et cycles du carbone, de l'oxygène, du méthane et de l'hydrogène, ainsi que la perte de l'eau
  vers l'espace ;
* impacts d'astéroïdes et de comètes ;
* **chimie prébiotique aléatoire**. La vie peut apparaître si un réseau autocatalytique émerge spontanément
  et se retrouve enfermé dans une vésicule de molécules amphiphiles ; sinon, elle n'apparaît jamais ;
* **une biochimie propre à chaque planète** : les lois de l'énergie (potentiels redox, photosystèmes) sont
  universelles, mais les protéines capables de les exploiter sont tirées au hasard pour chaque planète, dans
  un immense espace de séquences. Chaque monde découvre donc ses métabolismes dans son propre ordre ;
* **évolution génétique et sélection naturelle** : génomes de taille variable (gènes de 128 bits, exprimés
  ou silencieux), activités secondaires faibles des protéines, duplications, délétions, transferts
  horizontaux, naissance de gènes, spéciation, extinctions et phylogénie. La génétique des populations
  distingue l'effectif réel (qui fournit les mutants) de la taille efficace Ne (qui fixe la force de la
  dérive), et les « cols » évolutifs se franchissent par tunnel stochastique (deux mutations dont la
  première, seule, n'aide pas), validé contre une simulation de Wright-Fisher ;
* **une complexité qui émerge de la physique** : taille des cellules, colonies, corps multicellulaires et
  système de transport interne sont des traits comme les autres. La diffusion limite la taille (d'autant plus
  que l'oxygène ou les nutriments manquent) ; la prédation selon la taille pousse à grandir. Aucun seuil
  d'oxygène n'est imposé pour la multicellularité ou les animaux ;
* **des organismes qui ont une forme** : un tronc (allongement, aplatissement) et des organes positionnés,
  dimensionnés et plus ou moins développés (yeux, appendices, bouches, carapaces, branchies, frondes). Leur
  utilité se calcule par la physique : traînée et puissance musculaire pour la nage, résistance des pattes
  pour la marche, optique pour la vue, distance à la bouche pour saisir. Un bras de 1 cm derrière le genou
  ne sert à rien ; le rapport dessine les organismes marquants ;
* **des individus et des lignées** : la première population est simulée cellule par cellule, avec des
  mutations tirées au hasard à chaque division ; des individus sont suivis de leur naissance à leur mort
  (croissance, courants, prédateurs) ; chaque mutation établie est enregistrée, et l'ascendance de tout
  organisme remonte jusqu'à la première cellule. La vie modifie aussi la planète : elle peut oxygéner
  l'atmosphère, piéger le carbone ou verdir les continents.

La simulation n'a **qu'une horloge**, de la formation de la planète à sa destruction, et son pas s'adapte à
la situation :

* quand tout est stable, le temps passe très vite, par pas de plusieurs millions d'années, et la vie évolue de
  mutation fixée en mutation fixée ;
* quand un événement perturbe la planète (apparition de la vie, impact, climat qui bascule, innovation
  majeure, oxygénation), le temps ralentit. La planète est suivie de jour en jour tant que la vie compte peu
  d'individus, puis de mois en mois et d'année en année, avec ses saisons, jusqu'au retour au calme.

Rien n'est scénarisé. Chaque graine aléatoire produit une planète différente : un monde-océan, un désert sec,
une Vénus étouffante, une boule de glace ou une planète vivante. Elle finit avalée par son étoile géante,
grillée, figée autour d'une naine blanche, ou pulvérisée par une supernova.

## Installation

Il faut Python 3.10 ou plus récent, avec NumPy et Matplotlib.

```bash
pip install -r requirements.txt
```

Vous pouvez aussi installer le paquet, ce qui fournit la commande `simulateur` :

```bash
pip install -e .
```

## Utilisation

```bash
python -m simulateur --seed 42 --preset rapide
```

À la fin du calcul, ouvrez `sorties/planete_42/rapport.html` dans un navigateur.

| option | rôle |
|---|---|
| `--seed N` | graine aléatoire ; chaque graine donne une planète différente et reproductible |
| `--preset rapide/standard/fin/complet` | compromis entre résolution et temps de calcul (voir ci-dessous) |
| `--star-mass M` | masse de l'étoile, en masses solaires (0,6 à 1,4 pour des durées raisonnables ; au-delà de 8, supernova) |
| `--orbit A` | distance visée du disque d'embryons, en UA |
| `--max-time T` | durée maximale simulée, en millions d'années (14 000 par défaut) |
| `--water F` | impose la fraction massique d'eau (par exemple 0.0005) |
| `--obliquity D` | impose l'inclinaison de l'axe, en degrés |
| `--moon F` | impose une lune de masse relative F (Terre : 0.0123 ; 0 = pas de lune) |
| `--day H` | impose la durée du jour juste après le dernier impact géant, en heures |
| `--final-orbit A` | impose le demi-grand axe final de la planète, en UA |
| `--eccentricity E` | impose l'excentricité orbitale |
| `--embryos N` | nombre d'embryons planétaires au départ de l'accrétion |
| `--grid 48x96` | résolution de la grille de surface |
| `--out DOSSIER` | dossier de sortie (par défaut `sorties/planete_<graine>`) |
| `--duree-max M` | suspend la simulation après M minutes de calcul (reprise avec `--continuer`) |
| `--pas-max N` | suspend la simulation après N pas (reprise avec `--continuer`) |
| `--continuer DOSSIER` | reprend la simulation suspendue dans `DOSSIER`, exactement là où elle s'était arrêtée |
| `--no-animation` | ne produit pas le GIF animé |
| `--quiet` | n'affiche que le résumé final |

Ordres de grandeur du temps de calcul pour toute la vie d'une étoile solaire (environ 12 Ga), sur un cœur de
processeur, figures et rapport compris :

| préréglage | grille | pas géologique | durée typique sans vie | avec la vie |
|---|---|---|---|---|
| `rapide` | 32 × 64 | 10 Ma | 1 à 3 minutes | 1 à 2 heures |
| `standard` (par défaut) | 48 × 96 | 5 Ma | 5 à 10 minutes | plusieurs heures |
| `fin` | 64 × 128 | 2,5 Ma | 30 minutes à 1 heure | non mesuré |
| `complet` | 48 × 96 | 2,5 Ma | environ 1 heure (estimation) | 25 à 40 heures (estimation, voir ci-dessous) |

Quand la vie apparaît, l'essentiel du calcul va à la biosphère. Sur la graine 1 en `rapide`, 25 minutes de
calcul ont mené la planète de sa formation à 2,6 Ga. Le préréglage `complet` dépense davantage pour plus de
finesse : pas de 2,5 Ma (et de 1 Ma pendant les 300 premiers Ma), 300 lignées suivies au lieu de 160, les
mutations de 20 lignées évaluées dans 10 régions chacune (au lieu de 10 et 6), et jusqu'à 30 balayages
sélectifs enchaînés par pas. Il se lance par tranches, avec `--duree-max` puis `--continuer`.

Mesures sur la graine 1 en `complet` (une machine à 4 cœurs) : 1 heure pour les 190 premiers Ma, où les
impacts fréquents déclenchent sans cesse des épisodes mois par mois, puis 45 minutes de 193 à 476 Ma. Au-delà,
un pas stable de 2,5 Ma coûte environ 11 s, et les épisodes deviennent rares : une planète entière demandait
environ 15 à 25 heures, davantage si la vie se diversifie beaucoup.

Depuis le franchissement des cols évolutifs (taille efficace, tunnel stochastique), la biosphère coûte plus
cher : 1,6 à 1,8 fois plus par pas stable (banc `python -m outils.banc_cout`), 2,6 fois plus pendant les
150 premiers Ma, riches en impacts et en épisodes. Une planète entière demanderait donc de l'ordre de 25 à
40 heures ; la phase tardive n'a pas encore été mesurée (voir `docs/reprise.md`, et
`python -m outils.cout_complet` pour la mesurer).

### Suspendre et reprendre

```bash
python -m simulateur --seed 1 --preset rapide --duree-max 10
```

* **Suspendre** : Ctrl+C termine le pas en cours ; `--duree-max` et `--pas-max` suspendent de même. Le rapport
  est écrit normalement et l'état complet est sauvegardé dans `etat.pkl`, dans le dossier de sortie.
* **Reprendre** : la simulation repart exactement là où elle s'était arrêtée, puis le rapport est réécrit :

```bash
python -m simulateur --continuer sorties/planete_1 --duree-max 30
```

Exemples :

```bash
python -m simulateur --seed 7 --preset rapide --max-time 5000
```

```bash
python -m simulateur --seed 3 --star-mass 0.9 --orbit 0.85
```

```bash
python -m simulateur --seed 12 --water 0.002 --obliquity 60 --out sorties/monde_ocean
```

### Utilisation depuis Python

```python
from simulateur.config import make_config
from simulateur.simulation import Simulation
from simulateur.report import write_report

cfg = make_config("rapide", seed=42, max_time_myr=6000)
res = Simulation(cfg).run()
print(res.fate)
print(res.summary)
T = res.history["T_mean"]           # séries temporelles (temps : res.history["t"])
write_report(res, "sorties/essai")
```

## Ce que produit une simulation

| fichier | contenu |
|---|---|
| `rapport.html` | page autonome : fiche de la planète, grandes étapes de l'évolution, figures, chronique et espèces |
| `chronique.txt` | tous les événements datés : collisions géantes, océans, supercontinents, apparition de la vie, extinctions… |
| `historique.csv` | séries temporelles : température, pressions partielles, niveau marin, flux de chaleur, biomasse, diversité… |
| `especes.csv` | toutes les espèces apparues : parent, dates, métabolisme, organisation, nombre de gènes, génome fondateur |
| `lignees.csv` | toutes les lignées : parent, dates, région, mutation qui les a créées, effectif maximal |
| `vies.txt` | la première population cellule par cellule, des vies d'individus, des généalogies |
| `resume.json` | résumé, configuration complète et liste des événements |
| `horloge.csv` | durée et régime de chaque pas (géologique, stable, populations, individus) |
| `historique_episodes.csv` | épisodes rapides, pas par pas : climat, gaz, biomasse, individus, diversité, mutations |
| `etat.pkl` | état d'une simulation suspendue, pour la reprendre (`--continuer`) |
| `film.npz` | une image légère de la planète tous les 10 Ma et la chronique, pour le film (voir ci-dessous) |
| `figures/` | cartes (relief, température, courants, pluie, plaques, biomasse), séquence du relief, séries, phylogénie, géophysique, accrétion et animation |

### Le film de la planète

Une fois la simulation finie (ou suspendue), une commande fabrique une vidéo de son histoire, dans le style
des vidéos de simulation en pixel art. La planète, vue de l'espace, tourne au fil des âges :

* océan de magma, puis croûte, premiers océans, continents qui dérivent, glaciations ;
* profondeurs marines, montagnes, neige, nuages, végétation ;
* un compteur d'années et, en titres, les grands moments tirés de la chronique.

```bash
python -m simulateur.film sorties/planete_1                     # film.mp4, environ 2 min 30
python -m simulateur.film sorties/planete_1 --duree 150 --duree-naissance 60
python -m simulateur.film sorties/planete_1 --image 650         # une image de la planète à 650 Ma
```

La naissance de la planète (impacts géants, océan de magma, croûte, pluie) a sa propre durée (45 s par
défaut), répartie entre les étapes que la simulation a enregistrées ; la vie de la planète suit (100 s par
défaut). Le temps continue d'avancer pendant les titres. Le rendu prend une à deux minutes. Il demande `ffmpeg` pour une vidéo MP4 ; sans `ffmpeg`, il écrit un GIF
animé. Tout vient des champs simulés : rien n'est dessiné à la main. La fréquence des images se règle par
`film_every_myr` dans la configuration (10 Ma par défaut).

### L'appli web : lancer une simulation et la regarder se calculer en direct

```bash
python -m simulateur.appli                    # ouvre http://localhost:8765 (simulations du dossier sorties/)
```

* **Accueil.** On y trouve la liste des simulations du dossier (terminées, arrêtées, en cours) avec les boutons
  « regarder », « continuer en direct » ou « regarder en direct ». On y trouve aussi le formulaire d'une
  nouvelle simulation : graine, préréglage, étoile, orbite visée et finale, excentricité, obliquité, lune,
  journée initiale, eau, durée maximale, points de reprise, nom du dossier. Un bouton remplit les paramètres
  de la Terre.
* **En direct.** La simulation avance au rythme de la lecture :
  * Son pas de temps suit la vitesse choisie. Il vaut une image tous les 1/12 de seconde de lecture, ou plus si
    le calcul ne suit pas. Il reste borné par le pas naturel du modèle.
  * Le pas suivant se calcule pendant qu'on regarde le pas courant : un pas dure à l'écran 1,25 fois son temps
    de calcul, et la lecture n'attend pas. Avec la vie, un pas géologique coûte plusieurs secondes : à
    1 000 ans/s, on voit un pas de ~7 000 ans pendant que le suivant se calcule.
  * **Suivi au ralenti.** Sous 1 000 ans par pas, le climat calculé à l'équilibre annuel n'a plus de sens. La
    planète est alors suivie, avec ou sans vie, par le moteur des épisodes rapides : climat transitoire, avec
    la mémoire thermique de l'océan, saisons sous un an par pas, jusqu'à un jour par pas. La géologie est gelée
    par tranches de 1 000 ans et rattrapée à la fin de chaque tranche : aucune année suivie n'est perdue pour
    elle.
  * Le calcul ne prend qu'une demi-seconde d'avance : la pause l'arrête, et ralentir rend les pas suivants
    plus fins. Un net ralentissement fait recalculer l'avance déjà prise au pas grossier, si elle durerait plus
    d'une seconde à regarder. Pendant la naissance, le moteur refait l'histoire, sans hasard, jusqu'à l'instant
    regardé. Pendant la vie de la planète, il repart d'un cliché de l'état gardé en mémoire, juste avant
    l'instant regardé, et le rejoint d'un pas.
  * Les épisodes rapides (après un impact, à l'apparition de la vie…) gardent leur horloge, de quelques jours
    à dix ans, raccourcie si la lecture le demande. On les voit mois après mois. Celui qui suit un impact
    meurtrier commence avec ses poussières : on voit l'hiver d'impact.
  * Un grand impact fait un éclair. S'il vaporise l'océan, la planète se couvre de vapeur au-dessus d'un fond
    marin à sec, puis la pluie rend l'océan en quelques milliers d'années.
  * Le bouton « arrêter et enregistrer » écrit le dossier (rapport, film, état) : on peut la relire, ou la
    reprendre en direct plus tard.
* **Relecture** d'une simulation terminée, avec recalcul fin des passages vus au ralenti (ci-dessous).
* **La vie visible.** Dès que la vie apparaît, en direct comme en relecture :
  * **Le panneau « Êtres vivants »** présente les six espèces qui dominent la biomasse, chacune avec son
    portrait en pixel art. Ce portrait est dessiné d'après son corps simulé : cellule (taille, forme, noyau,
    pseudopodes, flagelle), colonie, ou organisme pluricellulaire avec ses organes. On y lit aussi
    l'organisation, la taille, le métabolisme, la part de la biomasse et la date d'apparition. Le panneau
    liste en dessous les grandes étapes de la vie déjà franchies.
  * **La case « territoires des espèces »** colore le globe selon l'espèce qui domine chaque région. Les
    trois premières sont en orange, turquoise et violet, couleurs distinctes deux à deux même pour les
    daltoniens ; les autres sont en gris discret. La glace reste visible.
  * Une simulation lancée avant cet ajout n'a pas ces données : il faut la relancer pour voir ses espèces.
* **Les vues rapprochées.** Les boutons sous l'image, ou les touches 1 à 5, passent de la planète à plus
  petit :
  * **Site** : le réacteur prébiotique le plus avancé. Pour une source hydrothermale, des cheminées dont les
    fissures rougeoient selon la température de l'eau. Pour les autres sites, une mare volcanique ou un rivage.
    Les bulles sont les vésicules réellement formées ; sous le seuil, on ne voit que de fines gouttelettes.
  * **Molécules** : un pore du réacteur. Les polymères sont dessinés maillon par maillon (A ambre, B cyan) et
    tirés selon leur abondance. Les catalyseurs du réseau autocatalytique brillent. Les molécules grasses sont
    des têtards, et les vésicules des anneaux formés de ces têtards.
  * **Première cellule** : la vésicule qui a enfermé le premier réseau capable de se reproduire, avec ses
    catalyseurs et ses polymères.
  * **Cellules** : une goutte d'eau peuplée des espèces dominantes, en proportion de leur biomasse, à
    l'échelle (barre d'échelle). Celles qui nagent nagent, certaines se divisent, une prédatrice englobe une
    proie.

  La légende sous l'image donne les chiffres de la simulation : température, molécules, vésicules, réseau,
  échelle. Le décor et les mouvements sont tirés au hasard ; les quantités, les tailles et les formes viennent
  de la simulation. Chaque vue n'est proposée que lorsqu'elle existe : la chimie avant la vie, les cellules
  après.

Une simulation en direct dépend des vitesses choisies pendant qu'on la regarde, puisque le pas en découle.
Elle n'est donc pas reproductible par sa seule graine, contrairement à une simulation lancée en ligne de
commande.

### La visionneuse interactive (relecture)

Au lieu d'un film figé, la visionneuse montre la même planète dans le navigateur, **à la vitesse que l'on
choisit**, et **recalcule plus finement les passages que l'on regarde au ralenti** :

```bash
python -m simulateur.visionneuse sorties/planete_1              # ouvre l'appli sur cette simulation
python -m simulateur --seed 1 --preset rapide --points-reprise 100   # simulation prête pour les calculs fins
```

* **Vitesse** en années simulées par seconde d'écran, d'un an par seconde à 3 milliards d'années par
  seconde (curseur, boutons ÷2 et ×2, flèches ↑ et ↓, avec Maj : ×10 et ÷10). Espace : lecture ou pause.
* **Frise** : on y clique pour aller à un instant. La naissance y est dilatée (le premier quart de la frise).
  Elle porte les grands événements, les impacts géants et les passages recalculés (en violet).
* **Chronique** : les événements défilent avec la lecture, et un clic sur l'un d'eux y mène.
* **Calcul fin automatique.** Quand la vitesse devient si lente qu'une même image enregistrée resterait plus
  d'une demi-seconde à l'écran, la visionneuse recalcule les 30 secondes de lecture qui suivent. Le pas de temps
  est alors celui que demande la vitesse, soit une image tous les 1/12 de seconde de lecture. Le bouton
  « Calculer finement ce passage » fait la même chose à la demande. La lecture attend que le calcul la devance.
  Quand on réaccélère, elle reprend sur les images d'origine.
  * Pendant la naissance (impacts géants, océan de magma, croûte, pluie), le calcul est déterministe : on
    revoit la même histoire, avec des pas cinq fois plus courts et au plus égaux à l'écart voulu entre deux
    images. C'est rapide (une dizaine de secondes).
  * Pendant la vie géologique, la visionneuse repart du dernier point de reprise avant le passage
    (`--points-reprise MA` : un état complet tous les MA millions d'années, 5 à 7 Mo compressés quand la vie
    est présente). Elle refait l'histoire avec les pas d'origine jusqu'au passage, puis avance au pas fin. Sous
    1 000 ans par image, c'est le suivi au ralenti (climat transitoire, jusqu'à un jour par image). Sans point de
    reprise, elle repart du début : c'est long si la vie est déjà apparue.
    Quand on reste au ralenti, chaque fenêtre continue la précédente.
  * Les passages recalculés sont gardés dans `zooms/` et réutilisés à la prochaine ouverture.
* Il faut le dossier complet de la simulation : `film.npz` pour les images, `resume.json` pour la graine et
  les réglages.

## Ce que l'on observe

Voici le bilan de 16 graines (1 à 16) en préréglage `rapide`, sur les 4 premiers milliards d'années, avec
la version précédente du modèle (avant l'horloge adaptative). Avec l'horloge adaptative, qui évalue toutes les
mutations possibles, les innovations arrivent beaucoup plus vite : voir les limites ci-dessous.

* toutes les planètes ont eu des océans, et un réseau autocatalytique est apparu presque partout ;
* la vie est apparue sur 9 planètes, de 14 à 152 Ma après la formation de l'étoile : là où des membranes se
  sont formées et ont enfermé un réseau complet. Elle manque ailleurs, faute de vésicules ;
* partie d'un génome purement chimique, elle a découvert seule ses métabolismes. La méthanogenèse, la
  chimiosynthèse et la photosynthèse anoxygénique apparaissent en quelques centaines de millions d'années ;
* la photosynthèse oxygénique est apparue sur 3 planètes, et l'oxygène s'est accumulé dans l'air sur 2,
  0,5 et 1,5 Ga plus tard.

Sur des durées plus longues, la respiration aérobie, les cellules complexes, la multicellularité et les
plantes apparaissent sur certaines planètes, après une longue période pauvre en oxygène. La vie peut aussi
s'éteindre (emballement de l'effet de serre, par exemple), puis réapparaître par la chimie. Une nouvelle
protocellule peut alors mourir aussitôt, faute de métabolisme viable.

Ces chiffres sont indicatifs : ils changent avec la version du modèle et avec le préréglage. La fréquence de
la vie dépend directement des paramètres des membranes (voir `docs/modeles_physiques.md`, section 12).

## Organisation du code

```
simulateur/
  config.py       paramètres, préréglages, flux aléatoires indépendants par module
  constants.py    constantes physiques
  grid.py         grille latitude-longitude sur la sphère (laplacien, composantes connexes…)
  star.py         évolution stellaire semi-analytique
  accretion.py    N-corps : collisions d'embryons planétaires
  formation.py    différenciation, océan de magma, inventaire des volatils
  interior.py     convection paramétrée du manteau et du noyau, dynamo
  tectonics.py    plaques rigides (pôles d'Euler), dorsales, subduction, érosion, isostasie
  volcanism.py    volcanisme et dégazage selon l'état redox du manteau
  climate.py      modèle de bilan d'énergie 2D, glace, précipitations
  ocean.py        niveau marin, vents, gyres (Stommel), upwelling
  atmosphere.py   composition, cycle carbonate-silicate, O2, CH4, H2, échappement
  impacts.py      bombardement tardif et grands impacts
  prebiotic.py    chimie artificielle de polymères, détection d'ensembles autocatalytiques (RAF)
  biochem.py      chimie redox universelle et protéines propres à chaque planète (motifs, rayons d'activité)
  genetics.py     génomes de taille variable (traits + gènes de 128 bits), carte génotype-phénotype, plan du corps
  morphology.py   forme du corps et organes : nage, marche, vue, saisie, morsure, carapace, branchies, lumière
  mutations.py    mutations possibles d'un génome et leurs taux
  popgen.py       génétique des populations : taille efficace, fixation, tunnel stochastique
  lineage.py      registre des lignées : chaque mutation établie, ascendances
  individuals.py  première population cellule par cellule, vies d'individus
  biosphere.py    écologie, sélection, spéciation, phylogénie, rétroactions sur la planète
  names.py        noms générés pour la planète, les continents et les espèces
  events.py       chronique et séries temporelles
  simulation.py   boucle principale qui couple tous les modules (phase géologique)
  realtime.py     épisodes rapides de l'horloge adaptative : pas de jours à années, saisons, éruptions
  viz.py          figures Matplotlib
  film.py         film de la planète en pixel art (vue de l'espace, compteur d'années, titres)
  report.py       rapport HTML, CSV et JSON
  __main__.py     interface en ligne de commande
```

Les modèles, leurs équations et leurs limites sont décrits dans
[`docs/modeles_physiques.md`](docs/modeles_physiques.md).

## Tests

```bash
python -m pytest
```

Les tests vérifient notamment :

* la géométrie de la grille et l'évolution du Soleil ;
* l'intérieur et le climat d'une planète de type terrestre, ainsi que l'emballement sous une étoile trop
  brillante ;
* la conservation du volume des océans et l'intensification des courants de bord ouest ;
* la détection des ensembles autocatalytiques, la biochimie planétaire et le génome variable ;
* la sélection naturelle, les vésicules, la fixation des mutants et le premier génome chimique ;
* le plan du corps, la limite de diffusion, la prédation selon la taille, la première population cellule par
  cellule, le registre des lignées et les vies d'individus ;
* une simulation complète et reproductible, la génération du rapport, l'horloge adaptative (individus,
  populations, régime stable) et la reprise exacte d'une simulation suspendue.

## Limites

C'est un modèle de planète « en entier » qui tourne sur un ordinateur portable : chaque processus est
paramétré, souvent à l'échelle de la cellule (plusieurs centaines de kilomètres) et du pas de temps
(un à dix millions d'années). Le simulateur cherche à reproduire les grands mécanismes et leurs ordres de
grandeur, pas les détails. Par exemple :

* le climat est une moyenne annuelle en régime stable ; les saisons ne sont résolues que pendant les épisodes,
  et il n'y a pas de météo ;
* pendant un épisode, ce qui évolue en millions d'années (continents, manteau, étoile) est gelé ;
* la biochimie reste un modèle : 14 composants protéiques, des motifs de 128 bits et des rayons d'activité de
  8 à 14 bits. Ces valeurs, comme la distance entre familles de protéines et le taux de naissance de gènes,
  sont des choix ; elles fixent la vitesse des innovations (des dizaines à des centaines de millions
  d'années) ;
* les cycles du soufre et du fer se ferment entre organismes, mais ne modifient pas l'atmosphère ;
* les corps sont des ellipsoïdes portant des organes, sans développement embryonnaire ni anatomie interne :
  la forme et les organes sont calculés par des lois physiques simples, et les dessins restent schématiques ;
* l'océan est une seule couche ;
* la génétique est abstraite : des gènes de 128 bits, pas de l'ADN ni de vraies protéines ;
* la chimie prébiotique utilise un alphabet de deux lettres.

Ces choix sont discutés dans la documentation des modèles.

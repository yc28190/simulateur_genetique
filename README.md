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
* **évolution génétique et sélection naturelle** : génomes, mutants individuels dont l'établissement dépend
  de leur avantage local, duplications de gènes, transferts horizontaux, spéciation, extinctions et
  phylogénie. La vie modifie aussi la planète : elle peut oxygéner
  l'atmosphère, piéger le carbone ou verdir les continents.

La simulation se déroule en **deux phases** :

1. **Phase géologique**, par pas de 1 à 10 millions d'années : de la formation de la planète jusqu'à
   l'apparition de la vie, ou jusqu'à sa destruction si la vie n'apparaît jamais.
2. **Phase temps réel**, si la vie apparaît : la planète est suivie mois après mois, avec ses saisons. Le
   climat, les éruptions, l'atmosphère, les courants et les populations vivantes (générations, mutations,
   sélection) évoluent à chaque pas d'un mois. Cette phase dure le nombre d'années demandé, s'arrête si la vie s'éteint,
   et peut être interrompue à tout moment (Ctrl+C) puis reprise.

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
| `--preset rapide/standard/fin` | compromis entre résolution et temps de calcul (voir ci-dessous) |
| `--star-mass M` | masse de l'étoile, en masses solaires (0,6 à 1,4 pour des durées raisonnables ; au-delà de 8, supernova) |
| `--orbit A` | distance visée du disque d'embryons, en UA |
| `--max-time T` | durée maximale simulée, en millions d'années (14 000 par défaut) |
| `--water F` | impose la fraction massique d'eau (par exemple 0.0005) |
| `--obliquity D` | impose l'inclinaison de l'axe, en degrés |
| `--embryos N` | nombre d'embryons planétaires au départ de l'accrétion |
| `--grid 48x96` | résolution de la grille de surface |
| `--out DOSSIER` | dossier de sortie (par défaut `sorties/planete_<graine>`) |
| `--annees N` | années simulées en temps réel après l'apparition de la vie (100 par défaut) |
| `--pas-mois X` | pas de temps de la phase temps réel, en mois (1 par défaut) |
| `--pas-annees X` | pas de temps de la phase temps réel, en années (au plus 5) ; remplace `--pas-mois` |
| `--duree-max M` | arrête proprement la phase temps réel après M minutes de calcul |
| `--continuer DOSSIER` | reprend la phase temps réel sauvegardée dans `DOSSIER`, pour `--annees` de plus |
| `--vie-geologique` | pas de phase temps réel : la vie évolue sur les temps géologiques (ancien mode) |
| `--no-animation` | ne produit pas le GIF animé |
| `--quiet` | n'affiche que le résumé final |

Ordres de grandeur du temps de calcul pour toute la vie d'une étoile solaire (environ 12 Ga), sur un cœur de
processeur, figures et rapport compris :

| préréglage | grille | durée typique |
|---|---|---|
| `rapide` | 32 × 64 | 1 à 3 minutes |
| `standard` (par défaut) | 48 × 96 | 5 à 10 minutes |
| `fin` | 64 × 128 | 30 minutes à 1 heure (estimation) |

Ces durées valent pour une planète sans vie, ou avec `--vie-geologique`. Quand la vie apparaît, la phase
géologique s'arrête à ce moment (souvent après quelques secondes de calcul), puis la phase temps réel coûte
environ 0,16 seconde par année simulée en `rapide`, avec des pas d'un mois : 10 minutes de calcul
simulent environ 3800 ans.

### La phase temps réel

```bash
python -m simulateur --seed 1 --preset rapide --annees 5000
```

* **Arrêt** : Ctrl+C termine le mois en cours, puis écrit le rapport normalement. `--duree-max 10` arrête
  de même après 10 minutes de calcul.
* **Sauvegarde** : à la fin, l'état complet est sauvegardé dans `etat.pkl`, dans le dossier de sortie.
* **Reprise** : on continue autant d'années que l'on veut, puis le rapport est réécrit :

```bash
python -m simulateur --continuer sorties/planete_1 --annees 10000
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
| `especes.csv` | toutes les espèces apparues : parent, dates, mode de vie, organisation, génome fondateur |
| `resume.json` | résumé, configuration complète et liste des événements |
| `historique_temps_reel.csv` | phase temps réel : séries annuelles (climat, gaz, biomasse, diversité, mutations, traits moyens) |
| `chronique_temps_reel.txt` | phase temps réel : éruptions, impacts, innovations et extinctions, datées en années |
| `etat.pkl` | état sauvegardé pour reprendre la phase temps réel (`--continuer`) |
| `figures/` | cartes (relief, température, courants, pluie, plaques, biomasse), séquence du relief, séries, phylogénie, géophysique, accrétion et animation |

## Ce que l'on observe

Voici le bilan de 16 graines (1 à 16) en préréglage `rapide`, sur les 4 premiers milliards d'années. Les
résultats sur l'évolution de la vie viennent du mode `--vie-geologique` : en temps réel, quelques milliers
d'années ne suffisent pas à voir apparaître de nouveaux métabolismes.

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
  genetics.py     génomes binaires, carte génotype-phénotype, mutations
  biosphere.py    écologie, sélection, spéciation, phylogénie, rétroactions sur la planète
  names.py        noms générés pour la planète, les continents et les espèces
  events.py       chronique et séries temporelles
  simulation.py   boucle principale qui couple tous les modules (phase géologique)
  realtime.py     phase temps réel : pas d'un an, climat transitoire, éruptions, populations
  viz.py          figures Matplotlib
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
* la détection des ensembles autocatalytiques et la génétique ;
* la sélection naturelle, les vésicules, la fixation des mutants et le premier génome chimique ;
* une simulation complète et reproductible, la génération du rapport, et le passage en temps réel avec
  sauvegarde et reprise.

## Limites

C'est un modèle de planète « en entier » qui tourne sur un ordinateur portable : chaque processus est
paramétré, souvent à l'échelle de la cellule (plusieurs centaines de kilomètres) et du pas de temps
(un à dix millions d'années). Le simulateur cherche à reproduire les grands mécanismes et leurs ordres de
grandeur, pas les détails. Par exemple :

* le climat est une moyenne annuelle, sans saisons ni météo ;
* en temps réel, ce qui évolue en millions d'années (continents, manteau, étoile) est gelé ;
* en temps réel, les grandes innovations (nouveaux métabolismes) demandent des millions d'années : elles
  sont hors d'atteinte en quelques milliers d'années simulées. On y voit surtout l'adaptation des
  populations à leur environnement ;
* l'océan est une seule couche ;
* la génétique est abstraite : des gènes de 16 bits, pas de l'ADN ;
* la chimie prébiotique utilise un alphabet de deux lettres.

Ces choix sont discutés dans la documentation des modèles.

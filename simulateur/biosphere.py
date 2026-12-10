"""Biosphère : évolution génétique et sélection naturelle sur une planète vivante.

Représentation
--------------
* La vie est un ensemble de **souches** (génotypes) ; chaque souche a un génome
  binaire (voir ``genetics``) et une biomasse dans chaque cellule de la grille :
  tableau ``B[souche, cellule]``.
* Les souches sont regroupées en **espèces** : une souche fonde une nouvelle
  espèce quand son génome s'écarte de plus de ``SPECIATION_BITS`` bits du
  fondateur de son espèce. On garde la phylogénie complète des espèces.

Écologie (rien n'est imposé, tout découle du phénotype et de l'environnement)
-------------------------------------------------------------------------------
Chaque cellule offre des **ressources** :

* ``H2`` : énergie chimique (sources hydrothermales, H2 volcanique dissous) —
  exploitée par chimiolithotrophie et méthanogenèse ;
* ``lumière`` : énergie solaire × nutriments (remontées d'eau, apports des
  rivières, altération) — exploitée par la photosynthèse anoxygénique (PS-I
  seul, il faut un donneur d'électrons : fer ferreux, H2) ou oxygénique
  (PS-I + PS-II, l'eau suffit, libère de l'O2) ;
* ``matière organique`` : produite par les autotrophes (et un peu par la chimie
  abiotique) — exploitée par les hétérotrophes, beaucoup plus efficacement par
  respiration aérobie quand il y a de l'O2.

La part de chaque ressource revenant à une souche est proportionnelle à sa
biomasse × son efficacité × sa tolérance à l'environnement local
(température, UV, O2 toxique, dessiccation sur les terres, coûts métaboliques).
Itérée à chaque pas, cette compétition est une dynamique de réplicateur : les
souches les plus adaptées localement remplacent les autres — c'est la
**sélection naturelle**. Les **mutations** (et transferts horizontaux de
gènes) créent sans cesse de nouvelles souches ; la plupart disparaissent, de
rares sont meilleures et envahissent.

Rétroactions sur la planète : enfouissement de carbone organique (source
d'O2), production de méthane, consommation d'H2, végétation terrestre (albédo
et altération des roches).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from math import comb

from . import genetics as gen
from .biochem import ACTIVE_MIN, Biochemistry
from .lineage import LineageBook, describe_mutation
from .morphology import (MAX_MODULES, MOD_DEV, MOD_FIELDS, MOD_FLAGS, MOD_POS, MOD_ANGLE, MOD_POWER, MOD_SIZE,
                         MOD_TYPE, N_ORGAN_TYPES, QUANT_FIELDS, body_functions, plural)
from .names import NameGenerator

SPECIATION_BITS = 12        # écart génétique (traits + gènes actifs) qui fonde une nouvelle espèce
MUTANT_BIOMASS = 1e-4       # biomasse d'une lignée mutante qui vient de s'établir (dans sa cellule)
P_DUP = 0.05                # part des mutations qui dupliquent un gène
P_DEL = 0.03                # part des mutations qui suppriment un gène
P_HGT = 0.03                # part des mutations qui sont des transferts horizontaux de gènes
P_BIRTH = 0.01              # part des mutations qui créent un gène à partir d'ADN non codant
K_TUNNEL = 8                # mutations simultanées au plus pour entrer dans le rayon d'activité d'une cible
MAX_STABLE_ROUNDS = 20      # manches de balayages sélectifs au plus par pas stable
ROUND_MIN_S = 0.01          # avantage minimal d'une mutation pour relancer une manche
Q_BACTERIA = 10.0           # consommation de substrat d'une bactérie [mol/(m³·s)]
VASCULAR_GAIN = 3000.0      # facteur de raccourcissement des distances par un système de transport complet
A_PRED = 10.0               # pression de prédation par unité de biomasse de prédateurs
EPS_MAX = 0.4               # rendement maximal de transfert proie → prédateur
EPS_BASE = 0.1              # rendement de transfert sans métabolisme organique (briques de la proie)
PRED_MAX = 0.5              # gain maximal d'un prédateur par génération (satiété), relatif à sa biomasse
B_REFUGE = 0.05             # biomasse en dessous de laquelle une proie devient difficile à trouver
DETRITUS_YIELD = 0.25       # rendement de la phagocytose de matière organique en particules
TUNNEL_FIRST = 6            # premières mutations (neutres ou nuisibles) explorées par lignée et par manche
TUNNEL_SAMPLE = 24          # secondes mutations tirées au hasard (en plus de celles du même élément)
TUNNEL_DEFENSIVE = 0.5      # part des premières mutations tirées uniformément (échantillonnage défensif)
S1_MAX = 0.1                # coût maximal d'une première mutation pour un franchissement de col
GENE_COST_SILENT = 1e-6     # coût d'un gène silencieux chez une bactérie (copie de l'ADN seulement)
MAX_BESTIARY = 24          # organismes dessinés au plus dans le bestiaire
MAX_BIOGRAPHIES = 12        # vies d'individus racontées au plus pendant une simulation
PART_FRACTION = 0.3         # part de la matière organique libérée sous forme de particules (cellules mortes)
TRAIT_LOW_BITS = 4          # bits de poids faible des traits non évalués (effet négligeable)
MODULE_LOW_BITS = 8         # idem pour les champs des organes
ORGAN_DRAFTS = 3            # ébauches d'organe évaluées par type et par lignée
P_ORGAN_BIRTH = 0.002       # part des mutations qui font naître un organe (un repli, un bourgeon de tissu)
GENE_COST = 3e-4            # coût relatif d'un gène exprimé chez une bactérie (transcription ; Lynch et Marinov 2015)
COMPONENT_COST = 0.01       # coût d'une protéine pleinement exprimée (~1 % des ressources de la cellule)
ASSIM_YIELD = 0.15          # rendement de l'assimilation directe de matière organique (sans enzyme)
ORG_FRACTION = 0.3          # part de la production primaire disponible comme matière organique
RECYCLE = 0.5               # part des produits biologiques disponibles au pas suivant
PRODUCT_KEYS = ("CH4", "Fe", "S", "SO4", "Fe3", "O2", "org")
BIOMASS_KG_PER_M2 = 0.01    # biomasse 1 (unité interne) = 10 g/m², ordre de grandeur du plancton marin
P_EARTH_REF = 0.12          # productivité oxygénique « terrestre » (unités internes), calibrée
ORG_BURIAL_EARTH = 1.0e19   # mol C/Myr enfouis sur Terre aujourd'hui
CH4_BIO_EARTH = 3.0e19      # mol CH4/Myr (méthanogenèse sur la matière organique)


@dataclass
class BioEnv:
    """Environnement vu par la biosphère (tableaux aplatis sur les cellules)."""
    T: np.ndarray
    ocean: np.ndarray
    land: np.ndarray
    sea_ice: np.ndarray
    snow: np.ndarray
    insolation: np.ndarray
    precip: np.ndarray
    vents: np.ndarray
    upwelling: np.ndarray
    coast: np.ndarray
    f_o2: float
    p_h2: float
    uv: float
    weathering_rel: float
    h2_supply: float          # mol/Myr (volcans + serpentinisation)
    reductant: float
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    p_co2: float = 1e-3       # bar
    p_ch4: float = 0.0        # bar
    so2_rel: float = 1.0      # dégazage de soufre volcanique, relatif à la Terre
    gravity: float = 9.81     # gravité de surface [m/s²] (porter son poids sur la terre ferme)


def _onehot(idx, n):
    """Matrice (n, len(idx)) qui somme les lignes d'un tableau par groupe."""
    m = np.zeros((n, len(idx)), dtype=np.float32)
    m[idx, np.arange(len(idx))] = 1.0
    return m


@dataclass
class Species:
    sid: int
    name: str
    parent: int | None
    born: float
    founder: object           # génome fondateur (genetics.Genome)
    guild: str
    traits: dict
    extinct: float | None = None
    peak_biomass: float = 0.0
    peak_cells: int = 0
    complexity: str = "unicellulaire"


@dataclass
class BioReport:
    total_biomass: float = 0.0
    productivity_rel: float = 0.0
    oxygenic_rel: float = 0.0
    n_strains: int = 0
    n_species: int = 0
    n_species_total: int = 0
    extinctions: int = 0
    originations: int = 0
    guild_biomass: dict = field(default_factory=dict)
    land_cover: float = 0.0
    fluxes: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    mean_traits: dict = field(default_factory=dict)
    dominant: str = ""
    alive: bool = True
    mutants_tried: int = 0
    mutants_established: int = 0
    generations: float = 0.0       # générations par an, moyenne pondérée par la biomasse
    individuals: float = 0.0       # nombre total d'individus


class Biosphere:
    def __init__(self, grid, rng: np.random.Generator, names: NameGenerator, *, max_strains=220,
                 substep_myr=0.5, mutants_per_myr=30, mut_parents=10, mut_cells=6, stable_rounds=MAX_STABLE_ROUNDS):
        self.grid = grid
        self.rng = rng
        self.names = names
        self.biochem = Biochemistry(rng)
        # modes de vie possibles sur cette planète : ses métabolismes, plus l'assimilation directe
        self.guild_names = [r.name for r in self.biochem.reactions] + ["assimilation de matière organique"]
        self._prod = None                     # produits biologiques du pas précédent (recyclage)
        self.react_production = np.zeros(self.biochem.n_reactions)
        self.max_strains = int(max_strains)
        self.mut_parents = int(mut_parents)
        self.mut_cells = int(mut_cells)
        self.stable_rounds = int(stable_rounds)
        self.substep = float(substep_myr)          # durée d'un sous-pas biologique [Ma]
        self.tries_per_myr = int(mutants_per_myr)  # mutants individuels tirés par Ma
        self.mut_tried = 0
        self.mut_established = 0
        self._eff = None
        self._cell_area = None       # aires des cellules [m²], fixées par set_cell_area
        C = grid.size
        self.C = C
        self.genomes: list = []
        self.B = np.zeros((0, C), dtype=np.float32)
        self.strain_species: list[int] = []
        self.strain_born: list[float] = []
        self.strain_lineage: list[int] = []
        self.lineages = LineageBook()
        self.founding_story = None     # récit de la première population (individu par individu)
        self.biographies: list = []    # vies d'individus suivies
        self._pending_bio: list = []   # biographies à écrire à la fin du pas (souche, titre)
        self._env_last = None
        self.species: dict[int, Species] = {}
        self.next_sid = 0
        self.weights = grid.weights.ravel()
        self.transitions: dict[str, float] = {}
        self.refuge = None
        self.f_o2 = 0.0           # fraction d'O2 du dernier pas (classement des nouvelles espèces)
        self.alive = False
        self.extinct_time = None
        self.last_alive_species = 0
        self.vegetation = np.zeros(C)
        self.guild_map = np.full(C, -1, dtype=np.int16)
        self.history_species: list[tuple] = []
        self._ph = None
        self.last_kill = 0.0          # fraction de la biomasse tuée par la dernière catastrophe

    # =================================================================== origine
    def seed(self, t, cell, kind, T_site, sequences, env: BioEnv, expression=0.1):
        """Première cellule vivante : la vésicule qui a enfermé un réseau autocatalytique.

        Son génome est entièrement tiré des polymères du réseau (A = 0, B = 1) : quatre gènes de
        128 bits sans activité (une séquence au hasard n'a presque aucune chance d'être une enzyme). Trois grandeurs seulement viennent de son
        lieu de naissance, parce qu'elles y sont mesurées :
        * son optimum thermique est la température de l'habitat où elle vit ;
        * sa taille est celle d'une vésicule, microscopique ;
        * sa capacité à se nourrir de molécules organiques abiotiques (hétérotrophie) est
          l'expression de son réseau, c'est-à-dire la part de la nourriture qu'il transforme.
        Tout métabolisme plus efficace devra être découvert par mutation et sélection.
        """
        rng = self.rng
        g = gen.genome_from_sequences(sequences, rng)
        cell = self._seed_cell(cell, kind, env)
        T_hab = float(self.effective_T(env)[cell])
        g.traits[gen.T_OPT] = gen.gray_encode((T_hab - 240.0) / 160.0)
        g.traits[gen.HETERO] = gen.gray_encode(float(np.clip(expression, 0.05, 1.0)))
        # une vésicule est microscopique : la première cellule a la taille d'une bactérie
        g.traits[gen.CELL_SIZE] = gen.gray_encode(0.0)
        g.traits[gen.COLONY] = gen.gray_encode(0.0)
        g.traits[gen.VASCULAR] = gen.gray_encode(0.0)
        g.traits[gen.ELONG] = gen.gray_encode(0.0)
        g.traits[gen.FLAT] = gen.gray_encode(0.0)
        g.traits[gen.NERVE] = gen.gray_encode(0.0)
        self.alive = True
        self.extinct_time = None
        if self._cell_area is None:
            b = np.zeros(self.C)
            b[cell] = 1e-2
            self._add_strain(g, b, t, parent_species=None)
            return self.species[self.strain_species[0]]
        # la première population est simulée cellule par cellule, avec des mutations tirées au hasard
        from .individuals import found_population
        ph0 = gen.decode([g], self.biochem)
        sid0 = self._new_species(g, ph0, 0, t, None)
        lid0 = self.lineages.new(None, t, sid0, cell, "origine", "première cellule", True, g.n_genes)
        genomes, counts, lids, story, hours = found_population(self, g, cell, env, t, self.rng, sid0, lid0)
        self.founding_story = {"t": float(t), "cell": int(cell), "lines": story, "hours": float(hours),
                               "species": self.species[sid0].name}
        alive = np.flatnonzero(counts > 0)
        for k in np.flatnonzero(counts == 0):
            self.lineages.end(lids[int(k)], t)
        if alive.size == 0:
            self.species[sid0].extinct = float(t)
            self.alive = False
            self.extinct_time = t
            return self.species[sid0]
        sel = [genomes[int(k)] for k in alive]
        mass = gen.decode(sel, self.biochem)["mass"]
        rows = np.zeros((alive.size, self.C), dtype=np.float32)
        rows[:, cell] = counts[alive] * mass / (BIOMASS_KG_PER_M2 * self._cell_area[cell])
        self._add_strains(sel, rows, t, [sid0] * alive.size, lids=[lids[int(k)] for k in alive])
        return self.species[sid0]

    def set_cell_area(self, cell_area):
        """Aires des cellules [m²] : nécessaires pour compter les individus."""
        self._cell_area = np.asarray(cell_area, dtype=float).ravel()

    def _seed_cell(self, cell, kind, env):
        """Cellule où la première population s'installe : un habitat proche du site d'origine.

        Une protocellule de source hydrothermale rejoint la source la plus active du voisinage.
        Si le site n'est plus habitable (plancher émergé, eau gelée), elle gagne l'habitat
        tempéré le plus proche.
        """
        T_eff = self.effective_T(env)
        ocean = env.ocean.astype(bool)
        suitable = (T_eff > 250.0) & (T_eff < 390.0)
        suitable &= ocean if kind == "vent" else (ocean | env.land.astype(bool))
        if not suitable.any():
            return cell
        near = np.zeros(self.C, dtype=bool)
        near[cell] = True
        for _ in range(5):
            near = self.grid.dilate(near.reshape(self.grid.shape), 2).ravel()
            if (near & suitable).any():
                break
        near &= suitable
        if not near.any():
            near = suitable
        idx = np.flatnonzero(near)
        if kind == "vent" and (env.vents[idx] > 0).any():
            return int(idx[np.argmax(env.vents[idx])])
        if suitable[cell]:
            return cell
        return int(idx[np.argmin(np.abs(T_eff[idx] - 300.0))])

    # ================================================================ utilitaires
    @staticmethod
    def effective_T(env):
        """Température des habitats : les champs hydrothermaux offrent des niches chaudes."""
        return env.T + np.where(env.ocean, 35.0 * np.clip(env.vents, 0.0, 1.0), 0.0)

    def _classify(self, ph, i, f_o2=None):
        """Mode de vie : le métabolisme qui rapporte le plus d'énergie (ou l'assimilation de matière
        organique quand aucun métabolisme n'est actif). Indice dans ``self.guild_names``."""
        score = ph["react"][i] * self.biochem.yields
        k = int(np.argmax(score)) if score.size else 0
        if score.size == 0 or score[k] < 0.01:
            return self.biochem.n_reactions
        return k

    def _traits(self, ph, i):
        out = {k: float(v[i]) for k, v in ph.items() if np.ndim(v) == 1}
        out["oxygenic"] = float(ph["react"][i, self.biochem.oxygenic])
        out["metabolism"] = self._classify(ph, i)
        return out

    def _functional(self, genome):
        """Génome réduit à ses gènes actifs : la dérive des gènes sans fonction ne fait pas d'espèce."""
        ex = genome.expressed
        if len(ex) == 0:
            return gen.Genome(genome.traits, ex, genome.modules)
        act = self.biochem.gene_activity(ex).max(axis=1)
        return gen.Genome(genome.traits, ex[act >= ACTIVE_MIN], genome.modules)

    def _new_species(self, genome, ph, j, t, parent):
        sid = self.next_sid
        self.next_sid += 1
        traits = self._traits(ph, j)
        k = traits["metabolism"]
        name = f"{self.names.genus()} {self._epithet(k, traits)}"
        self.species[sid] = Species(sid, name, parent, float(t), genome.copy(), self.guild_names[k], traits,
                                    complexity=self.organization(ph, j))
        return sid

    def _epithet(self, k, traits):
        if k >= self.biochem.n_reactions:
            return "assimilans" if traits.get("T_opt", 300.0) < 335.0 else "thermoassimilans"
        r = self.biochem.reactions[k]
        if r.kind == "photo" and traits.get("desicc", 0.0) > 0.6:
            return "terrestris"
        return r.epithet(traits.get("T_opt", 300.0))

    def _add_strain(self, genome, biomass, t, parent_species, lineage=None):
        return self._add_strains([genome], np.asarray(biomass, dtype=np.float32)[None, :], t, [parent_species],
                                 None if lineage is None else [lineage])

    def _add_strains(self, genomes, biomass, t, parent_species, lineage=None, lids=None):
        """Ajoute des souches ; une souche trop éloignée du fondateur de son espèce en fonde une nouvelle."""
        n_new_sp = 0
        sids = []
        ph = gen.decode(list(genomes), self.biochem)
        for j, (g, psid) in enumerate(zip(genomes, parent_species)):
            if psid is None:
                sid = self._new_species(g, ph, j, t, None)
                n_new_sp += 1
            else:
                sp = self.species[psid]
                if gen.distance(self._functional(g), self._functional(sp.founder)) >= SPECIATION_BITS:
                    sid = self._new_species(g, ph, j, t, psid)
                    n_new_sp += 1
                else:
                    sid = psid
            sids.append(sid)
        self.genomes.extend(g.copy() for g in genomes)
        biomass = np.asarray(biomass, dtype=np.float32)
        for j, (g, sid) in enumerate(zip(genomes, sids)):
            if lids is not None:
                self.strain_lineage.append(int(lids[j]))
                continue
            par, kind, text, major = lineage[j] if lineage is not None else (None, "origine",
                                                                              "première cellule", True)
            self.strain_lineage.append(self.lineages.new(par, t, sid, int(np.argmax(biomass[j])), kind, text,
                                                         major, g.n_genes))
        self.B = np.vstack([self.B, biomass])
        self.strain_species.extend(sids)
        self.strain_born.extend([float(t)] * len(sids))
        self._ph = None
        return n_new_sp

    def _remove(self, keep_mask, t):
        keep_mask = np.asarray(keep_mask, dtype=bool)
        dead_species = set(self.strain_species[i] for i in np.flatnonzero(~keep_mask))
        self.genomes = [g for g, k in zip(self.genomes, keep_mask) if k]
        self.B = self.B[keep_mask]
        self.strain_species = [s for s, k in zip(self.strain_species, keep_mask) if k]
        self.strain_born = [s for s, k in zip(self.strain_born, keep_mask) if k]
        for lid, k in zip(self.strain_lineage, keep_mask):
            if not k:
                self.lineages.end(lid, t)
        self.strain_lineage = [s for s, k in zip(self.strain_lineage, keep_mask) if k]
        alive_species = set(self.strain_species)
        n_ext = 0
        for sid in dead_species:
            if sid not in alive_species and self.species[sid].extinct is None:
                self.species[sid].extinct = float(t)
                n_ext += 1
        self._ph = None
        return n_ext

    def phenotypes(self):
        if self._ph is None:
            self._ph = gen.decode(self.genomes, self.biochem)
        return self._ph

    # ============================================================ écologie (helpers)
    def _context(self, env: BioEnv) -> dict:
        """Environnement chimique de chaque cellule pendant le pas.

        * **Donneurs d'électrons** (débits) : H2 (sources hydrothermales, H2 volcanique dissous), méthane
          (sources, méthane de l'air), fer ferreux (sources ; océan anoxique), sulfure (sources, soufre
          volcanique), lumière × nutriments ; plus ce que la biosphère a produit au pas précédent
          (le méthane des méthanogènes nourrit les méthanotrophes, le sulfure des sulfato-réducteurs…).
        * **Accepteurs** (disponibilité de 0 à 1) : CO2, O2 (air et production locale), sulfate (soufre
          volcanique oxydé, altération oxydante, production biologique), fer ferrique.
        * **Carbone** pour qui ne fixe pas le CO2 : la matière organique disponible.
        """
        f_o2 = max(env.f_o2, 0.0)
        ocean = env.ocean.astype(bool)
        land = env.land.astype(bool) & ~ocean
        C = self.C
        light = np.clip(env.insolation / 340.0, 0.0, 2.0)
        light = np.where(ocean, light * (1.0 - 0.9 * np.clip(env.sea_ice, 0, 1)),
                         light * (1.0 - np.clip(env.snow, 0, 1)))
        nut_glob = 0.3 + 0.7 * min(env.weathering_rel, 1.5) / 1.5
        nutrient = np.clip(0.12 + 0.6 * env.upwelling + 0.35 * env.coast, 0.0, 1.0) * nut_glob
        water_av = np.clip(env.precip / 0.8, 0.0, 1.0)
        h2_glob = float(np.clip(env.h2_supply / 1e19, 0.0, 2.0))
        vents = np.clip(env.vents, 0.0, 3.0)
        anox = float(np.exp(-f_o2 / 1e-5))
        o2_av = f_o2 / (f_o2 + 2e-3)
        so2 = float(np.clip(env.so2_rel, 0.0, 3.0))
        prod = self._prod if self._prod is not None and self._prod["CH4"].shape[0] == C else \
            {k: np.zeros(C) for k in PRODUCT_KEYS}
        z = np.zeros(C)
        R = {
            "H2": np.where(ocean, 0.25 * vents + 0.04 * h2_glob, 0.0),
            "CH4": np.where(ocean, 0.02 * vents + 0.3 * min(env.p_ch4 / 1e-3, 1.0), 0.0) + RECYCLE * prod["CH4"],
            "Fe": np.where(ocean, 0.15 * vents + 0.05 * anox, 0.0) + RECYCLE * prod["Fe"],
            "S": np.where(ocean, 0.08 * vents + 0.02 * so2, 0.0) + RECYCLE * prod["S"],
            "light": np.where(ocean, light * nutrient, np.where(land, 0.8 * light * water_av * nut_glob, 0.0)),
        }

        def sat(x, k):
            return x / (x + k)

        x_so4 = np.where(ocean, 0.02 * so2 + 0.3 * o2_av, 0.3 * o2_av) + RECYCLE * prod["SO4"]
        x_fe3 = np.where(ocean, 0.01 + 0.3 * o2_av, 0.3 * o2_av) + RECYCLE * prod["Fe3"]
        fA = {
            "CO2": np.full(C, env.p_co2 / (env.p_co2 + 1e-5)),
            "O2": np.clip(o2_av + 0.5 * sat(prod["O2"], 0.05), 0.0, 1.0),
            "SO4": sat(x_so4, 0.1),
            "Fe3": sat(x_fe3, 0.1),
        }
        fD = {"H2O": np.ones(C), "H2": sat(R["H2"], 0.02), "Fe": sat(R["Fe"], 0.02), "S": sat(R["S"], 0.02)}
        R_abio = np.where(ocean, 0.01 * min(env.reductant, 2.0) + 0.03 * vents, 0.0)
        org_prev = R_abio + prod["org"]
        T_eff = self.effective_T(env)
        fC = sat(org_prev, 0.02)
        # Diffusion : produit D × C [mol/(m·s)] de chaque substance, qui fixe la taille qu'un organisme
        # peut atteindre sans être affamé en son centre. Dans l'eau, D ≈ 2e-9 m²/s et C suit la loi de
        # Henry ; sur terre, les gaz diffusent dans l'air (D ≈ 2e-5 m²/s, C = p / RT), 10⁴ à 10⁵ fois mieux.
        D_W, D_AIR = 2e-9, 2e-5
        c_air = 1e5 / (8.314 * 288.0)                        # mol/m³ par bar
        o2_loc = f_o2 + 0.2 * sat(prod["O2"], 0.05)           # O2 produit sur place par les photosynthétiseurs
        anoxf = np.exp(-o2_loc / 1e-5)

        def gas(henry, p, extra=0.0):
            return np.where(land, D_AIR * c_air * p, D_W * (henry * p + extra))

        DC = {
            "O2": gas(1.3, o2_loc),
            "CO2": gas(34.0, env.p_co2),
            "H2": gas(0.78, env.p_h2, 0.5 * vents),
            "CH4": gas(1.4, env.p_ch4, 0.1 * vents + 0.05 * sat(prod["CH4"], 0.1)),
            "Fe": D_W * (0.05 * anoxf + 0.5 * vents + 0.05 * sat(prod["Fe"], 0.1)),
            "S": D_W * (0.01 * so2 + 0.5 * vents + 0.05 * sat(prod["S"], 0.1)),
            "SO4": D_W * 28.0 * x_so4 / 0.32,
            "Fe3": D_W * 1e-3 * (0.1 + x_fe3),
            "org": D_W * 0.05 * fC,
            # nutriments dissous (≈ 1 µM de phosphate là où ils abondent) ; sur terre, l'eau du sol
            "nut": D_W * 1e-3 * np.where(ocean, nutrient, nut_glob * water_av) + 1e-30,
            "H2O": np.full(C, 1.0),
            "light": np.full(C, 1.0),
        }
        return {
            "f_o2": f_o2, "o2_av": o2_av, "ocean": ocean, "land": land, "nut_glob": nut_glob, "uv": env.uv,
            "R": R, "fA": fA, "fD": fD, "R_abio": R_abio, "fC": fC, "DC": DC,
            "T_eff": T_eff, "T_bad": (T_eff < 235.0) | (T_eff > 400.0),
            "g": self._set_env_scalars(env, light, ocean | land),
            # lumière moyenne des habitats (pour la vue)
            "light_mean": float(np.mean(light[ocean | land])) if (ocean | land).any() else 1.0,
            # toxicité de l'O2 par cellule : les sources hydrothermales (fluides réduits) restent des refuges
            "o2_cell": f_o2 * np.where(ocean, 1.0 - 0.97 * np.clip(env.vents, 0.0, 1.0), 1.0),
            "R_h2_tot": R["H2"],
        }

    def _set_env_scalars(self, env, light, hab):
        self._g = float(getattr(env, "gravity", 9.81))
        self._light = float(np.mean(light[hab])) if hab.any() else 1.0
        return self._g

    @staticmethod
    def _ctx_cells(ctx: dict, cells) -> dict:
        """Contexte restreint à quelques cellules (évaluation rapide de nombreux mutants)."""
        out = dict(ctx)
        for k in ("ocean", "land", "R_abio", "fC", "T_eff", "T_bad", "o2_cell", "R_h2_tot"):
            out[k] = ctx[k][cells]
        for k in ("R", "fA", "fD", "DC"):
            out[k] = {n: v[cells] for n, v in ctx[k].items()}
        return out

    def _efficiency(self, ph: dict, ctx: dict) -> dict:
        """Efficacité de chaque souche sur chaque ressource (« canal ») et dans chaque cellule : (S, C).

        Pour un canal (un donneur d'électrons, ou la lumière), l'efficacité est la somme, sur les
        métabolismes de la souche qui l'utilisent, de : activité × rendement énergétique × disponibilité
        de l'accepteur (ou du donneur, pour la photosynthèse), multipliée par la tolérance locale
        (température, UV, O2, dessiccation, coûts). Qui ne fixe pas le carbone doit le trouver dans la
        matière organique. Le canal organique comprend aussi l'assimilation directe (sans enzyme).
        """
        bc = self.biochem
        A = ph["react"].astype(np.float32)
        S = A.shape[0]
        comp = ph["comp"]
        fix = comp[:, bc.fix].astype(np.float32)
        o2_av = ctx["o2_av"]
        ocean, land = ctx["ocean"], ctx["land"]
        a_oxy = A[:, bc.oxygenic]
        a_photo = A[:, [r.index for r in bc.reactions if r.kind == "photo"]].max(axis=1)
        aer = A[:, bc.aerobic] * o2_av
        o2_use = A[:, bc.o2_users].max(axis=1)
        multi = np.clip(np.log2(ph["n_cells"]) / 10.0, 0.0, 1.0)      # 0 pour une cellule seule, 1 dès 1000
        # coût des gènes (Lynch et Marinov 2015) : relatif au budget de la cellule, qui croît avec son volume ;
        # l'expression (transcription) d'un gène pèse ∝ V^-½, la simple copie de son ADN ∝ 1/V
        vol_rel = (ph["cell_radius"] / gen.CELL_RADIUS_MIN) ** 3
        n_sil = ph.get("n_silent", np.zeros_like(ph["n_genes"]))
        cost = (GENE_COST * ph["n_genes"] / np.sqrt(vol_rel) + GENE_COST_SILENT * n_sil / vol_rel
                + COMPONENT_COST * comp.sum(axis=1)
                + 0.08 * ph["uv_prot"] + 0.10 * ph["desicc"] + 0.06 * ph["o2_tol"]
                + 0.05 * ph["dispersal"] + 0.04 * ph["mutrate"] + 0.05 * ph["hetero"]
                # être à la fois photosynthétique et prédateur coûte cher (mixotrophie)
                + 0.3 * ph["hetero"] * a_oxy + 0.05 * ph["phago"] * a_photo
                # un corps de plusieurs cellules : matrice d'adhésion, différenciation ; un système de
                # transport interne (circulation, vaisseaux) n'existe que dans un corps multicellulaire
                + 0.03 * multi + 0.15 * ph["vascular"] * multi)
        # forme du corps et organes (voir morphology) : coûts, branchies, lumière captée, support du poids
        prot = {"photo": comp[:, bc.photoreceptor], "contract": comp[:, bc.contractile],
                "biomin": comp[:, bc.biomin]}
        morph = body_functions(ph, prot, g=ctx.get("g", 9.81), light=ctx.get("light_mean", 1.0))
        cost = cost + morph["cost"]
        f_cost = np.clip(1.0 - cost, 0.05, 1.0)
        # Limite de diffusion : un corps de rayon R consomme ∝ R³ mais ne reçoit ∝ R ; au-delà de la
        # longueur R_d = √(6 D C / q), son centre manque de substrat. q, la consommation par volume, baisse
        # avec la masse (loi de Kleiber, q ∝ M^-¼). Un système de transport interne raccourcit les distances.
        q = Q_BACTERIA * (ph["mass"] / 1e-15) ** -0.25
        transport = (1.0 + VASCULAR_GAIN * ph["vascular"] ** 2 * multi) * morph["gills"]
        R_eff = np.maximum(ph["cell_radius"], ph["body_radius"] / transport)
        k_diff = (R_eff ** 2 * q / 6.0)[:, None]                      # f = 1 / (1 + k / (D C))
        DC = ctx["DC"]

        subst_cache = {}
        n_cells_ctx = len(ctx["ocean"])

        def f_diff(subst):
            # les nutriments (phosphate, azote) ne sont consommés qu'au centième du carbone (rapport de
            # Redfield) : leur demande par volume est cent fois plus faible
            if subst in subst_cache:
                return subst_cache[subst]
            dc = np.maximum(DC[subst], 1e-30) * (100.0 if subst == "nut" else 1.0)
            out_f = np.ones((k_diff.shape[0], n_cells_ctx), dtype=np.float32)
            # on ne calcule que pour les organismes que la diffusion gêne quelque part (> 0,1 %)
            rows = np.flatnonzero(k_diff[:, 0] > 1e-3 * float(dc.min()))
            if rows.size:
                out_f[rows] = 1.0 / (1.0 + k_diff[rows] / dc[None, :])
            subst_cache[subst] = out_f
            return out_f

        fdiff_cache = {}

        def fd(r):
            """Facteur de diffusion d'une réaction : son substrat le plus limitant."""
            if r.kind == "chemo":
                key = (r.donor, r.acceptor)
            elif r.kind == "photo":
                key = ("CO2", "nut")
            else:
                key = ("org",)
            if key not in fdiff_cache:
                fdiff_cache[key] = np.minimum.reduce([f_diff(x) for x in key]) if len(key) > 1 else f_diff(key[0])
            return fdiff_cache[key]
        f_size = 1.0
        # qui manipule l'O2 (photosynthèse oxygénique, respiration) a des défenses contre lui
        tol = 1.0 - (1.0 - ph["o2_tol"]) * (1.0 - 0.85 * o2_use) * (1.0 - 0.6 * a_oxy)
        f_tox = np.exp(-(ctx["o2_cell"][None, :] / 2e-3) * ((1.0 - tol) ** 2)[:, None])
        # sous quelques centimètres de sédiment, le fond marin reste anoxique partout
        f_tox = np.where(ocean[None, :], np.maximum(f_tox, 0.03), f_tox)
        nut_glob = ctx["nut_glob"]
        f_strain = f_cost * f_size * (0.85 + 0.3 * ph["nutrient"] * (1 - nut_glob))
        uvp = ph["uv_prot"]
        # un grand corps se protège lui-même : il perd son eau moins vite (rapport surface / volume) et ses
        # couches externes font écran aux UV
        big = (ph["body_radius"] / (ph["body_radius"] + 1e-3)).astype(np.float32)
        dry = 1.0 - (1.0 - ph["desicc"]) * (1.0 - big)
        uv_exp = (1.0 - uvp) * (1.0 - 0.8 * big)
        hab_oc = np.exp(-0.4 * ctx["uv"] * uv_exp)
        hab_land = dry ** 3 * np.exp(-4.0 * ctx["uv"] * uv_exp) * morph["land_support"]
        Tc = ctx["T_eff"][None, :]
        theta = np.exp(-((Tc - ph["T_opt"][:, None]) / ph["T_width"][:, None]) ** 2)
        theta *= (1.0 - 0.4 * (ph["T_width"][:, None] - 4.0) / 36.0)
        hab = np.where(ocean[None, :], hab_oc[:, None], np.where(land[None, :], hab_land[:, None], 0.0))
        F = (theta * hab * f_strain[:, None] * f_tox).astype(np.float32)
        F[:, ctx["T_bad"]] = 0.0
        # carbone : fixé par la souche, ou pris dans la matière organique
        carb = (fix[:, None] + (1.0 - fix[:, None]) * ctx["fC"][None, :]).astype(np.float32)
        out = {}
        for ch in bc.channels:
            idx = [r.index for r in bc.reactions if r.channel == ch]
            e = np.zeros_like(F)
            for ri in idx:
                r = bc.reactions[ri]
                if r.kind == "chemo":
                    fac = ctx["fA"][r.acceptor]
                elif r.kind == "photo":
                    fac = ctx["fD"][r.donor]
                elif r.kind == "pump":
                    fac = ctx["fC"]          # énergie seulement : le carbone vient de la matière organique
                else:
                    fac = np.ones_like(ctx["fC"])
                term = A[:, ri:ri + 1] * (r.yield_ * fac)[None, :].astype(np.float32) * fd(r)
                if r.kind in ("photo", "pump"):
                    # un gros corps s'ombrage lui-même : seule sa surface éclairée travaille
                    term = term * morph["light_capture"].astype(np.float32)[:, None]
                if r.donor not in ("org", "light"):
                    term = term * carb
                e += term
            if ch == "org":
                e += (ASSIM_YIELD * ph["hetero"]).astype(np.float32)[:, None] * f_diff("org")
            out["e_" + ch] = e * F
        # matière organique en particules (cellules mortes, débris) : seule la phagocytose peut l'avaler
        out["e_part"] = (DETRITUS_YIELD * ph["phago"].astype(np.float32)[:, None] * F).astype(np.float32)
        # prédation : capacité à englober (phagocytose), tolérance au milieu. Une proie fournit des briques
        # toutes faites (acides aminés, lipides : rendement de base), et de l'énergie selon le métabolisme
        # qui la digère (la respiration aérobie est bien plus rentable que la fermentation)
        e_org = out["e_org"]
        out["eps"] = (EPS_BASE + (EPS_MAX - EPS_BASE) * e_org / (e_org + 0.5)).astype(np.float32)
        out["logm"] = np.log10(ph["mass"]).astype(np.float32)
        # performances de chasse et de défense, dans le milieu où vit surtout la souche (eau ou terre)
        oc = np.asarray(ctx["ocean"], dtype=np.float64)
        if self.B.shape == (S, oc.size) and S:
            bs = self.B.astype(np.float64)
            wo = np.where(bs.sum(axis=1) > 0, bs @ oc / np.maximum(bs.sum(axis=1), 1e-300), oc.mean())
        else:
            wo = np.full(S, oc.mean() if oc.size else 1.0)
        mix = (lambda w_, l_: wo * morph[w_] + (1.0 - wo) * morph[l_])
        out["m_v"] = mix("v_water", "v_land").astype(np.float32)
        out["m_Rf"] = mix("R_fwd_w", "R_fwd_l").astype(np.float32)
        out["m_Rv"] = mix("R_vig_w", "R_vig_l").astype(np.float32)
        out["m_grasp"] = morph["grasp"].astype(np.float32)
        out["m_bite"] = morph["bite"].astype(np.float32)
        out["m_armor"] = morph["armor"].astype(np.float32)
        out["m_lpmax"] = np.log10(np.maximum(morph["prey_mass_max"], 1e-30)).astype(np.float32)
        out["m_L"] = morph["L"].astype(np.float32)
        # recherche des proies : vitesse et portée de détection, relatives à un organisme de même taille qui
        # n'aurait que des cils et l'odorat
        v_ref = morph["v_cilia"] * wo + np.minimum(0.2 * morph["L"], 0.02) * (1 - wo)
        sigma = np.sqrt(np.maximum(out["m_v"] / np.maximum(v_ref, 1e-12), 0.0)
                        * np.maximum(out["m_Rf"] / np.maximum(morph["R_chem"], 1e-12), 0.0))
        out["m_sigma"] = np.clip(sigma, 0.5, 30.0).astype(np.float32)
        out["pred_w"] = (A_PRED * (ph["phago"] * out["m_sigma"]).astype(np.float32)[:, None] * F).astype(np.float32)
        # parts de chaque métabolisme dans son canal (pour attribuer les produits), assimilation en dernier
        a = np.concatenate([A * bc.yields[None, :], (ASSIM_YIELD * ph["hetero"])[:, None]], axis=1)
        chan = np.concatenate([bc.react_channel, [bc.channels.index("org")]])
        share = np.zeros_like(a)
        for k in range(len(bc.channels)):
            m = chan == k
            tot = a[:, m].sum(axis=1, keepdims=True)
            share[:, m] = np.where(tot > 0, a[:, m] / np.maximum(tot, 1e-30), 0.0)
        photo = np.array([r.kind == "photo" for r in bc.reactions])   # la pompe seule ne verdit pas
        out["share"] = share.astype(np.float32)
        out["fix"] = fix
        out["oxy"] = (A[:, photo].max(axis=1) > 0.3) if photo.any() else np.zeros(S, bool)
        out["oxyfrac"] = share[:, bc.oxygenic]
        return out

    @staticmethod
    def _eff_take(eff: dict, keep) -> dict:
        return {k: v[keep] for k, v in eff.items()}

    @staticmethod
    def _eff_append(eff: dict, new: dict) -> dict:
        return {k: np.concatenate([eff[k], new[k]], axis=0) for k in eff}

    def _disperse(self, B, ph, env, h):
        """Dispersion entre cellules voisines (gène de dispersion) et transport par les courants."""
        S = B.shape[0]
        if S == 0:
            return B
        B = B.astype(np.float32, copy=False)
        rate = np.float32(min(1.0, h / 2.0))
        dcoef = ((0.05 + 0.45 * ph["dispersal"]) * rate).astype(np.float32)[:, None, None]
        nlat, nlon = self.grid.shape
        B3 = B.reshape(S, nlat, nlon)
        nb = np.empty_like(B3)
        nb[:, 1:] = B3[:, :-1]
        nb[:, :1] = B3[:, :1]
        nb[:, :-1] += B3[:, 1:]
        nb[:, -1:] += B3[:, -1:]
        nb += np.roll(B3, 1, axis=2)
        nb += np.roll(B3, -1, axis=2)
        nb *= 0.25
        nb -= B3
        nb *= dcoef
        B3 = B3 + nb
        if env.u is not None:
            vmax = max(float(np.abs(env.u).max()), float(np.abs(env.v).max()), 1e-6)
            k_adv = np.float32(0.2 / vmax) * rate
            ue = (np.clip(env.u, 0, None) * k_adv).astype(np.float32).reshape(1, nlat, nlon)
            uw = (np.clip(-env.u, 0, None) * k_adv).astype(np.float32).reshape(1, nlat, nlon)
            vn = (np.clip(env.v, 0, None) * k_adv).astype(np.float32).reshape(1, nlat, nlon)
            vs = (np.clip(-env.v, 0, None) * k_adv).astype(np.float32).reshape(1, nlat, nlon)
            out = B3 * (ue + uw + vn + vs)
            inc = np.roll(B3 * ue, 1, axis=2) + np.roll(B3 * uw, -1, axis=2)
            inc[:, 1:] += (B3 * vn)[:, :-1]
            inc[:, :-1] += (B3 * vs)[:, 1:]
            B3 = B3 - out + inc
        return B3.reshape(S, self.C)

    def _compete(self, eff, ctx, floor=1e-6):
        """Compétition pour les ressources (dynamique de réplicateur) : c'est la sélection naturelle.

        Pour chaque canal (donneur d'électrons ou lumière), la part revenant à la souche s est
        B_s e_s / Σ B e et son gain vaut part × R × e_s. La matière organique disponible est la
        production des autotrophes (fixateurs de carbone), plus la chimie abiotique.
        """
        B = self.B.astype(np.float32, copy=False)
        bc = self.biochem

        def gain(e, R):
            tot = (B * e).sum(axis=0)
            fac = np.where(tot > 0, R / np.maximum(tot, 1e-30), 0.0).astype(np.float32)
            return B * e * e * fac[None, :], tot

        h, T, Rs = {}, {}, {}
        prod_org = np.zeros(B.shape[1], dtype=np.float32)
        fix = eff["fix"][:, None]
        for ch in bc.channels:
            if ch == "org":
                continue
            R = ctx["R"][ch].astype(np.float32)
            h[ch], T[ch] = gain(eff["e_" + ch], R)
            Rs[ch] = R
            prod_org += (h[ch] * fix).sum(axis=0)
        # matière organique libérée par les producteurs : en partie dissoute, en partie en particules
        R_org = ((1.0 - PART_FRACTION) * ORG_FRACTION * prod_org + ctx["R_abio"]).astype(np.float32)
        h["org"], T["org"] = gain(eff["e_org"], R_org)
        Rs["org"] = R_org
        R_part = (PART_FRACTION * ORG_FRACTION * prod_org).astype(np.float32)
        h["part"], T["part"] = gain(eff["e_part"], R_part)
        Rs["part"] = R_part
        Bn = sum(h.values())
        pred = self._predation(Bn, eff)
        if pred is not None and pred["eaten"] is not None:
            Bn = Bn - pred["eaten"] + pred["gain"]
        if floor > 0:
            Bn[Bn < floor] = 0.0
        self.B = Bn
        return {"h": h, "T": T, "R": Rs, "R_org": R_org, "prod_org": prod_org, "B_prev": B, "B_next": Bn,
                "pred": pred}

    @staticmethod
    def prey_window(log_ratio):
        """Préférence d'un prédateur pour une proie selon le rapport des masses (log10 M_préd / M_proie).

        Un prédateur mange surtout plus petit que lui, avec un optimum vers 1000 fois plus léger (un
        protiste et une bactérie, un poisson et une crevette) ; au-delà de 10⁶, la proie est trop petite
        pour être rentable. Une proie de même taille reste possible mais difficile (bactéries prédatrices).
        """
        L = np.asarray(log_ratio, dtype=np.float32)
        return (np.exp(-((L - 3.0) / 1.5) ** 2) * np.clip((L + 0.5) / 0.5, 0.0, 1.0)).astype(np.float32)

    @staticmethod
    def _prey_available(Bn, lm):
        """Biomasse de proies accessible : un prédateur ne distingue pas les génotypes, mais les proies
        d'une taille donnée (même demi-décade de masse) deviennent difficiles à trouver quand elles sont
        rares (refuge)."""
        bins = np.floor(np.asarray(lm, dtype=np.float64) * 2.0).astype(np.int64)
        ub, inv = np.unique(bins, return_inverse=True)
        same = (_onehot(inv, ub.size) @ Bn)[inv]            # biomasse des organismes de même taille
        return (Bn * same / (same + B_REFUGE)).astype(np.float32)

    @staticmethod
    def _attack(eff, idx=None):
        """Performances de chasse d'un ensemble de souches (vitesse, portée, saisie, morsure, proie max)."""
        sel = (lambda k: eff[k]) if idx is None else (lambda k: eff[k][idx])
        return {"v": sel("m_v"), "Rf": sel("m_Rf"), "grasp": sel("m_grasp"), "bite": sel("m_bite"),
                "lpmax": sel("m_lpmax"), "lm": sel("logm")}

    @staticmethod
    def _defense(eff, idx=None):
        sel = (lambda k: eff[k]) if idx is None else (lambda k: eff[k][idx])
        return {"v": sel("m_v"), "Rv": sel("m_Rv"), "armor": sel("m_armor"), "lm": sel("logm")}

    @classmethod
    def capture(cls, att, dfn):
        """Probabilité qu'une rencontre se termine par une capture, (chasseurs, proies).

        * poursuite : v_c² / (v_c² + (v_p × alerte)²), où l'alerte mesure si la proie détecte le chasseur
          avant d'être détectée (portée de surveillance de la proie / portée de chasse du chasseur) ;
        * tenue : une proie de plus d'un centième de la masse du chasseur doit être saisie (appendices
          qui atteignent la bouche) ;
        * morsure : une carapace résiste d'autant mieux que la mâchoire est faible ;
        * bouche : la proie doit y entrer (taille maximale des proies) ;
        * et la préférence de taille φ (rapport des masses).
        """
        va = np.asarray(att["v"], dtype=np.float64)[:, None]
        vd = np.asarray(dfn["v"], dtype=np.float64)[None, :]
        alert = np.clip(np.asarray(dfn["Rv"], dtype=np.float64)[None, :]
                        / np.maximum(np.asarray(att["Rf"], dtype=np.float64)[:, None], 1e-12), 0.0, 1.5) / 1.5
        p_catch = va ** 2 / (va ** 2 + (vd * alert) ** 2 + 1e-30)
        L = np.asarray(att["lm"], dtype=np.float64)[:, None] - np.asarray(dfn["lm"], dtype=np.float64)[None, :]
        p_hold = np.where(L < 2.0, 0.3 + 0.7 * np.asarray(att["grasp"], dtype=np.float64)[:, None], 1.0)
        p_pierce = 1.0 / (1.0 + np.asarray(dfn["armor"], dtype=np.float64)[None, :]
                          / (0.05 + np.asarray(att["bite"], dtype=np.float64)[:, None]))
        gape = np.clip(1.0 + np.asarray(att["lpmax"], dtype=np.float64)[:, None]
                       - np.asarray(dfn["lm"], dtype=np.float64)[None, :], 0.0, 1.0)
        return (cls.prey_window(L) * p_catch * p_hold * p_pierce * gape).astype(np.float32)

    def _predation(self, Bn, eff):
        """Prédation : chaque prédateur (phagocytose) mange les organismes que sa taille, sa bouche, sa vitesse,
        sa vue et ses appendices lui permettent d'attraper. Fraction de la proie j mangée par génération :
        κ_j = 1 − exp(−P_j), où la pression P_j = Σ_i c_ij w_i B_i additionne les prédateurs i qui la ciblent
        (c_ij : préférence de taille × probabilité de capture, voir ``capture``). Le prédateur gagne ε × ce qu'il
        a mangé.

        Les prédateurs semblables (même classe de masse, de bouche et de mobilité) sont regroupés, ce qui
        garde le calcul rapide même avec des centaines de souches.
        """
        w = eff.get("pred_w")
        if w is None or w.shape[0] == 0:
            return None
        lm = eff["logm"]
        avail = self._prey_available(Bn, lm)
        preds = np.flatnonzero(w.max(axis=1) >= 1e-3)
        dfn = self._defense(eff)
        if preds.size == 0:
            # aucun prédateur : un mutant prédateur trouverait toutes les proies intactes
            return {"eaten": None, "gain": None, "W": np.zeros((0, Bn.shape[1]), np.float32),
                    "cls": None, "ratio": avail, "logm": lm, "prey": dfn}
        att_i = self._attack(eff, preds)
        if preds.size <= 48:
            p_of = np.arange(preds.size)
            n_c = preds.size
        else:
            key = (np.round(att_i["lm"] * 10.0).astype(np.int64) * 100000
                   + np.round(att_i["lpmax"] * 2.0).astype(np.int64) * 100
                   + np.round(np.log10(np.maximum(att_i["v"], 1e-12)) * 2.0).astype(np.int64))
            _, p_of = np.unique(key, return_inverse=True)
            n_c = int(p_of.max()) + 1
        Bp = Bn[preds]
        Wi = (w[preds] * Bp).astype(np.float32)
        oh_p = _onehot(p_of, n_c)
        wt = oh_p * np.maximum(Wi.sum(axis=1), 1e-30)[None, :]
        wt /= np.maximum(wt.sum(axis=1, keepdims=True), 1e-30)
        att_c = {k: wt @ np.asarray(v, dtype=np.float64) for k, v in att_i.items()}   # moyennes des classes
        cap = self.capture(att_c, dfn)                                # (classe de prédateurs, proie)
        own = np.zeros_like(cap)
        own[p_of, preds] = 1.0
        cap = cap * (1.0 - (own > 0) * (oh_p.sum(axis=1, keepdims=True) == 1))   # pas d'autophagie
        eps = eff["eps"][preds]
        for _ in range(2):
            Wb = oh_p @ Wi
            P = cap.T @ Wb                                            # pression sur chaque proie
            eaten = (avail * -np.expm1(-P)).astype(np.float32)
            ratio = np.where(P > 0, eaten / np.maximum(P, 1e-30), 0.0).astype(np.float32)
            gp = (eps * Wi * (cap @ ratio)[p_of]).astype(np.float32)
            # prédateur rassasié : au plus PRED_MAX de sa biomasse gagnée par génération ; il chasse moins
            sated = np.clip(PRED_MAX * Bp / np.maximum(gp, 1e-30), 0.0, 1.0)
            if float(sated.min()) >= 0.999:
                break
            Wi = (Wi * sated).astype(np.float32)
        gainp = np.zeros_like(Bn)
        gainp[preds] = np.minimum(gp, PRED_MAX * Bp)
        # pour les mutants : proies restantes accessibles (là où aucun prédateur ne les presse, toutes)
        ratio = np.where(P > 0, ratio, avail).astype(np.float32)
        return {"eaten": eaten, "gain": gainp, "W": Wb, "cls": att_c, "ratio": ratio, "logm": lm,
                "prey": dfn, "pred_idx": preds, "W_ind": Wi, "cap": cap, "p_of": p_of}

    def pressure_on(self, pr, dfn_m, cells):
        """Pression de prédation subie par des organismes (défenses ``dfn_m``) dans des cellules : (n, cells)."""
        if pr is None or pr.get("cls") is None or pr["W"].shape[0] == 0:
            return np.zeros((len(dfn_m["lm"]), len(cells)))
        cap = self.capture(pr["cls"], dfn_m)                         # (classe de prédateurs, organismes)
        return cap.T.astype(np.float64) @ pr["W"][:, cells].astype(np.float64)

    def feeding_on(self, pr, att_m, cells):
        """Proies accessibles à des chasseurs (performances ``att_m``) dans des cellules : (n, cells)."""
        if pr is None:
            return np.zeros((len(att_m["lm"]), len(cells)))
        cap = self.capture(att_m, pr["prey"])                        # (chasseurs, proies)
        return cap.astype(np.float64) @ pr["ratio"][:, cells].astype(np.float64)

    def _harvest_fluxes(self, hv, eff, ctx):
        """Production de chaque métabolisme, produits recyclés (pas suivant), flux vers l'atmosphère."""
        bc = self.biochem
        w = self.weights
        share = eff["share"]
        C = self.C
        P = np.zeros((bc.n_reactions, C), dtype=np.float64)
        for r in bc.reactions:
            P[r.index] = share[:, r.index] @ hv["h"][r.channel]
        prod = {k: np.zeros(C) for k in PRODUCT_KEYS}
        for r in bc.reactions:
            for sp, coef in r.produces.items():
                if sp in prod:
                    prod[sp] += coef * P[r.index]
        prod["O2"] += P[bc.oxygenic]
        prod["org"] = ORG_FRACTION * hv["prod_org"].astype(np.float64)
        self._prod = prod
        self.react_production = (P * w[None, :]).sum(axis=1)
        R_h2_tot = float((ctx["R_h2_tot"] * w).sum()) + 1e-12
        h2_non_o2 = sum(float((P[r.index] * w).sum()) for r in bc.reactions
                        if r.donor == "H2" and r.acceptor != "O2")
        meth_h2 = float((P[bc.code[("chemo", "H2", "CO2")]] * w).sum())
        meth_org = float((P[bc.code[("chemo", "org", "CO2")]] * w).sum()
                         + 0.5 * (P[bc.code[("ferment", "org", None)]] * w).sum())
        return {
            "P_ox": float((P[bc.oxygenic] * w).sum()),
            "P_tot": float((hv["prod_org"] * w).sum()),
            "cov_h2": h2_non_o2 / R_h2_tot,
            "meth_cov": meth_h2 / R_h2_tot,
            "meth_org": meth_org,
        }

    # ====================================================================== temps réel
    @staticmethod
    def body_mass_kg(size):
        """Masse d'un individu : de 1e-15 kg (bactérie) à 1000 kg (grand animal), selon le gène de taille."""
        return 10.0 ** (-15.0 + 18.0 * np.asarray(size, dtype=float))

    @staticmethod
    def generation_time_yr(mass_kg):
        """Temps de génération allométrique (Bonner ; théorie métabolique) : t ≈ 1 an × (M / 1 kg)^¼.

        Une bactérie se divise en quelques heures, une souris en quelques mois, un éléphant en ~10 ans.
        """
        return np.clip(np.asarray(mass_kg, dtype=float) ** 0.25, 1e-4, 30.0)

    @staticmethod
    def mutation_rate(mutrate):
        """Mutations par génome et par génération : de 1e-4 à 1e-1 selon le gène du taux de mutation."""
        return 10.0 ** (-4.0 + 3.0 * np.asarray(mutrate, dtype=float))

    def individuals(self, cell_area):
        """Nombre d'individus de chaque souche dans chaque cellule (tableau (S, C))."""
        ph = self.phenotypes()
        m = ph["mass"]
        return self.B.astype(np.float64) * BIOMASS_KG_PER_M2 * cell_area[None, :] / m[:, None]

    def _advect_years(self, B, env, years, cell_area):
        """Transport passif par les courants marins (vitesses réelles, schéma amont sous-cyclé)."""
        if env.u is None or B.shape[0] == 0:
            return B
        g = self.grid
        nlat, nlon = g.shape
        R = np.sqrt(cell_area.sum() / (4.0 * np.pi))
        dx = (R * np.maximum(np.cos(g.LAT), 0.05) * g.dlon).ravel()
        dy = R * g.dlat
        sec = years * 3.156e7
        cx = np.abs(env.u) * sec / dx
        cy = np.abs(env.v) * sec / dy
        # Au-delà de 8 sous-pas, la fraction transportée sature : dans les petites cellules polaires,
        # le mélange zonal est de toute façon presque complet en un an.
        n = int(min(np.ceil(max(cx.max(), cy.max()) / 0.5), 8))
        if n <= 0:
            return B
        fe = np.clip(np.clip(env.u, 0, None) * sec / dx / n, 0, 0.45).reshape(1, nlat, nlon)
        fw = np.clip(np.clip(-env.u, 0, None) * sec / dx / n, 0, 0.45).reshape(1, nlat, nlon)
        fn = np.clip(np.clip(env.v, 0, None) * sec / dy / n, 0, 0.45).reshape(1, nlat, nlon)
        fs = np.clip(np.clip(-env.v, 0, None) * sec / dy / n, 0, 0.45).reshape(1, nlat, nlon)
        B3 = B.reshape(B.shape[0], nlat, nlon).astype(np.float32)
        for _ in range(n):
            out = B3 * (fe + fw + fn + fs)
            inc = np.roll(B3 * fe, 1, axis=2) + np.roll(B3 * fw, -1, axis=2)
            inc[:, 1:] += (B3 * fn)[:, :-1]
            inc[:, :-1] += (B3 * fs)[:, 1:]
            B3 = B3 - out + inc
        return B3.reshape(B.shape[0], self.C)

    def _diffuse_years(self, B, ph, years, cell_area):
        """Dispersion active : de 10 à 1000 km par an selon le gène de dispersion."""
        S = B.shape[0]
        if S == 0:
            return B
        dx_km = float(np.sqrt(cell_area.mean())) / 1e3
        speed = 10.0 ** (1.0 + 2.0 * ph["dispersal"])                    # km/an
        if self._eff is not None and self._eff.get("m_v") is not None and len(self._eff["m_v"]) == S:
            # un animal qui nage ou marche se déplace aussi de lui-même (2 % du temps en trajet)
            speed = np.maximum(speed, self._eff["m_v"].astype(np.float64) * 3.156e7 / 1e3 * 0.02)
        frac = np.clip(speed * years / dx_km, 0.0, 1.0)                   # fraction de cellule parcourue
        n = int(np.ceil(frac.max() / 0.25)) if frac.max() > 0 else 0
        if n == 0:
            return B
        coef = (frac / n).astype(np.float32)[:, None, None]
        nlat, nlon = self.grid.shape
        B3 = B.reshape(S, nlat, nlon).astype(np.float32)
        for _ in range(n):
            nb = np.empty_like(B3)
            nb[:, 1:] = B3[:, :-1]
            nb[:, :1] = B3[:, :1]
            nb[:, :-1] += B3[:, 1:]
            nb[:, -1:] += B3[:, -1:]
            nb += np.roll(B3, 1, axis=2)
            nb += np.roll(B3, -1, axis=2)
            nb *= 0.25
            B3 = B3 + coef * (nb - B3)
        return B3.reshape(S, self.C)

    # ------------------------------------------------------------- dynamique fine
    def _population_step(self, years, env, ctx, cell_area, ph):
        """Transport, compétition et croissance logistique sur un pas court ; renvoie (récoltes, G)."""
        self.B = self._advect_years(self.B, env, years, cell_area)
        self.B = self._diffuse_years(self.B, ph, years, cell_area)
        hv = self._compete(self._eff, ctx, floor=0.0)
        mass = ph["mass"]
        G = years / self.generation_time_yr(mass)                       # générations dans le pas
        occ = np.flatnonzero(hv["B_prev"].sum(axis=0) > 0)              # cellules habitées
        B0 = hv["B_prev"][:, occ].astype(np.float64)
        B1 = self.B[:, occ].astype(np.float64)
        pos = B0 > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            gbar = B1.sum(axis=0) / np.maximum(B0.sum(axis=0), 1e-300)
            rel = np.where(pos, B1 / np.maximum(B0, 1e-300) / np.maximum(gbar[None, :], 1e-300), 1.0)
            logw = np.where(pos, np.log(np.where(pos, B0, 1.0))
                            + np.clip(G[:, None] * np.log(np.maximum(rel, 1e-300)), -700.0, 700.0), -np.inf)
        mx = logw.max(axis=0)
        wts = np.where(pos, np.exp(logw - mx[None, :]), 0.0)
        wts /= np.maximum(wts.sum(axis=0), 1e-300)[None, :]
        # croissance logistique : au plus un doublement par génération jusqu'à la capacité K des ressources
        K = B1.sum(axis=0)
        tot0 = B0.sum(axis=0)
        G_cell = (B0 * G[:, None]).sum(axis=0) / np.maximum(tot0, 1e-300)
        r = np.log(2.0) * np.minimum(G_cell, 2000.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            grow = K / (1.0 + (K / np.maximum(tot0, 1e-300) - 1.0) * np.exp(-r))
            decline = K + (tot0 - K) * np.exp(-np.minimum(G_cell, 50.0))
        tot1 = np.where(tot0 < K, grow, decline)
        tot1 = np.where((tot0 > 0) & np.isfinite(tot1), tot1, 0.0)
        Bo = wts * tot1[None, :]
        # démographie : on compte des individus entiers ; les petites populations fluctuent au hasard
        conv = BIOMASS_KG_PER_M2 * cell_area[occ][None, :] / mass[:, None]
        N = Bo * conv
        small = (N > 0) & (N < 1e6)
        if small.any():
            N[small] = self.rng.poisson(N[small])
            Bo = np.where(small, N / conv, Bo)
        B = np.zeros_like(self.B)
        B[:, occ] = Bo
        self.B = B.astype(np.float32)
        return hv, G

    def step_realtime(self, t, years, env: BioEnv, cell_area, stress_hint="") -> BioReport:
        """Pas court (de quelques jours à quelques années) : dynamique des populations.

        1. Transport par les courants et dispersion active.
        2. Compétition pour les ressources : croissance par génération g de chaque souche relative à
           la communauté ; sur le pas, la fréquence est multipliée par (g/ḡ)^G, G = générations du pas.
        3. Croissance logistique (au plus un doublement par génération) vers la capacité des ressources.
        4. Démographie : individus entiers ; les petites populations fluctuent au hasard (Poisson).
        5. Mutations : toutes les mutations possibles des principales lignées sont évaluées
           (voir ``_mutate_neighbors``).
        """
        rep = BioReport()
        if self.B.shape[0] == 0:
            rep.alive = False
            self.alive = False
            return rep
        f_o2 = max(env.f_o2, 0.0)
        self.f_o2 = f_o2
        ctx = self._context(env)
        ph = self.phenotypes()
        self._eff = self._efficiency(ph, ctx)
        alive_before = self._significant_species()
        tot_before = (self.B * self.weights[None, :]).sum(axis=1)
        hv, G = self._population_step(years, env, ctx, cell_area, ph)
        fx = self._harvest_fluxes(hv, self._eff, ctx)
        gen_mean = float((G * tot_before).sum() / max(tot_before.sum(), 1e-300)) / years
        self._silent_drift(t, G)
        est = self._mutate_neighbors(t, years, ctx, hv, cell_area, G, stable=False,
                                     max_parents=self._mp(), n_cells=self._mc())
        n_ext = self._prune_simple(t)
        return self._close_step(t, rep, fx, env, ctx, f_o2, n_ext, alive_before, est, gen_mean, stress_hint)

    def step_stable(self, t, years, env: BioEnv, cell_area, stress_hint="") -> BioReport:
        """Régime stable : on saute de mutation fixée en mutation fixée (approximation origine-fixation).

        Sur un long pas (milliers à millions d'années), l'écologie est à l'équilibre : on itère
        dispersion et compétition jusqu'à l'équilibre. Les mutations qui se fixent pendant le pas sont
        tirées avec leur taux théorique N × G × μ × u(s, N). Un balayage sélectif ne dure que quelques
        années : un mutant avantagé prend directement la place de son parent là où il est meilleur.
        """
        rep = BioReport()
        if self.B.shape[0] == 0:
            self._recolonize(t, env, rep)
        if self.B.shape[0] == 0:
            rep.alive = False
            self.alive = False
            return rep
        f_o2 = max(env.f_o2, 0.0)
        self.f_o2 = f_o2
        ctx = self._context(env)
        ph = self.phenotypes()
        self._eff = self._efficiency(ph, ctx)
        alive_before = self._significant_species()
        tot_before = (self.B * self.weights[None, :]).sum(axis=1)
        hv = self._equilibrate(ctx, env, n=6)
        mass = ph["mass"]
        G = years / self.generation_time_yr(mass)
        gen_mean = float((G * tot_before).sum() / max(tot_before.sum(), 1e-300)) / years
        self._silent_drift(t, G)
        # Balayages successifs : chaque manche fixe les meilleures mutations disponibles ; elle dure le temps
        # d'attente de ces mutations plus celui de leur balayage. On enchaîne les manches tant qu'il reste du
        # temps dans le pas et que des mutations avantagées se fixent : une enzyme peut ainsi être affinée
        # bit après bit pendant un long pas, comme dans la nature.
        est = 0
        left = years
        for _ in range(getattr(self, "stable_rounds", MAX_STABLE_ROUNDS)):
            G = left / self.generation_time_yr(mass)
            n_new = self._mutate_neighbors(t, left, ctx, hv, cell_area, G, stable=True,
                                           max_parents=self._mp(), n_cells=self._mc())
            est += n_new
            left -= max(self._round_years, 1e-3 * years)
            if self._round_benef == 0 or left <= 0:
                break
            # les mutants ont pris la place de leurs parents : un court rééquilibrage suffit entre deux manches
            hv = self._equilibrate(ctx, env, n=1)
            ph = self.phenotypes()
            mass = ph["mass"]
        hv = self._equilibrate(ctx, env, n=4)
        fx = self._harvest_fluxes(hv, self._eff, ctx)
        n_ext = self._prune_simple(t, rel_floor=1e-9)
        return self._close_step(t, rep, fx, env, ctx, f_o2, n_ext, alive_before, est, gen_mean, stress_hint)

    def _recolonize(self, t, env, rep):
        """Après une stérilisation de la surface, des microbes réfugiés dans la croûte recolonisent l'océan."""
        if self.refuge is None or not env.ocean.any():
            return
        g, t_ref = self.refuge[0], self.refuge[1]
        if t - t_ref < 200.0:
            vent_cells = np.flatnonzero(env.ocean & (env.vents > 0.3))
            if vent_cells.size == 0:
                vent_cells = np.flatnonzero(env.ocean)
            b = np.zeros(self.C)
            b[int(self.rng.choice(vent_cells))] = 1e-3
            par = self.refuge[3] if len(self.refuge) > 3 else None
            self._add_strain(g, b, t, parent_species=self.refuge[2] if len(self.refuge) > 2 else None,
                             lineage=(par, "recolonisation", "des survivants de la croûte profonde recolonisent "
                                                             "l'océan", True))
            rep.events.append(("vie", "Des microbes réfugiés dans la croûte profonde recolonisent "
                                      "l'océan : la vie a survécu à la stérilisation de la surface."))
            self.alive = True
        self.refuge = None

    def _equilibrate(self, ctx, env, n=10):
        """Écologie à l'équilibre : dispersion et compétition répétées (pas longs)."""
        ph = self.phenotypes()
        hv = None
        for _ in range(n):
            self.B = self._disperse(self.B, ph, env, 2.0)
            hv = self._compete(self._eff, ctx, floor=1e-12)
        return hv

    def _prune_simple(self, t, rel_floor=0.0):
        tot_s = (self.B * self.weights[None, :]).sum(axis=1)
        keep = tot_s > rel_floor * max(float(tot_s.sum()), 1e-300)
        keep &= tot_s > 0
        if keep.sum() > self.max_strains:
            order = np.argsort(np.where(keep, tot_s, -1.0))
            keep[order[:int(len(keep) - self.max_strains)]] = False
        if keep.all():
            return 0
        self._eff = self._eff_take(self._eff, keep)
        return self._remove(keep, t)

    def _close_step(self, t, rep, fx, env, ctx, f_o2, n_ext, alive_before, est, gen_mean, stress_hint):
        rep.extinctions = n_ext
        rep.originations = est
        if len(self.genomes) == 0:
            self.alive = False
            self.extinct_time = t
            rep.alive = False
            rep.events.append(("extinction", "Toutes les lignées disparaissent : la vie s'éteint sur la planète."))
            return rep
        self._planet_fluxes(rep, fx, env, ctx)
        self._env_last = env
        if self._cell_area is not None:
            self.lineages.update_peak(self.strain_lineage, self.individuals(self._cell_area).sum(axis=1))
        rep.mutants_tried = self.mut_tried
        rep.mutants_established = self.mut_established
        rep.generations = gen_mean
        rep.individuals = float(self.individuals(self._cell_area).sum()) if self._cell_area is not None else 0.0
        rep = self._finish_report(t, rep, f_o2, ctx["land"], n_ext, alive_before, est, stress_hint)
        self._write_biographies(t)
        return rep

    def _write_biographies(self, t, limit=MAX_BIOGRAPHIES):
        """Vies d'individus des organismes qui viennent de franchir une étape (voir ``individuals``)."""
        from .individuals import biography
        pending, self._pending_bio = self._pending_bio, []
        for i, title in pending:
            if len(self.biographies) >= limit or self._env_last is None:
                return
            b = biography(self, i, self._env_last, self.rng, t, title)
            if b is not None:
                self.biographies.append(b)

    def final_biographies(self, t, n=3):
        """En fin de simulation : la vie d'un individu des organismes les plus complexes et du plus abondant."""
        if not self.genomes or self._env_last is None:
            return
        ph = self.phenotypes()
        tot = (self.B * self.weights[None, :]).sum(axis=1)
        sig = tot > 0.005 * tot.sum()
        # des organismes aussi différents que possible : le plus grand, puis le plus abondant de chaque
        # autre organisation (unicellulaire, prédateur, colonie…) et de chaque autre mode de vie
        picks, kinds = [], set()
        for i in [int(np.argmax(np.where(sig, ph["mass"], -1.0)))] + [int(k) for k in np.argsort(-tot)]:
            if not sig[i]:
                continue
            kind = (self.organization(ph, i), self._classify(ph, i))
            if kind in kinds:
                continue
            kinds.add(kind)
            picks.append(i)
            if len(picks) >= n:
                break
        for i in picks:
            sid = self.strain_species[i]
            self._pending_bio.append((i, f"fin du suivi — {self.species[sid].name}"))
        # bestiaire de fin : les corps les plus élaborés parmi les organismes qui comptent
        score = ph["n_modules"] + np.log10(np.maximum(ph["mass"], 1e-18)) / 3.0
        for i in [int(k) for k in np.argsort(-np.where(sig, score, -1e9))[:6] if sig[k]]:
            self.add_to_bestiary(ph, i, t, "fin du suivi")
        self._write_biographies(t, limit=len(self.biographies) + n)

    def genealogy(self, i) -> dict:
        """Ascendance de la souche i jusqu'à la première cellule (voir ``lineage.LineageBook.summary``)."""
        lid = self.strain_lineage[i]
        out = self.lineages.summary(lid)
        out["species"] = self.species[self.strain_species[i]].name
        out["organization"] = self.organization(self.phenotypes(), i)
        return out

    # --------------------------------------------------------------- mutations
    def _mp(self):
        return getattr(self, "mut_parents", 10)

    def _mc(self):
        return getattr(self, "mut_cells", 6)

    def _silent_drift(self, t, G):
        """Dérive neutre des gènes silencieux. Aucune sélection ne s'exerce sur la séquence d'un gène qui n'est
        pas exprimé : chaque bit s'y substitue au taux neutre μ_b par génération (Kimura). Sur G générations,
        un bit a changé avec la probabilité ½ (1 − e^(−2 G μ_b)). Le génome de la lignée change donc sans
        changer ses capacités ; la lignée suivante est notée dans le registre."""
        ph = self.phenotypes()
        mu = self.mutation_rate(ph["mutrate"])
        rng = self.rng
        bc = self.biochem
        for i, g in enumerate(self.genomes):
            if g.n_silent == 0 or float(self.B[i].sum()) <= 0:
                continue
            total = gen.N_TRAITS * gen.LOCUS_BITS + g.n_genes * gen.GENE_BITS
            mu_b = float(mu[i]) / total
            p_flip = 0.5 * -np.expm1(-2.0 * float(G[i]) * mu_b)
            if p_flip < 1e-15:
                continue
            new = g.genes.copy()
            changed = False
            for k in np.flatnonzero(g.mask()):
                for w in range(gen.GENE_WORDS):
                    flips = rng.random(64) < p_flip
                    if flips.any():
                        new[k, w] ^= np.uint64(int(np.packbits(flips[::-1]).view(">u8")[0]))
                        changed = True
            if not changed:
                continue
            mk = ("drift", new)
            g1 = gen.apply_mutation(g, mk)
            kind, text, _ = describe_mutation(bc, gen, g, g1, mk, ph["comp"][i], ph["comp"][i])
            lid = self.lineages.new(self.strain_lineage[i], t, self.strain_species[i], int(np.argmax(self.B[i])),
                                    kind, text, False, g1.n_genes)
            self.lineages.end(self.strain_lineage[i], t)
            self.genomes[i] = g1
            self.strain_lineage[i] = lid

    def _sample_parents(self, N, G, mu, k, rng):
        """Lignées dont on évalue les mutations : les plus grandes sources de mutants (N × G × μ), plus un
        tirage parmi les autres, pondéré par leur production de mutants. Une lignée tirée avec la probabilité π
        compte pour 1/π : l'estimation de l'innovation totale reste sans biais, sans oublier les lignées rares."""
        supply = N.sum(axis=1) * G * mu
        alive = np.flatnonzero(supply > 0)
        if alive.size == 0:
            return []
        order = alive[np.argsort(-supply[alive])]
        k_top = max(1, int(np.ceil(2 * k / 3)))
        top = [(int(i), 1.0) for i in order[:k_top]]
        rest = order[k_top:]
        k_rand = min(k - k_top, rest.size)
        if k_rand <= 0:
            return top
        w = supply[rest] / supply[rest].sum()
        pick = rng.choice(rest.size, size=k_rand, replace=False, p=w)
        incl = np.minimum(1.0, k_rand * w[pick])
        return top + [(int(rest[q]), float(1.0 / max(pi, 1e-12))) for q, pi in zip(pick, incl)]

    def _moves_arrays(self, moves, mods_dummy=None):
        """Phénotypes (traits, composants, plan du corps) d'une liste de mutations."""
        bc = self.biochem
        traits = np.array([m.traits for m in moves], dtype=np.uint16)
        ph_c = gen.decode_traits(traits)
        ph_c["n_genes"] = np.array([m.n_expr for m in moves], dtype=np.float32)
        ph_c["n_silent"] = np.array([m.n_sil for m in moves], dtype=np.float32)
        ph_c["modules"], ph_c["n_modules"] = gen.pack_modules([m.mods for m in moves])
        return gen.complete(ph_c, np.array([m.comp for m in moves], dtype=np.float32), bc)

    def _growth(self, ph_c, cc, ctx, hv):
        """Croissance par génération g de génotypes rares dans les cellules cc, face à la communauté qui y vit :
        ressources réellement disponibles, prédateurs qui peuvent les attraper, proies qu'ils peuvent prendre."""
        bc = self.biochem
        eff_c = self._efficiency(ph_c, self._ctx_cells(ctx, cc))
        M = len(ph_c["n_genes"])
        g_mut = np.zeros((M, len(cc)))
        for ch in bc.channels + ["part"]:
            e = eff_c["e_" + ch].astype(np.float64)
            R = hv["R"][ch][cc].astype(np.float64)
            T = hv["T"][ch][cc].astype(np.float64)
            g_mut += e * e * R[None, :] / np.maximum(T[None, :], MUTANT_BIOMASS * e + 1e-300)
        pr = hv.get("pred")
        if pr is not None:
            P_m = self.pressure_on(pr, self._defense(eff_c), cc)
            hunters = np.flatnonzero(eff_c["pred_w"].max(axis=1) > 0)
            feed = np.zeros_like(P_m)
            if hunters.size:
                feed[hunters] = self.feeding_on(pr, self._attack(eff_c, hunters), cc)
            g_mut = g_mut * np.exp(-P_m) + np.minimum(eff_c["eps"] * eff_c["pred_w"] * feed, PRED_MAX)
        return g_mut

    def _fitness(self, ph_c, cc, ctx, hv, gbar, p=None):
        """Avantage sélectif s = g_mutant / g_parent − 1 : un mutant naît dans la lignée de son parent et doit
        l'y remplacer. La croissance du parent est calculée de la même façon (s = 0 pour un mutant identique).
        Là où le parent ne pousse pas, la référence est la croissance moyenne de la communauté."""
        g_mut = self._growth(ph_c, cc, ctx, hv)
        ref = gbar[cc].astype(np.float64)
        if p is not None:
            cache = self.__dict__.setdefault("_gpar_cache", {})
            key = (p, tuple(int(c) for c in cc), id(hv))
            if key not in cache:
                ph_p = {k: (v[p:p + 1] if np.ndim(v) else v) for k, v in self.phenotypes().items()}
                cache[key] = self._growth(ph_p, cc, ctx, hv)[0]
            g_par = cache[key]
            ref = np.where(g_par > 1e-6 * np.maximum(ref, 1e-300), g_par, ref)
        return g_mut / np.maximum(ref[None, :], 1e-300) - 1.0

    def _donors(self, p, cell):
        """Gènes fonctionnels des voisines (transfert horizontal) : (espèce, gène, part du flux de gènes)."""
        col = self.B[:, cell].astype(np.float64)
        col[p] = 0.0
        out = []
        if col.sum() <= 0:
            return out
        bc = self.biochem
        for dnr in np.argsort(-col)[:3]:
            dg = self.genomes[int(dnr)]
            ex = dg.expressed
            if col[dnr] <= 0 or len(ex) == 0:
                continue
            act = bc.gene_activity(ex)
            good = np.flatnonzero(act.max(axis=1) >= ACTIVE_MIN)
            name = self.species[self.strain_species[int(dnr)]].name
            for j in good:
                out.append((name, ex[j], float(col[dnr] / col.sum() / len(ex))))
        return out

    def _mutate_neighbors(self, t, years, ctx, hv, cell_area, G, stable=False, max_parents=10, n_cells=6,
                          top_beneficial=3):
        """Mutations des lignées, évaluées dans les cellules où elles vivent (voir ``mutations`` et ``popgen``).

        Pour la mutation j de la lignée p dans la cellule c (N individus, taille efficace Ne) :
        * avantage s = g_mutant / g_parent − 1, calculé avec les ressources, les prédateurs et les proies de la
          cellule ;
        * nombre attendu de substitutions pendant le pas : Λ = G × μ_j × K(s), où K(s) = N π(s) si la sélection
          voit la mutation (Ne s > 1 : N mutants apparaissent, chacun s'établit avec π ≈ 2s), et f(Ne s) sinon
          (la dérive décide : neutre ou légèrement nuisible) ;
        * elle se produit avec la probabilité 1 − e^(−Λ).
        Les **cols** : pour des premières mutations neutres ou nuisibles (tirées en proportion de μ₁ T), les
        mutations du génome intermédiaire sont évaluées ; une paire passe au taux N μ₁ μ₂ π₂ T (tunnel
        stochastique). Parmi les mutations avantagées qui se produisent (simples ou paires), seules les
        meilleures l'emportent (interférence clonale) ; une mutation quasi neutre au plus par lignée remplace
        son parent (dérive).
        """
        from .mutations import GState, enumerate_moves
        from .popgen import effective_size, establishment_probability, substitution_factor, tunnel_lifetime
        rng = self.rng
        bc = self.biochem
        self._round_years = 0.0
        self._round_benef = 0
        self._gpar_cache = {}
        S = len(self.genomes)
        if S == 0:
            return 0
        ph = self.phenotypes()
        N = self.individuals(cell_area)
        mu = self.mutation_rate(ph["mutrate"])
        Ne_sp = effective_size(ph["mass"])
        tot_s = (self.B * self.weights[None, :]).sum(axis=1)
        if float(tot_s.sum()) <= 0:
            return 0
        B0 = hv["B_prev"].astype(np.float64).sum(axis=0)
        B1 = hv["B_next"].astype(np.float64).sum(axis=0)
        gbar = B1 / np.maximum(B0, 1e-300)
        index = {self.genomes[i].key(): i for i in range(S)}
        new_g, new_rows, new_sp, new_lin = [], [], [], []
        moved = 0
        tried = 0
        for p, wgt in self._sample_parents(N, G, mu, max_parents, rng):
            cs = [int(c) for c in np.argsort(-N[p])[:n_cells] if N[p, c] >= 1.0]
            if not cs:
                continue
            cc = np.array(cs)
            g0 = self.genomes[p]
            st0 = GState.of(g0, bc)
            mu_g = float(mu[p])
            moves = enumerate_moves(st0, mu_g, rng, self._donors(p, cs[0]))
            if not moves:
                continue
            tried += len(moves)
            ph_c = self._moves_arrays(moves)
            sel = self._fitness(ph_c, cc, ctx, hv, gbar, p)
            Nl = np.maximum(N[p, cc], 1.0)
            Ne = np.minimum(Ne_sp[p], Nl)
            rate = np.array([m.rate for m in moves])
            Lam = G[p] * wgt * rate[:, None] * substitution_factor(sel, Ne[None, :], Nl[None, :])
            hit = rng.uniform(size=Lam.shape) < -np.expm1(-Lam)
            seen = Ne[None, :] * sel > 1.0                      # la sélection voit la mutation
            bhit = hit & seen & (sel > 0)
            dhit = hit & ~seen                                  # la dérive décide
            # ------------------------------------------------ cols : deux mutations, la première seule n'aide pas
            tunnels = self._tunnels(st0, moves, sel[:, 0], float(Nl[0]), float(Ne[0]), G[p] * wgt, mu_g, cs[0],
                                    ctx, hv, gbar, rng, p)
            tried += self._last_tunnel_tried
            # ------------------------------------------------ choix : interférence clonale, dérive
            s_best = np.where(bhit, sel, -np.inf).max(axis=1)
            events = [(float(s_best[j]), "single", int(j)) for j in np.flatnonzero(np.isfinite(s_best))]
            events += [(tu["s"], "pair", q) for q, tu in enumerate(tunnels)]
            events.sort(key=lambda e: -e[0])
            events = events[:top_beneficial]
            drift_rows = np.flatnonzero(dhit.any(axis=1))
            picks = []
            for s_e, kind_e, j in events:
                if kind_e == "single":
                    picks.append((moves[j].make, bhit[j], sel[j], ph_c["mass"][j], ph_c, j, None))
                else:
                    tu = tunnels[j]
                    mask = np.zeros(len(cs), bool)
                    mask[0] = True
                    sv = np.full(len(cs), tu["s"])
                    picks.append((tu["make"], mask, sv, None, None, None, tu))
            if drift_rows.size:
                w_d = Lam[drift_rows].sum(axis=1)
                j = int(drift_rows[rng.choice(drift_rows.size, p=w_d / w_d.sum())])
                picks.append((moves[j].make, None, sel[j], ph_c["mass"][j], ph_c, j, None))
            # durée de la manche : attente des mutations avantagées puis durée de leur balayage
            gen_yr = years / max(float(G[p]), 1e-300)
            for s_e, kind_e, j in events:
                lam = float(Lam[j].max()) if kind_e == "single" else tunnels[j]["lam"]
                wait = years * float(-np.log1p(-rng.uniform() * -np.expm1(-lam)) / max(lam, 1e-300))
                sweep = gen_yr * 2.0 * np.log(max(float(Nl[0]) * s_e, 2.0)) / max(s_e, 1e-12)
                self._round_years = max(self._round_years, min(wait + sweep, years))
            self._round_benef += int(sum(1 for e in events if e[0] >= ROUND_MIN_S))
            for mk, mask, sv, mass_j, ph_j, jj, tun in picks:
                genome = gen.apply_mutation(g0, mk)
                key = genome.key()
                row = np.zeros(self.C, dtype=np.float64)
                if mass_j is None:
                    mass_j = float(gen.decode([genome], bc)["mass"][0])
                for k, c in enumerate(cs):
                    if mask is None:
                        if not dhit[jj, k]:
                            continue
                    elif not mask[k]:
                        continue
                    if mask is None or stable:
                        # substitution : le mutant remplace son parent dans la cellule
                        take = float(self.B[p, c])
                        self.B[p, c] -= take
                        row[c] += take
                    else:
                        # nouvelle lignée établie : environ 1/s individus, au plus 1 % de la population
                        n0 = float(np.clip(1.0 / max(sv[k], 1e-12), 1.0, max(0.01 * N[p, c], 1.0)))
                        row[c] += n0 * mass_j / (BIOMASS_KG_PER_M2 * cell_area[c])
                if row.sum() <= 0:
                    continue
                moved += 1
                if key in index:
                    i_ex = index[key]
                    if i_ex < S:
                        self.B[i_ex] += row.astype(np.float32)
                    else:
                        new_rows[i_ex - S] += row
                    continue
                index[key] = S + len(new_g)
                new_g.append(genome)
                new_rows.append(row)
                new_sp.append(self.strain_species[p])
                par_lid = self.strain_lineage[p]
                if mk[0] == "pair":
                    # le génome intermédiaire, jamais majoritaire, est gardé dans le registre des lignées
                    g_mid = gen.apply_mutation(g0, mk[1])
                    k1, t1, m1 = describe_mutation(bc, gen, g0, g_mid, mk[1], ph["comp"][p], tun["comp1"])
                    par_lid = self.lineages.new(par_lid, t, self.strain_species[p], cs[0], k1,
                                                t1 + " (porteurs rares : la mutation seule n'aide pas)", m1,
                                                g_mid.n_genes)
                    self.lineages.end(par_lid, t)
                    kind, text, major = describe_mutation(bc, gen, g_mid, genome, mk[2], tun["comp1"], tun["comp2"])
                    text += " — col franchi"
                    major = True
                else:
                    kind, text, major = describe_mutation(
                        bc, gen, g0, genome, mk, ph["comp"][p], ph_j["comp"][jj],
                        {"n_cells": ph["n_cells"][p], "cell_radius": ph["cell_radius"][p]},
                        {"n_cells": ph_j["n_cells"][jj], "cell_radius": ph_j["cell_radius"][jj]})
                new_lin.append((par_lid, kind, text, major))
        self.mut_tried += tried
        self.mut_established += moved
        if not new_g:
            return 0
        o = self._add_strains(new_g, np.array(new_rows, dtype=np.float32), t, new_sp, new_lin)
        self._eff = self._eff_append(self._eff, self._efficiency(gen.decode(new_g, self.biochem), ctx))
        return o

    def _tunnels(self, st0, moves, s1, N, Ne, G_w, mu_g, cell, ctx, hv, gbar, rng, p=None):
        """Franchissement de cols par deux mutations successives (tunnel stochastique, voir popgen).

        Les premières mutations neutres ou nuisibles (Ne s₁ ≤ 1, s₁ > −S1_MAX) sont tirées pour moitié en
        proportion de μ₁ × T(s₁) (le nombre de mutants de second ordre qu'elles laissent espérer), pour moitié
        uniformément. Pour chacune, on évalue les
        mutations du génome intermédiaire qui touchent le même élément (gène, organe, trait), et un échantillon
        des autres (compté avec son poids). Renvoie des paires {s, make, comp1, comp2, lam} qui se produisent."""
        from .mutations import count_moves, enumerate_moves
        from .popgen import establishment_probability, tunnel_first_proposal, tunnel_lifetime
        self._last_tunnel_tried = 0
        rate1 = np.array([m.rate for m in moves])
        # échantillonnage préférentiel « défensif » (Hesterberg 1995) : la moitié des tirages suit μ₁ T, l'autre
        # moitié est uniforme. Le taux d'une paire dépend aussi de μ₂ π₂, inconnu avant l'évaluation : une
        # première mutation peu probable mais suivie d'une seconde très avantageuse doit garder sa chance
        # d'être examinée, sans quoi la saturation 1 − e^(−λ) sous-estimerait son franchissement.
        q, ok = tunnel_first_proposal(rate1, s1, Ne, S1_MAX, TUNNEL_DEFENSIVE)
        if not ok.any():
            return []
        firsts = rng.choice(len(moves), size=TUNNEL_FIRST, p=q)
        cand, meta = [], []
        for j in firsts:
            m1 = moves[int(j)]
            st1 = st0.child(m1.make)
            # toutes les mutations du même élément (gène, organe, trait) ; un échantillon des autres
            keep = min(1.0, TUNNEL_SAMPLE / max(count_moves(st1), 1))
            seconds = enumerate_moves(st1, mu_g, rng, births=True, focus=m1.obj, keep=keep)
            # poids de l'échantillonnage préférentiel de la première mutation
            iw = 1.0 / (TUNNEL_FIRST * q[int(j)])
            for m2 in seconds:
                cand.append(m2)
                meta.append((int(j), m2, iw, st1.comp, st1.genome))
        if not cand:
            return []
        self._last_tunnel_tried = len(cand)
        ph2 = self._moves_arrays(cand)
        s2 = self._fitness(ph2, np.array([cell]), ctx, hv, gbar, p)[:, 0]
        out = []
        for q, (j, m2, weight, comp1, g_mid) in enumerate(meta):
            if Ne * s2[q] <= 1.0 or s2[q] <= 0:
                continue
            pi2 = float(establishment_probability(s2[q], N))
            T = float(tunnel_lifetime(s1[j], m2.rate, pi2, Ne))
            lam = G_w * weight * N * moves[j].rate * m2.rate * pi2 * T
            if rng.uniform() < -np.expm1(-lam):
                out.append({"s": float(s2[q]), "make": ("pair", moves[j].make, m2.make), "comp1": comp1,
                            "comp2": ph2["comp"][q], "lam": float(lam),
                            "solo": self._solo_make(st0.genome, moves[j].make, m2.make, g_mid)})
        if not out:
            return []
        # un col, c'est une seconde mutation qui, seule, n'est pas avantageuse aux yeux de la sélection ; sinon
        # elle se fixe d'elle-même et la paire n'est qu'un double comptage
        solos = [(k, e["solo"]) for k, e in enumerate(out) if e["solo"] is not None]
        if solos:
            gs = [gen.apply_mutation(st0.genome, mk) for _, mk in solos]
            s_solo = self._fitness(gen.decode(gs, self.biochem), np.array([cell]), ctx, hv, gbar, p)[:, 0]
            for (k, _), ss in zip(solos, s_solo):
                out[k]["s_solo"] = float(ss)
        # et la paire doit valoir plus que ses deux mutations séparées (épistasie positive visible), sans quoi
        # deux effets invisibles qui s'additionnent passeraient pour un col
        keep = []
        for e in out:
            s_solo = e.get("s_solo", 0.0)
            j1 = next(q for q, m in enumerate(moves) if m.make is e["make"][1])
            epist = e["s"] - max(s_solo, 0.0) - max(float(s1[j1]), 0.0)
            if Ne * s_solo <= 1.0 and Ne * epist > 1.0:
                keep.append(e)
        out = keep
        out.sort(key=lambda e: -e["s"])
        return out

    @staticmethod
    def _solo_make(g0, m1, m2, g_mid):
        """La seconde mutation d'une paire, transposée au génome parent ; None si elle porte sur l'élément créé
        par la première (elle n'existe pas seule)."""
        k1, k2 = m1[0], m2[0]
        if k2 == "traits":
            return ("traits", g0.traits ^ (np.asarray(m2[1]) ^ g_mid.traits))
        n0, km0 = g0.n_genes, g0.n_modules
        gene_kinds = ("del", "mod", "silence", "activate", "dupgene")
        mod_kinds = ("module", "mod_del", "mod_dup")
        if k2 in gene_kinds:
            i = m2[1]
            if k1 == "del":
                i = i + (1 if i >= m1[1] else 0)
            elif i >= n0:
                return None                                  # gène créé par la première mutation
            mk = list(m2)
            mk[1] = i
            return tuple(mk)
        if k2 in mod_kinds:
            k = m2[1]
            if k1 == "mod_del":
                k = k + (1 if k >= m1[1] else 0)
            elif k >= km0:
                return None                                  # organe créé par la première mutation
            mk = list(m2)
            mk[1] = k
            return tuple(mk)
        if k2 in ("add", "mod_birth"):
            return m2
        return None

    @staticmethod
    def _make_genome(g0, make):
        return gen.apply_mutation(g0, make)

    @staticmethod
    def fixation_probability(s, N):
        """Probabilité d'établissement d'un mutant (Kimura 1962, effectif réel N) : voir ``popgen``."""
        from .popgen import establishment_probability
        return establishment_probability(s, N)

    # ===================================================================== pas
    def _planet_fluxes(self, rep, fx, env, ctx):
        """Flux de la biosphère vers la planète (O2, CH4, H2, végétation)."""
        C = self.C
        land = ctx["land"]
        S = len(self.genomes)
        ph = self.phenotypes()
        o2_av = ctx["o2_av"]
        h2_uptake = float(np.clip(fx["cov_h2"], 0.0, 0.95))
        ox_rel = fx["P_ox"] / P_EARTH_REF
        ch4_org = CH4_BIO_EARTH * (fx["meth_org"] / (ORG_FRACTION * P_EARTH_REF)) * 0.3
        ch4 = 0.25 * env.h2_supply * min(fx["meth_cov"] * 1.5, 0.95) + ch4_org
        # végétation : phototrophes terrestres (les grands organismes comptent plus que les tapis microbiens)
        if S:
            veg_w = (0.2 + 0.8 * ph["size"]) * self._eff["oxy"]
            veg = (self.B * veg_w[:, None]).sum(axis=0) * land
        else:
            veg = np.zeros(C)
        self.vegetation = np.clip(veg / 0.5, 0.0, 1.0)
        rep.fluxes = {
            # enfouissement potentiel ; l'atmosphère y applique l'efficacité d'enfouissement, qui
            # baisse quand l'O2 abonde (voir atmosphere.burial_efficiency)
            "org_burial": ORG_BURIAL_EARTH * ox_rel * (0.6 + 0.4 * (1 - o2_av)),
            "ch4_production": float(ch4),
            # méthane issu de matière organique faite par photosynthèse oxygénique : son oxydation
            # consomme l'O2 libéré lors de la synthèse de cette matière, sans puits net
            "ch4_o2_neutral": float(ch4_org * fx["P_ox"] / max(fx["P_tot"], 1e-30)),
            # H2 consommé sans oxygène (l'oxydation biologique du H2 par l'O2 reste un puits d'O2)
            "h2_uptake": h2_uptake,
            "vegetation": self.vegetation.reshape(self.grid.shape),
            "org_remineralized": 0.0,
            "o2_extra": 0.0,
        }
        rep.productivity_rel = fx["P_tot"] / P_EARTH_REF
        rep.oxygenic_rel = ox_rel

    def _significant_species(self, share=0.01):
        """Espèces vivantes qui représentent au moins ``share`` de la biomasse totale."""
        if self.B.shape[0] == 0:
            return set()
        tot_s = (self.B * self.weights[None, :]).sum(axis=1)
        total = float(tot_s.sum())
        sp: dict[int, float] = {}
        for i, sid in enumerate(self.strain_species):
            sp[sid] = sp.get(sid, 0.0) + float(tot_s[i])
        return {sid for sid, b in sp.items() if b >= share * total}

    def _finish_report(self, t, rep, f_o2, land, n_ext, alive_before, originations, stress_hint=""):
        """Diagnostics communs aux deux phases : biomasse par mode de vie, espèces, transitions."""
        w = self.weights
        ph = self.phenotypes()
        S = len(self.genomes)
        # ---------------------------------------------------------------- diagnostics
        tot_s = (self.B * w[None, :]).sum(axis=1)
        total = float(tot_s.sum())
        rep.total_biomass = total
        rep.n_strains = S
        alive_species = sorted(set(self.strain_species))
        rep.n_species = len(alive_species)
        rep.n_species_total = len(self.species)
        guild_of = np.array([self._classify(ph, i) for i in range(S)])
        gb = {}
        for k, name in enumerate(self.guild_names):
            gb[name] = float(tot_s[guild_of == k].sum())
        rep.guild_biomass = gb
        cell_tot = self.B.sum(axis=0)
        dom = np.argmax(self.B, axis=0)
        self.guild_map = np.where(cell_tot > 0, guild_of[dom], -1).astype(np.int16)
        rep.land_cover = float(((cell_tot > 0.01) & land).sum() / max(land.sum(), 1))
        wts = tot_s / max(total, 1e-30)
        rep.mean_traits = {k: float((v * wts).sum()) for k, v in ph.items() if np.ndim(v) == 1}
        rep.mean_traits["oxygenic"] = float((ph["react"][:, self.biochem.oxygenic] * wts).sum())
        sig = wts > 0.005                         # le plus grand organisme qui compte (≥ 0,5 % de la biomasse)
        rep.mean_traits["max_mass"] = float(ph["mass"][sig].max()) if sig.any() else float("nan")
        rep.mean_traits["max_cells"] = float(ph["n_cells"][sig].max()) if sig.any() else float("nan")
        rep.mean_traits["predators"] = float((wts * (ph["phago"] > 0.3)).sum())
        # espèces : pics, statut
        sp_tot: dict[int, float] = {}
        sp_cells: dict[int, int] = {}
        for i, sid in enumerate(self.strain_species):
            sp_tot[sid] = sp_tot.get(sid, 0.0) + tot_s[i]
            sp_cells[sid] = max(sp_cells.get(sid, 0), int((self.B[i] > 0).sum()))
        for sid, b in sp_tot.items():
            spc = self.species[sid]
            spc.peak_biomass = max(spc.peak_biomass, b)
            spc.peak_cells = max(spc.peak_cells, sp_cells[sid])
        dom_sid = max(sp_tot, key=sp_tot.get)
        rep.dominant = self.species[dom_sid].name

        # ------------------------------------------------- grandes transitions évolutives
        self._check_transitions(t, ph, tot_s, total, f_o2, land, rep)

        # ------------------------------------------------------------ extinction de masse
        # extinction de masse : on ne compte que les espèces qui pesaient au moins 1 % de la biomasse
        # (les lignées mutantes éphémères naissent et disparaissent sans cesse)
        lost = len(alive_before - set(self.strain_species))
        if len(alive_before) >= 8 and lost >= max(4, 0.3 * len(alive_before)):
            frac = lost / len(alive_before)
            cause = f" ({stress_hint})" if stress_hint else ""
            rep.events.append(("extinction", f"Extinction de masse : {frac*100:.0f} % des principales espèces disparaissent{cause}."))
        self.history_species.append((t, rep.n_species, n_ext, originations))
        return rep


    # ----------------------------------------------------------------- transitions
    def _first(self, key, t, msg, rep, cat="évolution"):
        if key not in self.transitions:
            self.transitions[key] = t
            rep.events.append((cat, msg))

    def _check_transitions(self, t, ph, tot_s, total, f_o2, land, rep):
        """Premières apparitions : chaque métabolisme, la fixation du carbone, puis la complexité."""
        bc = self.biochem
        share = tot_s / max(total, 1e-30)
        sig = share > 0.005
        A = ph["react"]

        def best(mask):
            idx = np.flatnonzero(mask & sig)
            if idx.size == 0:
                return None
            i = int(idx[np.argmax(tot_s[idx])])
            return i, self.species[self.strain_species[i]]

        for r in bc.reactions:
            if r.name in self.transitions:
                continue
            res = best(A[:, r.index] > 0.3)
            if res is None:
                continue
            i, sp = res
            if self._classify(ph, i) == r.index and sp.guild != self.guild_names[r.index]:
                # innovation clé dans une lignée : la souche fonde une espèce nommée d'après ce métabolisme
                sid = self._new_species(self.genomes[i], ph, i, t, sp.sid)
                self.strain_species[i] = sid
                sp = self.species[sid]
            if self._classify(ph, i) == r.index:
                msg = f"Nouveau métabolisme — {r.name} : {sp.name} {r.describe()}."
            else:
                # la lignée garde son métabolisme principal et ajoute celui-ci à sa panoplie
                msg = (f"Nouveau métabolisme — {r.name} : une lignée de {sp.name} ({sp.guild}) acquiert ce "
                       f"métabolisme d'appoint ; il {r.describe()}.")
            self._first(r.name, t, msg, rep)
        res = best(ph["comp"][:, bc.fix] > 0.3) if "fixation du carbone" not in self.transitions else None
        if res:
            self._first("fixation du carbone", t, f"Fixation du carbone : {res[1].name} fabrique sa propre "
                                                  f"matière organique à partir du CO2.", rep)
        # Organisation : aucun seuil d'oxygène n'est imposé. Ce qui peut grandir est décidé par la diffusion
        # (taille, O2, transport interne), ce qui a intérêt à grandir par la prédation (fenêtres de taille).
        photo = np.array([r.kind == "photo" for r in bc.reactions])
        a_photo = A[:, photo].max(axis=1) if photo.any() else np.zeros(len(tot_s))
        phago = ph["phago"] > 0.3
        n = ph["n_cells"]
        m = ph["mass"]

        def first(key, mask, text, label=None):
            if key in self.transitions:
                return
            res = best(mask)
            if res:
                i, sp = res
                if label:
                    sp.complexity = label
                self._first(key, t, text.format(nom=sp.name, **self._body_words(ph, i)), rep)
                self._pending_bio.append((i, f"{key} — {sp.name}"))
                self.add_to_bestiary(ph, i, t, key)

        first("prédation", phago, "Prédation : {nom} englobe d'autres cellules pour s'en nourrir "
              "(phagocytose) ; il mesure {taille}.", "cellule prédatrice")
        first("grandes cellules", ph["cell_radius"] >= 5e-6, "Grandes cellules : {nom} a des cellules de "
              "{cellule} de rayon, {volume} fois plus volumineuses que la première cellule.", "grande cellule")
        first("multicellularité", n >= 16, "Multicellularité : chez {nom}, les cellules filles restent "
              "attachées après la division ; ses organismes comptent {cellules} cellules.", "colonie")
        first("organismes macroscopiques", (n >= 1000) & (m >= 1e-6), "Organismes visibles à l'œil nu : {nom} "
              "mesure {taille} pour {masse}.", "multicellulaire")
        first("transport interne", (n >= 1000) & (ph["vascular"] > 0.4) & (m >= 1e-4),
              "Système de transport interne : {nom} fait circuler ses fluides et dépasse la limite de la "
              "diffusion ({taille}).", "multicellulaire")
        land_b = self.B[:, land].sum(axis=1) if land.any() else np.zeros(len(tot_s))
        land_share = land_b.sum() / max(self.B.sum(), 1e-30)
        if land_share > 0.05:
            i = int(np.argmax(land_b))
            spn = self.species[self.strain_species[i]]
            self._first("conquête des terres", t, f"Premiers êtres vivants sur les terres émergées : {spn.name} "
                                                  f"résiste à la dessiccation et aux UV.", rep)
            if "plantes terrestres" not in self.transitions:
                idx = np.flatnonzero((n >= 1000) & (m >= 1e-5) & (a_photo > 0.3) & (land_b > 0) & sig)
                if idx.size:
                    i = int(idx[np.argmax(land_b[idx])])
                    spn = self.species[self.strain_species[i]]
                    spn.complexity = "plante terrestre"
                    self._first("plantes terrestres", t, f"Plantes terrestres : {spn.name}, photosynthétique et "
                                                         f"multicellulaire, couvre les terres "
                                                         f"({self._body_words(ph, i)['taille']}) ; "
                                                         f"ses racines accélèrent l'altération des roches.", rep)
        first("animaux", phago & (n >= 1000) & (m >= 1e-5) & (a_photo < 0.2), "Animaux : {nom}, prédateur "
              "multicellulaire de {taille}, chasse des proies {proies}.", "animal")
        first("grands animaux", phago & (m >= 1.0) & (a_photo < 0.2), "Grands animaux : {nom} pèse {masse} "
              "et domine les réseaux trophiques.", "grand animal")
        # organes (voir morphology) : premières fois qu'un organe atteint un stade fonctionnel
        if ph["n_modules"].max() > 0:
            mo = self.morph(ph)
            typ = ph["modules"][:, :, 0].astype(int)
            has = (np.arange(ph["modules"].shape[1])[None, :] < ph["n_modules"][:, None])
            d = mo["d_eff"]

            def organ(t, dmin):
                return ((typ == t) & has & (d >= dmin)).any(axis=1)

            pr_ok = ph["comp"][:, bc.photoreceptor] > 0.3
            bm_ok = ph["comp"][:, bc.biomin] > 0.3
            first("premiers yeux", organ(0, 0.25) & pr_ok, "Premiers yeux : {nom} perçoit la direction de la "
                  "lumière. Son corps : {corps}.")
            first("yeux à lentille", organ(0, 0.75) & pr_ok, "Yeux à lentille : {nom} forme des images nettes et "
                  "voit à {vue}. Son corps : {corps}.")
            first("mâchoires", organ(2, 0.3), "Mâchoires : {nom} saisit ses proies avec une bouche articulée. "
                  "Son corps : {corps}.")
            first("dents", organ(2, 0.6) & bm_ok, "Dents minéralisées : {nom} perce les carapaces. Son corps : "
                  "{corps}.")
            first("nage musculaire", (mo["v_water"] >= 5.0 * mo["v_cilia"]) & (n >= 1000),
                  "Nage musculaire : {nom} se propulse à {vitesse}. Son corps : {corps}.")
            first("carapaces", (mo["armor"] >= 0.3) & bm_ok, "Carapaces minéralisées : {nom} se protège des "
                  "prédateurs. Son corps : {corps}.")
            if land.any():
                walk = (mo["walk_support"] >= 0.5) & (mo["v_land"] >= 0.05) & (land_b > 0) & sig
                first("marche sur la terre ferme", walk, "Marche sur la terre ferme : {nom} porte son poids sur "
                      "ses pattes. Son corps : {corps}.")

    def add_to_bestiary(self, ph, i, t, why=""):
        """Garde la forme d'un organisme marquant (pour le bestiaire dessiné du rapport)."""
        book = getattr(self, "bestiary", None)
        if book is None:
            book = self.bestiary = []
        sp = self.species[self.strain_species[i]]
        if any(b["species"] == sp.name for b in book) or len(book) >= MAX_BESTIARY:
            return
        if float(ph["n_cells"][i]) < 16 and int(ph["n_modules"][i]) == 0:
            return                       # une cellule seule n'a pas de forme à dessiner
        mo = self.morph(ph)
        words = self._body_words(ph, i)
        book.append({"t": float(t), "why": why, "species": sp.name, "organization": self.organization(ph, i),
                     "guild": sp.guild, "L": float(mo["L"][i]), "width": float(mo["width"][i]),
                     "height": float(mo["height"][i]), "mass": float(ph["mass"][i]), "words": words,
                     "organs": self.organs(ph, i), "v_water": float(mo["v_water"][i]),
                     "v_land": float(mo["v_land"][i]), "eye_range": float(mo["eye_range"][i])})

    def _body_words(self, ph, i) -> dict:
        """Mots pour décrire le corps d'une souche (taille, masse, nombre de cellules)."""
        def length(x):
            if x < 1e-3:
                return f"{x * 1e6:.0f} µm"
            if x < 1.0:
                return f"{x * 1e3:.1f} mm" if x < 1e-2 else f"{x * 1e2:.0f} cm"
            return f"{x:.1f} m"

        def mass(x):
            for unit, f in (("t", 1e3), ("kg", 1.0), ("g", 1e-3), ("mg", 1e-6), ("µg", 1e-9), ("ng", 1e-12)):
                if x >= f:
                    return f"{x / f:.3g} {unit}"
            return f"{x * 1e15:.3g} pg"

        m = float(ph["mass"][i])
        mo = self.morph(ph)
        L = float(mo["L"][i])
        return {"taille": length(L if L > 0 else 2.0 * float(ph["body_radius"][i])),
                "cellule": length(float(ph["cell_radius"][i])),
                "masse": mass(m), "cellules": f"{float(ph['n_cells'][i]):.3g}",
                "proies": f"de {mass(m / 1e6)} à {mass(m / 3.0)}",
                "volume": f"{(float(ph['cell_radius'][i]) / gen.CELL_RADIUS_MIN) ** 3:.0f}",
                "corps": self.describe_body(ph, i), "vitesse": f"{float(mo['v_water'][i]) * 100:.3g} cm/s",
                "vue": length(float(mo["eye_range"][i]))}

    def morph(self, ph) -> dict:
        """Forme et performances des souches (voir ``morphology.body_functions``), mises en cache."""
        cache = getattr(self, "_morph_cache", None)
        if cache is not None and cache[0] is ph:
            return cache[1]
        bc = self.biochem
        comp = ph["comp"]
        prot = {"photo": comp[:, bc.photoreceptor], "contract": comp[:, bc.contractile],
                "biomin": comp[:, bc.biomin]}
        mo = body_functions(ph, prot, g=getattr(self, "_g", 9.81), light=getattr(self, "_light", 1.0))
        self._morph_cache = (ph, mo)
        return mo

    def organs(self, ph, i) -> list:
        """Organes d'une souche : (nom, nombre, place, développement, taille relative, champs bruts)."""
        from .morphology import decode_modules, organ_label, place_words
        bc = self.biochem
        k = int(ph["n_modules"][i])
        if k == 0:
            return []
        md = decode_modules(ph["modules"][i:i + 1], ph["n_modules"][i:i + 1])
        mo = self.morph(ph)
        L = float(mo["L"][i])
        typ = md["type"][0]
        mouth = [j for j in range(k) if typ[j] == 2]
        a_mouth = float(md["pos"][0][mouth[0]]) if mouth else None
        bm = float(ph["comp"][i, bc.biomin])
        ct = float(ph["comp"][i, bc.contractile])
        out = []
        for j in range(k):
            d = float(mo["d_eff"][i, j])
            name = organ_label(int(typ[j]), d, float(md["pos"][0][j]), float(md["angle"][0][j]),
                               float(md["size"][0][j]), bool(md["paired"][0][j]), a_mouth, bm, ct, L)
            out.append({"name": name, "count": int(mo["count"][i, j]), "type": int(typ[j]),
                        "place": place_words(float(md["pos"][0][j]), float(md["angle"][0][j])),
                        "pos": float(md["pos"][0][j]), "angle": float(md["angle"][0][j]), "dev": d,
                        "size": float(md["size"][0][j]), "paired": bool(md["paired"][0][j]),
                        "repeat": int(md["repeat"][0][j]), "power": float(md["power"][0][j])})
        return out

    def describe_body(self, ph, i) -> str:
        """Phrase qui décrit la forme d'un organisme et ses organes."""
        mo = self.morph(ph)
        e = float(mo["elong"][i])
        hw = float(mo["height"][i] / max(mo["width"][i], 1e-30))
        shape = ("corps rond" if e < 1.6 else f"corps allongé ({e:.0f} fois plus long que large)")
        if hw < 0.4:
            shape += ", aplati"
        parts = []
        for o in self.organs(ph, i):
            if o["name"] in ("cil ou poil",) and o["size"] < 0.005:
                continue
            n = o["count"]
            parts.append(f"{n} {plural(o['name'], n)} {o['place']}" if n > 1 else f"{o['name']} {o['place']}")
        return shape + (" ; " + " ; ".join(parts) if parts else "")

    def organization(self, ph, i) -> str:
        """Organisation d'une souche, décrite d'après son corps (rien n'est présupposé)."""
        bc = self.biochem
        photo = [r.index for r in bc.reactions if r.kind == "photo"]
        a_photo = float(ph["react"][i, photo].max()) if photo else 0.0
        n, m, phago = float(ph["n_cells"][i]), float(ph["mass"][i]), float(ph["phago"][i]) > 0.3
        if n >= 1000 and m >= 1e-5:
            if phago and a_photo < 0.2:
                return "grand animal" if m >= 1.0 else "animal"
            if a_photo > 0.3:
                return "algue ou plante"
            return "multicellulaire"
        if n >= 16:
            return "colonie" if n < 1000 else "multicellulaire"
        if phago:
            return "cellule prédatrice"
        if float(ph["cell_radius"][i]) >= 5e-6:
            return "grande cellule"
        return "unicellulaire"

    # ----------------------------------------------------------------- catastrophes
    def catastrophe(self, t, kill_fraction, center_cell=None, radius_cells=None):
        """Crise biologique (impact, etc.) : mortalité et extinctions sélectives."""
        self.last_kill = 0.0
        if self.B.shape[0] == 0 or kill_fraction <= 0:
            return 0
        rng = self.rng
        k = float(np.clip(kill_fraction, 0.0, 1.0))
        if k >= 0.9999:
            self.last_kill = 1.0
            return self.sterilize(t)
        ph = self.phenotypes()
        # les petits organismes (spores, microbes du sous-sol) survivent bien mieux
        k_s = k ** (1.0 + 3.0 * (1.0 - ph["size"]))
        # une lignée disparaît si toutes ses populations locales périssent
        n_cells = np.minimum((self.B > 0).sum(axis=1), 400)
        p_ext = k_s ** np.maximum(n_cells, 1)
        survive = rng.uniform(size=len(p_ext)) > p_ext
        if not survive.any():
            survive[int(np.argmax(self.B.sum(axis=1)))] = True
        before = float((self.B * self.weights[None, :]).sum())
        self.B *= (1.0 - 0.9 * k_s)[:, None].astype(np.float32)
        n = self._remove(survive, t)
        after = float((self.B * self.weights[None, :]).sum()) if self.B.shape[0] else 0.0
        self.last_kill = 1.0 - after / max(before, 1e-30)
        return n

    def sterilize(self, t):
        """Stérilisation de la surface : seuls des chimiolithotrophes profonds (qui vivent de l'hydrogène, du
        fer ou du soufre des roches) peuvent survivre."""
        if self.B.shape[0] == 0:
            return 0
        ph = self.phenotypes()
        refuge = None
        bc = self.biochem
        cand = np.flatnonzero(ph["react"][:, bc.inorganic_chemo].max(axis=1) > 0.3) \
            if bc.inorganic_chemo.any() else np.array([], dtype=int)
        if cand.size and self.rng.uniform() < 0.5:
            i = int(cand[np.argmax(self.B[cand].sum(axis=1))])
            refuge = (self.genomes[i].copy(), float(t), self.strain_species[i], self.strain_lineage[i])
        n = self._remove(np.zeros(len(self.genomes), dtype=bool), t)
        self.refuge = refuge
        if refuge is None:
            self.alive = False
            self.extinct_time = t
        return n

    # ----------------------------------------------------------------- sorties
    def biomass_map(self):
        if self.B.shape[0] == 0:
            return np.zeros(self.grid.shape)
        return self.B.sum(axis=0).reshape(self.grid.shape)

    def life_summary(self, n=6, min_share=1e-3):
        """Les espèces qui dominent (par biomasse), et où : pour le rendu (film, visionneuse, direct).

        Renvoie (résumé, carte) : le résumé décrit au plus ``n`` espèces (biomasse des souches réunie par
        espèce) avec ce qu'il faut pour les dessiner (cellules, forme, organes) ; la carte donne, pour chaque
        cellule de la grille, le rang (1 à n) de l'espèce dominante parmi elles, 0 sans vie notable.
        ``(None, None)`` sans vie."""
        if not self.alive or self.B.shape[0] == 0:
            return None, None
        ph = self.phenotypes()
        mo = self.morph(ph)
        per_strain = (self.B * self.weights[None, :]).sum(axis=1)
        sids = np.asarray(self.strain_species)
        uniq, inv = np.unique(sids, return_inverse=True)
        per_sp = np.bincount(inv, weights=per_strain, minlength=len(uniq))
        total = float(per_sp.sum())
        if total <= 0:
            return None, None
        order = [u for u in np.argsort(-per_sp)[:n] if per_sp[u] >= min_share * total]
        entries, Bsp = [], []
        for u in order:
            members = np.flatnonzero(inv == u)
            i = int(members[np.argmax(per_strain[members])])          # souche représentative
            sp = self.species[int(uniq[u])]
            words = self._body_words(ph, i)
            entries.append({
                "id": int(uniq[u]), "nom": sp.name, "metabolisme": sp.guild, "organisation": self.organization(ph, i),
                "part": float(per_sp[u] / total), "nee": float(sp.born), "souches": int(len(members)),
                "cellules": float(ph["n_cells"][i]), "rayon_cellule": float(ph["cell_radius"][i]),
                "allongement": float(mo["elong"][i]), "plat": float(mo["height"][i] / max(mo["width"][i], 1e-30)),
                "phago": float(ph["phago"][i]), "masse": float(ph["mass"][i]), "L": float(mo["L"][i]),
                "hauteur": float(mo["height"][i]), "largeur": float(mo["width"][i]),
                "nage": float(mo["v_water"][i]), "cils": float(mo["v_cilia"][i]), "terre": float(mo["v_land"][i]),
                "taille": words["taille"], "corps": words["corps"], "organes": self.organs(ph, i)})
            Bsp.append(self.B[members].sum(axis=0))
        Bsp = np.asarray(Bsp)
        here = self.B.sum(axis=0)
        dom = (np.argmax(Bsp, axis=0) + 1).astype(np.uint8)
        dom[here <= 1e-6 * max(float(here.max()), 1e-30)] = 0
        summary = {"especes": entries, "n_especes": int(len(uniq)), "biomasse": total,
                   "transitions": {k: float(v) for k, v in self.transitions.items()}}
        return summary, dom.reshape(self.grid.shape)

    def phylogeny(self):
        """Liste des espèces (pour l'arbre phylogénétique)."""
        return sorted(self.species.values(), key=lambda s: s.born)

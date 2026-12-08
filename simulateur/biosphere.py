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

from . import genetics as gen
from .names import NameGenerator

SPECIATION_BITS = 10
MUTANT_BIOMASS = 1e-4       # biomasse d'une lignée mutante qui vient de s'établir (dans sa cellule)
P_DRIFT = 0.02              # probabilité d'établissement d'un mutant neutre (dérive génétique)
P_DUP = 0.08                # part des mutations qui dupliquent un gène d'enzyme sur un autre
P_HGT = 0.05                # part des mutations qui sont des transferts horizontaux de gènes
BIOMASS_KG_PER_M2 = 0.01    # biomasse 1 (unité interne) = 10 g/m², ordre de grandeur du plancton marin
GUILDS = ["chimiolithotrophe", "méthanogène", "phototrophe anoxygénique", "phototrophe oxygénique",
          "hétérotrophe anaérobie", "hétérotrophe aérobie"]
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


@dataclass
class Species:
    sid: int
    name: str
    parent: int | None
    born: float
    founder: np.ndarray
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
                 substep_myr=0.5, mutants_per_myr=30):
        self.grid = grid
        self.rng = rng
        self.names = names
        self.biochem = gen.Biochemistry(rng)
        self.max_strains = int(max_strains)
        self.substep = float(substep_myr)          # durée d'un sous-pas biologique [Ma]
        self.tries_per_myr = int(mutants_per_myr)  # mutants individuels tirés par Ma
        self.mut_tried = 0
        self.mut_established = 0
        self._eff = None
        self._cell_area = None       # aires des cellules [m²], fixées par set_cell_area
        C = grid.size
        self.C = C
        self.genomes = np.zeros((0, gen.N_LOCI), dtype=np.uint16)
        self.B = np.zeros((0, C), dtype=np.float32)
        self.strain_species: list[int] = []
        self.strain_born: list[float] = []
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
        self.guild_map = np.full(C, -1, dtype=np.int8)
        self.history_species: list[tuple] = []
        self._ph = None
        self.last_kill = 0.0          # fraction de la biomasse tuée par la dernière catastrophe

    # =================================================================== origine
    def seed(self, t, cell, kind, T_site, sequences, env: BioEnv, expression=0.1):
        """Première cellule vivante : la vésicule qui a enfermé un réseau autocatalytique.

        Son génome est entièrement tiré des polymères du réseau (A = 0, B = 1) : aucun gène
        n'est placé près d'une enzyme fonctionnelle. Trois grandeurs seulement viennent de son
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
        g[gen.T_OPT] = gen.gray_encode((T_hab - 240.0) / 160.0)
        g[gen.HETERO] = gen.gray_encode(float(np.clip(expression, 0.05, 1.0)))
        # une vésicule est microscopique : la première cellule a la taille d'une bactérie
        g[gen.SIZE] = gen.gray_encode(0.0)
        b = np.zeros(self.C)
        if self._cell_area is not None:
            # une seule protocellule : la population part d'un individu
            b[cell] = self.body_mass_kg(0.0) / (BIOMASS_KG_PER_M2 * self._cell_area[cell])
        else:
            b[cell] = 1e-2
        self._add_strain(g, b, t, parent_species=None)
        self.alive = True
        self.extinct_time = None
        return self.species[self.strain_species[0]]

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

    def _classify(self, ph, i, f_o2):
        o2_av = f_o2 / (f_o2 + 2e-3)
        cands = [0.5 * ph["chemo"][i], 0.5 * ph["methano"][i], 0.45 * ph["ps1"][i],
                 ph["ps1"][i] * ph["ps2"][i], 0.6 * ph["hetero"][i] * (1 - ph["resp"][i] * o2_av),
                 0.6 * ph["hetero"][i] * (0.3 + ph["resp"][i] * o2_av)]
        k = int(np.argmax(cands))
        return k

    def _traits(self, ph, i):
        return {k: float(v[i]) for k, v in ph.items()} | {"oxygenic": float(ph["ps1"][i] * ph["ps2"][i])}

    def _add_strain(self, genome, biomass, t, parent_species):
        ph = gen.decode(genome[None, :], self.biochem)
        traits = self._traits(ph, 0)
        new_species = parent_species is None
        if not new_species:
            sp = self.species[parent_species]
            if gen.hamming(genome, sp.founder) >= SPECIATION_BITS:
                new_species = True
        if new_species:
            sid = self.next_sid
            self.next_sid += 1
            k = self._classify(ph, 0, self.f_o2)
            guild = GUILDS[k]
            name = f"{self.names.genus()} {NameGenerator.epithet(traits | {'guild': k})}"
            self.species[sid] = Species(sid, name, parent_species, float(t), genome.copy(), guild, traits)
        else:
            sid = parent_species
        self.genomes = np.vstack([self.genomes, genome[None, :]])
        self.B = np.vstack([self.B, biomass[None, :].astype(np.float32)])
        self.strain_species.append(sid)
        self.strain_born.append(float(t))
        self._ph = None
        return new_species

    def _add_strains(self, genomes, biomass, t, parent_species):
        """Ajoute plusieurs souches d'un coup (une seule copie des tableaux)."""
        n_new_sp = 0
        sids = []
        ph = gen.decode(genomes, self.biochem)
        for j, (g, psid) in enumerate(zip(genomes, parent_species)):
            sp = self.species[psid]
            if gen.hamming(g, sp.founder) >= SPECIATION_BITS:
                sid = self.next_sid
                self.next_sid += 1
                traits = self._traits(ph, j)
                k = self._classify(ph, j, self.f_o2)
                name = f"{self.names.genus()} {NameGenerator.epithet(traits | {'guild': k})}"
                self.species[sid] = Species(sid, name, psid, float(t), g.copy(), GUILDS[k], traits)
                n_new_sp += 1
            else:
                sid = psid
            sids.append(sid)
        self.genomes = np.vstack([self.genomes, genomes])
        self.B = np.vstack([self.B, biomass])
        self.strain_species.extend(sids)
        self.strain_born.extend([float(t)] * len(sids))
        self._ph = None
        return n_new_sp

    def _remove(self, keep_mask, t):
        dead_species = set(self.strain_species[i] for i in np.flatnonzero(~keep_mask))
        self.genomes = self.genomes[keep_mask]
        self.B = self.B[keep_mask]
        self.strain_species = [s for s, k in zip(self.strain_species, keep_mask) if k]
        self.strain_born = [s for s, k in zip(self.strain_born, keep_mask) if k]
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

    @staticmethod
    def _shift3(B3, d):
        if d == "n":
            return np.concatenate([B3[:, 1:], B3[:, -1:]], axis=1)
        if d == "s":
            return np.concatenate([B3[:, :1], B3[:, :-1]], axis=1)
        if d == "e":
            return np.roll(B3, -1, axis=2)
        return np.roll(B3, 1, axis=2)

    # ============================================================ écologie (helpers)
    def _context(self, env: BioEnv) -> dict:
        """Grandeurs d'environnement fixes pendant un pas planétaire : ressources, O2, température."""
        f_o2 = max(env.f_o2, 0.0)
        ocean = env.ocean.astype(bool)
        land = env.land.astype(bool) & ~ocean
        light = np.clip(env.insolation / 340.0, 0.0, 2.0)
        light = np.where(ocean, light * (1.0 - 0.9 * np.clip(env.sea_ice, 0, 1)),
                         light * (1.0 - np.clip(env.snow, 0, 1)))
        nut_glob = 0.3 + 0.7 * min(env.weathering_rel, 1.5) / 1.5
        nutrient = np.clip(0.12 + 0.6 * env.upwelling + 0.35 * env.coast, 0.0, 1.0) * nut_glob
        water_av = np.clip(env.precip / 0.8, 0.0, 1.0)
        h2_glob = float(np.clip(env.h2_supply / 1e19, 0.0, 2.0))
        vents = np.clip(env.vents, 0.0, 3.0)
        T_eff = self.effective_T(env)
        return {
            "f_o2": f_o2,
            "o2_av": f_o2 / (f_o2 + 2e-3),
            "ox_av": f_o2 / (f_o2 + 1e-4),
            "donor": 0.55 * np.exp(-f_o2 / 1e-4) + 0.4 * min(1.0, env.p_h2 / 1e-3),
            "ocean": ocean,
            "land": land,
            "nut_glob": nut_glob,
            "uv": env.uv,
            "R_light": np.where(ocean, light * nutrient, np.where(land, 0.8 * light * water_av * nut_glob, 0.0)),
            "R_h2": np.where(ocean, 0.25 * vents + 0.04 * h2_glob, 0.0),
            "R_abio": np.where(ocean, 0.01 * min(env.reductant, 2.0) + 0.03 * vents, 0.0),
            "T_eff": T_eff,
            "T_bad": (T_eff < 235.0) | (T_eff > 400.0),
            # toxicité de l'O2 par cellule : les sources hydrothermales (fluides réduits) restent
            # des refuges anoxiques
            "o2_cell": f_o2 * np.where(ocean, 1.0 - 0.97 * np.clip(env.vents, 0.0, 1.0), 1.0),
        }

    @staticmethod
    def _ctx_cells(ctx: dict, cells) -> dict:
        """Contexte restreint à quelques cellules (évaluation rapide de nombreux mutants)."""
        out = dict(ctx)
        for k in ("ocean", "land", "R_light", "R_h2", "R_abio", "T_eff", "T_bad", "o2_cell"):
            out[k] = ctx[k][cells]
        return out

    def _efficiency(self, ph: dict, ctx: dict) -> dict:
        """Efficacités des souches pour chaque ressource et chaque cellule (tableaux (S, C)).

        Tout découle du phénotype et de l'environnement local : activité des enzymes, coûts,
        température, UV, toxicité de l'O2, dessiccation sur les terres.
        """
        f_o2, o2_av, ox_av = ctx["f_o2"], ctx["o2_av"], ctx["ox_av"]
        ocean, land = ctx["ocean"], ctx["land"]
        chemo_eff = ph["chemo"] * (0.35 + 0.65 * ox_av)
        meth_eff = ph["methano"] * (0.25 + 0.75 * np.exp(-f_o2 / 2e-3))
        a_h2 = np.clip(0.8 * chemo_eff + meth_eff, 0.0, 1.5)
        a_anox = 0.45 * ph["ps1"] * ctx["donor"]
        a_ox = ph["ps1"] * ph["ps2"]
        # un photosystème II partiel aide déjà (apport d'électrons supplémentaire) : pente adaptative
        a_light = np.maximum(a_anox, a_ox) + 0.3 * np.minimum(a_anox, a_ox)
        oxy_frac = np.where(a_ox >= a_anox, a_ox, 0.3 * a_ox) / np.maximum(a_light, 1e-12)
        aer = ph["resp"] * o2_av
        a_org = ph["hetero"] * (0.3 + 0.7 * aer) * (1.0 + 0.6 * ph["size"] * aer)
        cost = (0.10 * (ph["chemo"] + ph["methano"] + ph["ps1"] + ph["ps2"] + ph["resp"])
                + 0.08 * ph["uv_prot"] + 0.10 * ph["desicc"] + 0.06 * ph["o2_tol"]
                + 0.05 * ph["dispersal"] + 0.04 * ph["mutrate"] + 0.05 * ph["hetero"]
                # être à la fois photosynthétique et prédateur coûte cher (mixotrophie)
                + 0.3 * ph["hetero"] * ph["ps1"] * ph["ps2"])
        f_cost = np.clip(1.0 - cost, 0.05, 1.0)
        f_size = (1.0 - 0.35 * ph["size"]) * (1.0 + 1.5 * ph["size"] * aer)
        # les photosynthétiseurs oxygéniques produisent l'O2 dans leurs propres cellules : ils
        # possèdent des défenses (catalases, superoxyde dismutases) qui les rendent en partie tolérants
        tol = 1.0 - (1.0 - ph["o2_tol"]) * (1.0 - 0.85 * ph["resp"]) * (1.0 - 0.6 * a_ox)
        f_tox = np.exp(-(ctx["o2_cell"][None, :] / 2e-3) * ((1.0 - tol) ** 2)[:, None])
        # sous quelques centimètres de sédiment, le fond marin reste anoxique partout
        f_tox = np.where(ocean[None, :], np.maximum(f_tox, 0.03), f_tox)
        # la respiration profite aussi aux autotrophes (énergie tirée de leurs propres réserves)
        nut_glob = ctx["nut_glob"]
        f_strain = f_cost * f_size * (1.0 + 0.3 * aer) * (0.85 + 0.3 * ph["nutrient"] * (1 - nut_glob))
        uvp = ph["uv_prot"]
        hab_oc = np.exp(-0.4 * ctx["uv"] * (1.0 - uvp))
        hab_land = ph["desicc"] ** 3 * np.exp(-4.0 * ctx["uv"] * (1.0 - uvp))
        # facteur thermique : spécialistes efficaces / généralistes tolérants
        Tc = ctx["T_eff"][None, :]
        theta = np.exp(-((Tc - ph["T_opt"][:, None]) / ph["T_width"][:, None]) ** 2)
        theta *= (1.0 - 0.4 * (ph["T_width"][:, None] - 4.0) / 36.0)
        hab = np.where(ocean[None, :], hab_oc[:, None], np.where(land[None, :], hab_land[:, None], 0.0))
        F = theta * hab * f_strain[:, None] * f_tox
        F[:, ctx["T_bad"]] = 0.0
        F = F.astype(np.float32)
        return {
            "e_h2": a_h2.astype(np.float32)[:, None] * F,
            "e_l": a_light.astype(np.float32)[:, None] * F,
            "e_o": a_org.astype(np.float32)[:, None] * F,
            "oxy_frac": oxy_frac, "oxy": oxy_frac > 0.5,
            "chemo_eff": chemo_eff, "meth_eff": meth_eff,
        }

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

    def _compete(self, eff, R_h2, R_light, R_abio, floor=1e-6):
        """Compétition pour les ressources (dynamique de réplicateur) : c'est la sélection naturelle.

        La part d'une ressource R revenant à la souche s est B_s e_s / Σ B e ; son gain vaut
        part × R × e_s. Renvoie les récoltes par ressource, utiles aux flux et aux mutants.
        """
        B = self.B.astype(np.float32, copy=False)
        R_h2f, R_lf = R_h2.astype(np.float32), R_light.astype(np.float32)

        def gain(e, R):
            tot = (B * e).sum(axis=0)
            fac = np.where(tot > 0, R / np.maximum(tot, 1e-30), 0.0).astype(np.float32)
            return B * e * e * fac[None, :], tot

        h_h2, tot_h2 = gain(eff["e_h2"], R_h2f)
        h_l, tot_l = gain(eff["e_l"], R_lf)
        R_org = (0.3 * (h_h2.sum(axis=0) + h_l.sum(axis=0)) + R_abio).astype(np.float32)
        h_o, tot_o = gain(eff["e_o"], R_org)
        Bn = h_h2 + h_l + h_o
        if floor > 0:
            Bn[Bn < floor] = 0.0
        self.B = Bn
        return {"h_h2": h_h2, "h_l": h_l, "R_org": R_org, "B_prev": B, "B_next": Bn,
                "T_h2": tot_h2, "T_l": tot_l, "T_o": tot_o}

    def _harvest_fluxes(self, hv, eff, ctx):
        w = self.weights
        h_h2, h_l = hv["h_h2"], hv["h_l"]
        of = eff["oxy_frac"].astype(np.float32)[:, None]
        harvest_ox = (h_l * of).sum(axis=0)
        harvest_anox = (h_l * (1.0 - of)).sum(axis=0)
        meth_share = eff["meth_eff"] / np.maximum(0.8 * eff["chemo_eff"] + eff["meth_eff"], 1e-9)
        harvest_meth = (h_h2 * meth_share[:, None]).sum(axis=0)
        R_h2_tot = float((ctx["R_h2"] * w).sum()) + 1e-12
        return {
            "P_ox": float((harvest_ox * w).sum()),
            "P_tot": float(((h_l.sum(0) + h_h2.sum(0)) * w).sum()),
            "cov_h2": float((h_h2.sum(0) * w).sum()) / R_h2_tot,
            "anox_frac": float((harvest_anox * w).sum()) / max(float((ctx["R_light"] * w).sum()), 1e-12),
            "meth_cov": float((harvest_meth * w).sum()) / R_h2_tot,
        }

    @staticmethod
    def establishment_probability(m):
        """Probabilité qu'une lignée issue d'un seul mutant échappe à la disparition par hasard.

        Processus de branchement (descendance de Poisson, moyenne m par génération) : la lignée
        s'éteint avec la probabilité q solution de q = exp(-m (1 - q)). Un mutant avantagé
        (m > 1) s'établit avec la probabilité 1 - q (≈ 2s pour un petit avantage s : Haldane).
        Un mutant neutre peut encore se répandre par dérive (P_DRIFT) ; un mutant désavantagé
        presque jamais.
        """
        m = np.asarray(m, dtype=float)
        q = np.full(m.shape, 0.5)
        for _ in range(60):
            q = np.exp(-m * (1.0 - q))
        p_branch = np.where(m > 1.0, 1.0 - q, 0.0)
        p_drift = P_DRIFT * np.clip(m, 0.0, 1.0) ** 40
        return np.maximum(p_branch, p_drift)

    def _mutate(self, t, h, eff, ctx, hv):
        """Mutants individuels : chacun naît dans une cellule où vit son parent ; son avantage
        local (croissance relative à la communauté de la cellule) décide s'il s'établit."""
        rng = self.rng
        S = self.genomes.shape[0]
        if S == 0:
            return 0, 0, 0
        ph = self.phenotypes()
        B = hv["B_prev"]
        tot_s = (self.B * self.weights[None, :]).sum(axis=1)
        if tot_s.sum() <= 0:
            return 0, 0, 0
        mu_w = float((tot_s * ph["mutrate"]).sum() / tot_s.sum())
        n_try = int(min(rng.poisson(self.tries_per_myr * h * (0.4 + 0.6 * mu_w)), 4 * self.tries_per_myr))
        if n_try == 0:
            return 0, 0, 0
        pw = tot_s * (0.3 + ph["mutrate"])
        parents = rng.choice(S, size=n_try, p=pw / pw.sum())
        children, cells = [], []
        for p in parents:
            row = self.B[p].astype(np.float64)
            cell = int(rng.choice(self.C, p=row / row.sum()))
            child = gen.mutate(self.genomes[p], rng, int(1 + rng.poisson(0.5 + 3.0 * ph["mutrate"][p])))
            if rng.uniform() < 0.2 and S > 1:
                # transfert horizontal : un gène enzymatique copié d'une souche de la même cellule
                col = self.B[:, cell].astype(np.float64)
                col[p] = 0.0
                if col.sum() > 0:
                    d = int(rng.choice(S, p=col / col.sum()))
                    locus = int(rng.choice(gen.ENZYMES))
                    child[locus] = self.genomes[d][locus]
            children.append(child)
            cells.append(cell)
        children = np.array(children, dtype=np.uint16)
        cells = np.array(cells)
        ph_c = gen.decode(children, self.biochem)
        eff_c = self._efficiency(ph_c, ctx)
        # croissance par unité de biomasse d'un mutant rare, comparée à celle de la communauté locale
        R = {"h2": ctx["R_h2"][cells], "l": ctx["R_light"][cells], "o": hv["R_org"][cells]}
        T = {"h2": hv["T_h2"][cells], "l": hv["T_l"][cells], "o": hv["T_o"][cells]}
        idx = np.arange(len(cells))
        g_mut = np.zeros(len(cells))
        for r, key in (("h2", "e_h2"), ("l", "e_l"), ("o", "e_o")):
            e = eff_c[key][idx, cells].astype(np.float64)
            g_mut += e * e * R[r] / np.maximum(T[r], MUTANT_BIOMASS * e + 1e-30)
        B_cell = B[:, cells].astype(np.float64).sum(axis=0)
        g_res = self.B[:, cells].astype(np.float64).sum(axis=0) / np.maximum(B_cell, 1e-30)
        m = g_mut / np.maximum(g_res, 1e-12)
        p_est = self.establishment_probability(m)
        est = rng.uniform(size=len(cells)) < p_est
        if not est.any():
            return 0, n_try, 0
        sel = np.flatnonzero(est)
        b = np.zeros((sel.size, self.C), dtype=np.float32)
        b[np.arange(sel.size), cells[sel]] = MUTANT_BIOMASS
        csp = [self.strain_species[int(parents[i])] for i in sel]
        o = self._add_strains(children[sel], b, t, csp)
        self._eff = self._eff_append(eff, self._eff_take(eff_c, sel))
        return o, n_try, int(sel.size)

    def _prune(self, t, h, eff):
        """Retire les souches éteintes ; au-delà du nombre maximal, les plus rares (hors mutants récents)."""
        tot_s = (self.B * self.weights[None, :]).sum(axis=1)
        keep = tot_s > 1e-10
        if keep.sum() > self.max_strains:
            young = np.array(self.strain_born) > t - 3.0 * h
            order = np.argsort(np.where(young, np.inf, tot_s))
            n_drop = int(keep.sum() - self.max_strains)
            drop = [i for i in order if keep[i]][:n_drop]
            keep[drop] = False
        if keep.all():
            return 0
        self._eff = self._eff_take(self._eff, keep)
        return self._remove(keep, t)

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
        m = self.body_mass_kg(ph["size"])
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
        hv = self._compete(self._eff, ctx["R_h2"], ctx["R_light"], ctx["R_abio"], floor=0.0)
        mass = self.body_mass_kg(ph["size"])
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
        est = self._mutate_neighbors(t, years, ctx, hv, cell_area, G, stable=False)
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
        hv = self._equilibrate(ctx, env, n=12)
        mass = self.body_mass_kg(ph["size"])
        G = years / self.generation_time_yr(mass)
        gen_mean = float((G * tot_before).sum() / max(tot_before.sum(), 1e-300)) / years
        est = 0
        for _ in range(2):
            est += self._mutate_neighbors(t, years, ctx, hv, cell_area, G, stable=True)
            hv = self._equilibrate(ctx, env, n=8)
            ph = self.phenotypes()
            mass = self.body_mass_kg(ph["size"])
            G = years / self.generation_time_yr(mass)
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
            self._add_strain(g, b, t, parent_species=self.refuge[2] if len(self.refuge) > 2 else None)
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
            hv = self._compete(self._eff, ctx["R_h2"], ctx["R_light"], ctx["R_abio"], floor=1e-12)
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
        if self.genomes.shape[0] == 0:
            self.alive = False
            self.extinct_time = t
            rep.alive = False
            rep.events.append(("extinction", "Toutes les lignées disparaissent : la vie s'éteint sur la planète."))
            return rep
        self._planet_fluxes(rep, fx, env, ctx)
        rep.mutants_tried = self.mut_tried
        rep.mutants_established = self.mut_established
        rep.generations = gen_mean
        rep.individuals = float(self.individuals(self._cell_area).sum()) if self._cell_area is not None else 0.0
        return self._finish_report(t, rep, f_o2, ctx["land"], n_ext, alive_before, est, stress_hint)

    # --------------------------------------------------------------- mutations
    def _neighbor_set(self, p, cell, mu_genome):
        """Toutes les mutations possibles de la souche p : 256 mutations ponctuelles, 20 duplications
        de gènes d'enzymes, et le transfert horizontal de chaque gène d'enzyme des voisines de la
        cellule. Renvoie (génomes, taux par génération)."""
        g0 = self.genomes[p]
        nb = gen.N_LOCI * gen.LOCUS_BITS
        flips = np.repeat(g0[None, :], nb, axis=0)
        k = np.arange(nb)
        flips[k, k // gen.LOCUS_BITS] ^= (1 << (k % gen.LOCUS_BITS)).astype(np.uint16)
        rates = [np.full(nb, mu_genome * (1.0 - P_DUP - P_HGT) / nb)]
        out = [flips]
        dups = []
        for a in gen.ENZYMES:
            for b in gen.ENZYMES:
                if a != b:
                    d = g0.copy()
                    d[b] = g0[a]
                    dups.append(d)
        out.append(np.array(dups, dtype=np.uint16))
        rates.append(np.full(len(dups), mu_genome * P_DUP / len(dups)))
        col = self.B[:, cell].astype(np.float64)
        col[p] = 0.0
        if col.sum() > 0:
            donors = np.argsort(-col)[:3]
            hgt, hr = [], []
            for d in donors:
                if col[d] <= 0:
                    continue
                for locus in gen.ENZYMES:
                    if self.genomes[d][locus] != g0[locus]:
                        h = g0.copy()
                        h[locus] = self.genomes[d][locus]
                        hgt.append(h)
                        hr.append(mu_genome * P_HGT / len(gen.ENZYMES) * col[d] / col.sum())
            if hgt:
                out.append(np.array(hgt, dtype=np.uint16))
                rates.append(np.array(hr))
        return np.concatenate(out, axis=0), np.concatenate(rates)

    def _mutate_neighbors(self, t, years, ctx, hv, cell_area, G, stable=False, max_parents=10, n_cells=6,
                          top_beneficial=3):
        """Évalue toutes les mutations possibles des principales lignées, dans leurs cellules.

        Pour la mutation j de la souche p dans la cellule c :
        * avantage s = g_mutant / ḡ_communauté − 1, calculé avec les ressources et la consommation
          réelles de la cellule ;
        * probabilité de fixation u(s, N) de Kimura, N = individus de p dans c ;
        * nombre attendu de fixations pendant le pas : Λ = N × G × μ_j × u ;
        * la fixation a lieu avec la probabilité 1 − e^(−Λ).
        Parmi les mutants avantagés qui se fixent, seuls les meilleurs l'emportent (interférence
        clonale : dans une grande population asexuée, le mutant le plus avantageux gagne la course).
        Une mutation neutre qui se fixe remplace simplement le génotype parent (dérive génétique).
        """
        rng = self.rng
        S = self.genomes.shape[0]
        if S == 0:
            return 0
        ph = self.phenotypes()
        N = self.individuals(cell_area)
        mu = self.mutation_rate(ph["mutrate"])
        tot_s = (self.B * self.weights[None, :]).sum(axis=1)
        total = float(tot_s.sum())
        if total <= 0:
            return 0
        order = [int(i) for i in np.argsort(-tot_s) if tot_s[i] >= 0.005 * total][:max_parents]
        cand, par, rate, cells_of = [], [], [], {}
        for p in order:
            cs = [int(c) for c in np.argsort(-N[p])[:n_cells] if N[p, c] >= 1.0]
            if not cs:
                continue
            cells_of[p] = cs
            gm, rm = self._neighbor_set(p, cs[0], float(mu[p]))
            cand.append(gm)
            rate.append(rm)
            par.append(np.full(len(gm), p))
        if not cand:
            return 0
        cand = np.concatenate(cand)
        rate = np.concatenate(rate)
        par = np.concatenate(par)
        U = sorted({c for cs in cells_of.values() for c in cs})
        col = {c: i for i, c in enumerate(U)}
        sub = self._ctx_cells(ctx, np.array(U))
        ph_cand = gen.decode(cand, self.biochem)
        eff_c = self._efficiency(ph_cand, sub)
        mass_cand = self.body_mass_kg(ph_cand["size"])
        Rr = {"e_h2": ctx["R_h2"], "e_l": ctx["R_light"], "e_o": hv["R_org"]}
        Tr = {"e_h2": hv["T_h2"], "e_l": hv["T_l"], "e_o": hv["T_o"]}
        B0 = hv["B_prev"].astype(np.float64).sum(axis=0)
        B1 = hv["B_next"].astype(np.float64).sum(axis=0)
        gbar = B1 / np.maximum(B0, 1e-300)
        self.mut_tried += len(cand)
        index = {self.genomes[i].tobytes(): i for i in range(S)}
        new_g, new_rows, new_sp = [], [], []
        moved = 0
        for p, cs in cells_of.items():
            js = np.flatnonzero(par == p)
            ci = np.array([col[c] for c in cs])
            cc = np.array(cs)
            g_mut = np.zeros((len(js), len(cs)))
            for key in ("e_h2", "e_l", "e_o"):
                e = eff_c[key][js][:, ci].astype(np.float64)
                g_mut += e * e * Rr[key][cc][None, :] / np.maximum(Tr[key][cc][None, :],
                                                                    MUTANT_BIOMASS * e + 1e-300)
            sel = g_mut / np.maximum(gbar[cc][None, :], 1e-300) - 1.0
            Nl = np.maximum(N[p, cc], 1.0)[None, :]
            u = self.fixation_probability(sel, Nl)
            Lam = Nl * G[p] * rate[js][:, None] * u
            hit = rng.uniform(size=Lam.shape) < -np.expm1(-Lam)
            if not hit.any():
                continue
            neutral = np.abs(sel) * Nl < 1.0
            bhit = hit & (sel > 0) & ~neutral
            nhit = hit & neutral
            s_best = np.where(bhit, sel, -np.inf).max(axis=1)
            benef = np.flatnonzero(np.isfinite(s_best))
            benef = benef[np.argsort(-s_best[benef])][:top_beneficial]
            # dérive : au plus une substitution neutre par lignée et par pas
            neu = np.flatnonzero(nhit.any(axis=1))
            picks = [(int(j), bhit) for j in benef]
            if neu.size:
                picks.append((int(rng.choice(neu)), None))
            for j, mask in picks:
                genome = cand[js[j]]
                key = genome.tobytes()
                row = np.zeros(self.C, dtype=np.float64)
                for k, c in enumerate(cs):
                    if mask is None:
                        if not nhit[j, k]:
                            continue
                    elif not mask[j, k]:
                        continue
                    if mask is None or stable:
                        # fixation acquise : le mutant remplace son parent dans la cellule
                        take = float(self.B[p, c])
                        self.B[p, c] -= take
                        row[c] += take
                    else:
                        # nouvelle lignée établie : environ 1/s individus, au plus 1 % de la population
                        n0 = float(np.clip(1.0 / sel[j, k], 1.0, max(0.01 * N[p, c], 1.0)))
                        row[c] += n0 * mass_cand[js[j]] / (BIOMASS_KG_PER_M2 * cell_area[c])
                if row.sum() <= 0:
                    continue
                moved += 1
                if key in index:
                    i = index[key]
                    if i < S:
                        self.B[i] += row.astype(np.float32)
                    else:
                        new_rows[i - S] += row
                    continue
                index[key] = S + len(new_g)
                new_g.append(genome)
                new_rows.append(row)
                new_sp.append(self.strain_species[p])
        self.mut_established += moved
        if not new_g:
            return 0
        new_g = np.array(new_g, dtype=np.uint16)
        o = self._add_strains(new_g, np.array(new_rows, dtype=np.float32), t, new_sp)
        self._eff = self._eff_append(self._eff, self._efficiency(gen.decode(new_g, self.biochem), ctx))
        return o

    @staticmethod
    def fixation_probability(s, N):
        """Probabilité de fixation d'un mutant (Kimura 1962) : (1 − e^(−2s)) / (1 − e^(−2Ns)).

        s est l'avantage sélectif par génération, N la taille de la population locale. Un mutant
        avantagé se fixe avec une probabilité ≈ 2s ; un mutant neutre avec 1/N ; un mutant
        désavantagé presque jamais dans une grande population.
        """
        s = np.asarray(s, dtype=float)
        N = np.asarray(N, dtype=float)
        x = np.clip(-2.0 * s, -700.0, 700.0)
        y = np.clip(-2.0 * N * s, -700.0, 700.0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            u = np.expm1(x) / np.expm1(y)
        neutral = np.abs(N * s) < 1e-8
        return np.where(neutral, 1.0 / N, np.clip(np.nan_to_num(u, nan=0.0), 0.0, 1.0))

    # ===================================================================== pas
    def step(self, t, dt, env: BioEnv, stress_hint: str = "") -> BioReport:
        rep = BioReport()
        rng = self.rng
        C = self.C
        w = self.weights
        # refuge souterrain après une stérilisation
        if self.B.shape[0] == 0:
            if self.refuge is not None and env.ocean.any():
                g, t_ref = self.refuge[0], self.refuge[1]
                if t - t_ref < 200.0:
                    vent_cells = np.flatnonzero(env.ocean & (env.vents > 0.3))
                    if vent_cells.size == 0:
                        vent_cells = np.flatnonzero(env.ocean)
                    b = np.zeros(C)
                    b[int(rng.choice(vent_cells))] = 1e-3
                    sid_parent = self.refuge[2] if len(self.refuge) > 2 else None
                    self._add_strain(g, b, t, parent_species=sid_parent)
                    rep.events.append(("vie", "Des microbes réfugiés dans la croûte profonde recolonisent "
                                              "l'océan : la vie a survécu à la stérilisation de la surface."))
                    self.refuge = None
                    self.alive = True
                else:
                    self.refuge = None
            if self.B.shape[0] == 0:
                rep.alive = False
                self.alive = False
                return rep

        f_o2 = max(env.f_o2, 0.0)
        self.f_o2 = f_o2
        ctx = self._context(env)
        ocean, land = ctx["ocean"], ctx["land"]
        R_h2, R_light, R_abio = ctx["R_h2"], ctx["R_light"], ctx["R_abio"]
        nut_glob = ctx["nut_glob"]
        self._eff = self._efficiency(self.phenotypes(), ctx)

        # ------------------------------------------------------- générations successives
        # Le pas planétaire est découpé en sous-pas biologiques. À chaque sous-pas : dispersion,
        # compétition pour les ressources (sélection), puis apparition de mutants individuels
        # dont le sort (établissement ou disparition) dépend de leur avantage local.
        n_sub = max(1, int(round(dt / self.substep)))
        h = dt / n_sub
        originations = 0
        n_ext = 0
        alive_before = self._significant_species()
        flux_acc = None
        for k in range(n_sub):
            t_k = t - dt + (k + 1) * h
            self.B = self._disperse(self.B, self.phenotypes(), env, h)
            harvest = self._compete(self._eff, R_h2, R_light, R_abio)
            fx = self._harvest_fluxes(harvest, self._eff, ctx)
            flux_acc = fx if flux_acc is None else {key: flux_acc[key] + fx[key] for key in fx}
            o, tried, est = self._mutate(t_k, h, self._eff, ctx, harvest)
            originations += o
            self.mut_tried += tried
            self.mut_established += est
            n_ext += self._prune(t_k, h, self._eff)
            if self.genomes.shape[0] == 0:
                break
        ph = self.phenotypes()
        S = self.genomes.shape[0]
        rep.extinctions = n_ext
        rep.originations = originations

        # ----------------------------------------------------------- flux planétaires
        if flux_acc is not None:
            fx = {key: v / n_sub for key, v in flux_acc.items()}
        else:
            fx = {"P_ox": 0.0, "P_tot": 0.0, "cov_h2": 0.0, "anox_frac": 0.0, "meth_cov": 0.0}
        self._planet_fluxes(rep, fx, env, ctx)
        rep.mutants_tried = self.mut_tried
        rep.mutants_established = self.mut_established

        if S == 0:
            self.alive = False
            self.extinct_time = t
            rep.alive = False
            rep.events.append(("extinction", "Toutes les lignées disparaissent : la vie s'éteint sur la planète."))
            rep.fluxes = {}
            return rep

        return self._finish_report(t, rep, f_o2, land, n_ext, alive_before, originations, stress_hint)

    def _planet_fluxes(self, rep, fx, env, ctx):
        """Flux de la biosphère vers la planète (O2, CH4, H2, végétation), à partir des récoltes."""
        C = self.C
        land = ctx["land"]
        S = self.genomes.shape[0]
        ph = self.phenotypes()
        o2_av = ctx["o2_av"]
        h2_uptake = float(np.clip(0.9 * fx["cov_h2"] + 3.0 * fx["anox_frac"], 0.0, 0.95))
        ox_rel = fx["P_ox"] / P_EARTH_REF
        has_meth = float(np.clip(fx["meth_cov"] * 20.0, 0.0, 1.0))
        ch4_org = CH4_BIO_EARTH * (fx["P_tot"] / P_EARTH_REF) * has_meth * 0.3
        ch4 = 0.25 * env.h2_supply * min(fx["meth_cov"] * 1.5, 0.95) + ch4_org
        # végétation : producteurs terrestres (les grands organismes comptent plus que les tapis microbiens)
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
        S = self.genomes.shape[0]
        # ---------------------------------------------------------------- diagnostics
        tot_s = (self.B * w[None, :]).sum(axis=1)
        total = float(tot_s.sum())
        rep.total_biomass = total
        rep.n_strains = S
        alive_species = sorted(set(self.strain_species))
        rep.n_species = len(alive_species)
        rep.n_species_total = len(self.species)
        guild_of = np.array([self._classify(ph, i, f_o2) for i in range(S)])
        gb = {}
        for k, name in enumerate(GUILDS):
            gb[name] = float(tot_s[guild_of == k].sum())
        rep.guild_biomass = gb
        cell_tot = self.B.sum(axis=0)
        dom = np.argmax(self.B, axis=0)
        self.guild_map = np.where(cell_tot > 0, guild_of[dom], -1).astype(np.int8)
        rep.land_cover = float(((cell_tot > 0.01) & land).sum() / max(land.sum(), 1))
        wts = tot_s / max(total, 1e-30)
        rep.mean_traits = {k: float((v * wts).sum()) for k, v in ph.items()}
        rep.mean_traits["oxygenic"] = float((ph["ps1"] * ph["ps2"] * wts).sum())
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
        share = tot_s / max(total, 1e-30)
        sig = share > 0.005

        def best(mask, innovation=None):
            idx = np.flatnonzero(mask & sig)
            if idx.size == 0:
                return None
            i = int(idx[np.argmax(tot_s[idx])])
            sp = self.species[self.strain_species[i]]
            if innovation is None or innovation in self.transitions:
                return sp
            k = {"chimio": 0, "methano": 1, "anox": 2, "oxy": 3, "resp": 5}[innovation]
            if GUILDS[k] != sp.guild:
                # innovation clé dans une lignée : la souche fonde une nouvelle espèce
                sid = self.next_sid
                self.next_sid += 1
                traits = self._traits(ph, i)
                name = f"{self.names.genus()} {NameGenerator.epithet(traits | {'guild': k})}"
                sp = Species(sid, name, sp.sid, float(t), self.genomes[i].copy(), GUILDS[k], traits)
                self.species[sid] = sp
                self.strain_species[i] = sid
            return sp

        sp = best(ph["chemo"] > 0.5, "chimio")
        if sp:
            self._first("chimio", t, f"Chimiolithotrophie efficace : {sp.name} tire son énergie de l'hydrogène "
                                     f"des sources hydrothermales.", rep)
        sp = best(ph["methano"] > 0.5, "methano")
        if sp:
            self._first("methano", t, f"Méthanogenèse : {sp.name} produit du méthane, un puissant gaz à effet de serre.", rep)
        sp = best((ph["ps1"] > 0.5) & (ph["ps1"] * ph["ps2"] < 0.3), "anox")
        if sp:
            self._first("anox", t, f"Photosynthèse anoxygénique : {sp.name} capte la lumière de l'étoile "
                                   f"(sans produire d'oxygène).", rep)
        sp = best(ph["ps1"] * ph["ps2"] > 0.3, "oxy")
        if sp:
            self._first("oxy", t, f"Photosynthèse oxygénique : {sp.name} casse l'eau et libère de l'O2 — "
                                  f"la chimie de la planète va changer.", rep)
        o2_av = f_o2 / (f_o2 + 2e-3)
        sp = best((ph["resp"] > 0.5) & (ph["hetero"] > 0.4), "resp") if o2_av > 0.1 else None
        if sp:
            self._first("resp", t, f"Respiration aérobie : {sp.name} brûle la matière organique avec l'oxygène, "
                                   f"un rendement énergétique bien supérieur.", rep)
        sp = best((ph["size"] > 0.7) & (ph["resp"] > 0.4)) if f_o2 > 1e-4 else None
        if sp:
            sp.complexity = "cellule complexe"
            self._first("euk", t, f"Cellules complexes : {sp.name}, de grande taille et respirant l'oxygène, "
                                  f"ouvre la voie à la complexité.", rep)
        if "euk" in self.transitions:
            sp = best((ph["size"] > 0.88) & (ph["resp"] > 0.4)) if f_o2 > 1e-3 else None
            if sp:
                sp.complexity = "multicellulaire"
                self._first("multi", t, f"Multicellularité : {sp.name} forme des organismes de nombreuses cellules.", rep)
        land_b = (self.B[:, land].sum(axis=1) if land.any() else np.zeros(len(tot_s)))
        land_share = land_b.sum() / max(self.B.sum(), 1e-30)
        if land_share > 0.05:
            i = int(np.argmax(land_b))
            spn = self.species[self.strain_species[i]]
            self._first("land", t, f"Premiers tapis microbiens sur les terres émergées : {spn.name} "
                                   f"résiste à la dessiccation et aux UV.", rep)
        if land_share > 0.05 and "multi" in self.transitions:
            idx = np.flatnonzero((ph["size"] > 0.85) & (ph["ps1"] * ph["ps2"] > 0.3) & (land_b > 0))
            if idx.size:
                i = idx[np.argmax(land_b[idx])]
                spn = self.species[self.strain_species[i]]
                spn.complexity = "plante terrestre"
                self._first("plants", t, f"Conquête des continents par les plantes : {spn.name} couvre les terres ; "
                                         f"les racines accélèrent l'altération des roches.", rep)
        if f_o2 > 0.01:
            sp = best((ph["hetero"] > 0.7) & (ph["resp"] > 0.6) & (ph["size"] > 0.9)
                      & (ph["ps1"] * ph["ps2"] < 0.2))
            if sp:
                sp.complexity = "animal"
                self._first("animals", t, f"Animaux : {sp.name}, prédateur mobile et multicellulaire, "
                                          f"se nourrit d'autres êtres vivants.", rep)
        if f_o2 > 0.05 and "animals" in self.transitions:
            sp = best((ph["hetero"] > 0.8) & (ph["resp"] > 0.8) & (ph["size"] > 0.97)
                      & (ph["ps1"] * ph["ps2"] < 0.2))
            if sp:
                sp.complexity = "grand animal"
                self._first("big", t, f"Grands animaux à système nerveux : {sp.name} domine les réseaux "
                                      f"trophiques.", rep)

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
        """Stérilisation de la surface : seuls des chimiotrophes profonds peuvent survivre."""
        if self.B.shape[0] == 0:
            return 0
        ph = self.phenotypes()
        refuge = None
        cand = np.flatnonzero(ph["chemo"] + ph["methano"] > 0.3)
        if cand.size and self.rng.uniform() < 0.5:
            i = int(cand[np.argmax(self.B[cand].sum(axis=1))])
            refuge = (self.genomes[i].copy(), float(t), self.strain_species[i])
        n = self._remove(np.zeros(self.genomes.shape[0], dtype=bool), t)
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

    def phylogeny(self):
        """Liste des espèces (pour l'arbre phylogénétique)."""
        return sorted(self.species.values(), key=lambda s: s.born)

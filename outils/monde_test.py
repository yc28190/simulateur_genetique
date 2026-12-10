"""Monde d'essai à environnement fixe : une biosphère seule, sans géologie ni climat variables.

Il sert à comparer des planètes (graines) entre elles toutes choses égales par ailleurs : même grille, même
océan, mêmes sources hydrothermales, même température. Seule la biochimie de la planète (tirée de la graine)
et le hasard de l'évolution diffèrent.

Deux tailles :

* ``essai`` : grille 32 × 64, 160 lignées suivies, réglages par défaut des mutations ; pas stables de 2 Ma.
  C'est la configuration des essais documentés (séries A et B, docs/reprise.md) ;
* ``complet`` : grille 48 × 96, 300 lignées, mutations du préréglage ``complet`` (20 lignées × 10 régions,
  30 manches) ; pas stables de 2,5 Ma. Elle sert à mesurer le coût d'un pas stable de la biosphère.

Modes : ``A`` reste sans oxygène ; ``B`` impose une atmosphère oxygénée (21 % d'O2) après ``oxygen_step`` pas,
pour voir ce que l'oxygène rend possible indépendamment de l'apparition de la photosynthèse oxygénique.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulateur.biosphere import BioEnv, Biosphere
from simulateur.grid import SphericalGrid
from simulateur.names import NameGenerator

R_PLANET = 6.371e6
SEQUENCES = ["AABBAB", "BABAAB", "ABBBAA", "BBABAB", "AABABB", "BAABBA"]   # polymères du premier génome

SIZES = {
    "essai": dict(nlat=32, nlon=64, n_land=600, n_vents=60, max_strains=160, kw={}, dt=2.0e6,
                  site="premier"),
    "complet": dict(nlat=48, nlon=96, n_land=1350, n_vents=135, max_strains=300,
                    kw=dict(substep_myr=0.5, mutants_per_myr=30, mut_parents=20, mut_cells=10, stable_rounds=30),
                    dt=2.5e6, site="océan"),
}


@dataclass
class World:
    bio: Biosphere
    env: BioEnv
    area: np.ndarray
    t: float
    dt: float


def make_env(g: SphericalGrid, n_land: int, n_vents: int) -> BioEnv:
    """Océan tempéré (300 K) sans oxygène, quelques terres, sources hydrothermales tirées une fois pour toutes."""
    n = g.size
    rng = np.random.default_rng(1)
    ocean = np.ones(n, bool)
    ocean[:n_land] = False
    vents = np.zeros(n)
    vents[rng.choice(n, n_vents, replace=False)] = 1.0
    u = 0.1 * np.cos(g.LAT.ravel() * 3)
    v = np.zeros(n)
    return BioEnv(T=np.full(n, 300.0), ocean=ocean, land=~ocean, sea_ice=np.zeros(n), snow=np.zeros(n),
                  insolation=np.full(n, 340.0), precip=np.ones(n), vents=vents, upwelling=np.full(n, 0.3),
                  coast=np.zeros(n), f_o2=0.0, p_h2=1e-4, uv=1.0, weathering_rel=1.0, h2_supply=1e19,
                  reductant=0.8, u=u, v=v, p_co2=1e-2, p_ch4=1e-4, so2_rel=1.0)


def oxygenate(env: BioEnv):
    """Atmosphère oxygénée imposée (mode B)."""
    env.f_o2 = 0.21
    env.p_h2 = 1e-6


def make_world(seed: int, size: str = "essai", warmup: bool = True) -> World:
    """Biosphère d'une planète (graine), ensemencée dans une source hydrothermale, puis 14 jours et 5 ans en
    temps réel pour que la première population s'installe."""
    p = SIZES[size]
    g = SphericalGrid(p["nlat"], p["nlon"])
    area = g.weights.ravel() * 4 * np.pi * R_PLANET ** 2
    env = make_env(g, p["n_land"], p["n_vents"])
    bio = Biosphere(g, np.random.default_rng(seed), NameGenerator(np.random.default_rng(seed)),
                    max_strains=p["max_strains"], **p["kw"])
    bio.set_cell_area(area)
    vents = np.flatnonzero(env.vents > 0)
    # « premier » : la première source de la liste, comme dans les essais documentés (elle peut être sur une
    # terre : la première cellule rejoint alors l'océan voisin) ; « océan » : la première source océanique
    site = int(vents[0]) if p["site"] == "premier" else int(np.flatnonzero((env.vents > 0) & env.ocean)[0])
    w = World(bio, env, area, 0.0, p["dt"])
    record_hook(bio)                                   # sans effet tant qu'on ne lit pas bio._rec
    bio.seed(0.0, site, "vent", 340.0, SEQUENCES, env, expression=0.2)
    if warmup:
        for _ in range(14):
            bio.step_realtime(w.t, 1 / 365, env, area)
            w.t += 1 / 365
        for _ in range(60):
            bio.step_realtime(w.t, 1 / 12, env, area)
            w.t += 1 / 12
    return w


def record_hook(bio: Biosphere):
    """Garde le génome de chaque lignée au moment où elle s'établit (``bio._rec``, lignée → (génome, t)).

    Le registre des lignées ne garde que le texte des mutations ; ce relevé permet de redessiner chaque
    ancêtre d'un organisme (voir ``outils.lignee``)."""
    bio._rec = {}
    orig = bio._add_strains

    def add(genomes, biomass, t, parent_species, lineage=None, lids=None):
        s0 = len(bio.genomes)
        out = orig(genomes, biomass, t, parent_species, lineage, lids)
        for j in range(s0, len(bio.genomes)):
            lid = bio.strain_lineage[j]
            if lid not in bio._rec:
                bio._rec[lid] = (bio.genomes[j].copy(), float(t))
        return out

    bio._add_strains = add


def unhook(bio: Biosphere):
    """Retire l'enregistreur (pour pouvoir sauvegarder la biosphère avec pickle)."""
    bio.__dict__.pop("_add_strains", None)

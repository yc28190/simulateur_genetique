"""Volcanisme terrestre et sous-marin, dégazage et cycle profond de l'eau.

Sources de magma :

* dorsales : volume = surface de croûte neuve × épaisseur de croûte ;
* arcs de subduction : ~1.5 km de magma par m² de plaque plongeante, plus le
  CO2 recyclé des carbonates subduits et l'eau libérée par le panneau ;
* points chauds et grandes provinces magmatiques (LIP) ;
* couvercle stagnant : volcanisme de panaches (« heat pipe »).

Chaque éruption est sous-marine ou aérienne selon l'altitude de la cellule par
rapport au niveau de la mer. Les éruptions sous-marines dégazent moins d'eau
(pression) et alimentent des sources hydrothermales (sites potentiels pour la
chimie prébiotique et pour les chimiotrophes).

La composition des gaz dépend de l'état redox du manteau (ΔIW) : un manteau
réduit émet beaucoup de H2 et de CO (puits d'oxygène majeur).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RHO_MAGMA = 2900.0
EARTH_NEW_CRUST_AREA = 3.0e12      # m²/Myr (≈ 3 km²/an)


@dataclass
class Volcano:
    cell: int
    kind: str          # 'dorsale', 'arc', 'point chaud', 'LIP', 'panache'
    submarine: bool
    intensity: float


@dataclass
class VolcanicReport:
    co2_mol_myr: float = 0.0
    h2o_kg_myr: float = 0.0
    h2_mol_myr: float = 0.0
    co_mol_myr: float = 0.0
    ch4_abiotic_mol_myr: float = 0.0
    so2_mol_myr: float = 0.0
    regassing_kg_myr: float = 0.0
    h2o_mantle_kg_myr: float = 0.0          # part de l'eau dégazée venant du manteau
    carbonate_subducted_mol_myr: float = 0.0
    fe_oxidation_capacity_mol_myr: float = 0.0
    magma_km3_yr: float = 0.0
    subaerial_fraction: float = 0.0
    vents: np.ndarray | None = None          # intensité hydrothermale par cellule (océan)
    volcanoes: list = field(default_factory=list)
    lip_events: list = field(default_factory=list)


class Volcanism:
    def __init__(self, grid, rng):
        self.grid = grid
        self.rng = rng

    def compute(self, dt, tec_report, interior, elevation, sea_level, ocean_mask,
                seafloor_carbonate_mol, ocean_area, crust_age, delta_iw):
        g = self.grid
        C = g.size
        elev = elevation.ravel()
        submarine = (elev < sea_level)
        ocean = ocean_mask.ravel()
        T_m = interior.T_m
        mw_conc = interior.water_mantle / interior.Mm
        c_conc = interior.carbon_mantle_frac
        rep = VolcanicReport()
        vents = np.zeros(C)
        volcanoes = []
        area_cells = g.area(interior.R).ravel()

        # --- volumes de magma [m³/Myr]
        h_new = interior.state.ocean_crust_km * 1000.0 if interior.state else 7000.0
        V_ridge = tec_report.new_crust_area / max(dt, 1e-9) * h_new
        melt = max((T_m - 1350.0) / 250.0, 0.05) ** 1.5
        V_arc = tec_report.subducted_area / max(dt, 1e-9) * 1500.0 * min(melt, 2.0)
        V_hot = sum(s for _, s in tec_report.hotspot_cells) * 1.0e15
        V_lip = sum(v for _, v in tec_report.lips) / max(dt, 1e-9)
        V_plume = 0.0
        if interior.regime == "stagnant":
            V_plume = 4.0e15 * (interior.state.q_surface / 0.087) ** 2 * melt
        V_tot = V_ridge + V_arc + V_hot + V_lip + V_plume
        rep.magma_km3_yr = V_tot / 1e9 / 1e6

        # --- fractions sous-marines
        def sub_frac(cells):
            if len(cells) == 0:
                return 1.0
            return float(submarine[np.asarray(cells, dtype=int)].mean())

        f_ridge = sub_frac(tec_report.new_crust_cells)
        f_arc = sub_frac(tec_report.arc_cells)
        f_hot = sub_frac([c for c, _ in tec_report.hotspot_cells])
        f_lip = sub_frac([c for c, _ in tec_report.lips])
        V_sub = V_ridge * f_ridge + V_arc * f_arc + V_hot * f_hot + V_lip * f_lip + V_plume * 0.5
        rep.subaerial_fraction = 1.0 - V_sub / max(V_tot, 1.0)

        mass = lambda V: V * RHO_MAGMA
        # --- CO2 (fraction massique dégazée ∝ carbone du manteau)
        x_co2 = 0.0012 * (c_conc / 1e-4)
        co2 = mass(V_tot) * x_co2 / 0.044
        # recyclage des carbonates subduits
        frac_sub = tec_report.subducted_area / max(ocean_area, 1.0)
        carb_sub = seafloor_carbonate_mol * min(frac_sub, 1.0)
        co2 += 0.5 * carb_sub / max(dt, 1e-9)
        rep.carbonate_subducted_mol_myr = carb_sub / max(dt, 1e-9)
        rep.co2_mol_myr = co2

        # --- eau : cycle profond
        x_h2o = min(0.06, 10.0 * mw_conc)
        h2o_mantle = mass(V_tot - V_arc) * x_h2o * (0.4 * (1 - rep.subaerial_fraction) + 0.9 * rep.subaerial_fraction)
        slab_water = tec_report.subducted_area / max(dt, 1e-9) * 2000.0 * RHO_MAGMA * 0.02
        eff = float(np.clip((1900.0 - T_m) / 400.0, 0.05, 0.9))     # régazage efficace si manteau froid
        rep.regassing_kg_myr = slab_water * eff
        h2o = h2o_mantle + slab_water * (1 - eff)
        # le manteau ne peut pas dégazer plus qu'il ne contient
        h2o_mantle = min(h2o_mantle, 0.2 * interior.water_mantle / max(dt, 1e-9))
        rep.h2o_kg_myr = h2o_mantle + slab_water * (1 - eff)
        rep.h2o_mantle_kg_myr = h2o_mantle

        # --- gaz réduits selon le redox du manteau
        r = 10 ** (-0.5 * delta_iw)
        h2o_mol = rep.h2o_kg_myr / 0.018
        rep.h2_mol_myr = r * h2o_mol
        rep.co_mol_myr = r * co2 * 0.5
        # serpentinisation aux dorsales : H2 et un peu de CH4 abiotique
        serp = 3.0e17 * tec_report.new_crust_area / max(dt, 1e-9) / EARTH_NEW_CRUST_AREA * (1 + 2 * max(melt - 1, 0))
        rep.h2_mol_myr += serp
        rep.ch4_abiotic_mol_myr = 0.05 * serp
        rep.so2_mol_myr = mass(V_tot) * rep.subaerial_fraction * 0.001 / 0.064
        # oxydation du fer de la croûte neuve (puits potentiel d'O2)
        rep.fe_oxidation_capacity_mol_myr = mass(V_ridge) * 0.08 / 0.072 * 0.1 * 0.25

        # --- sources hydrothermales et carte des volcans
        def add(cells, kind, weight):
            for c in np.asarray(cells, dtype=int):
                if submarine[c] and ocean[c]:
                    vents[c] += weight
                volcanoes.append(Volcano(int(c), kind, bool(submarine[c]), float(weight)))

        if len(tec_report.new_crust_cells):
            add(tec_report.new_crust_cells, "dorsale", 1.0)
        if len(tec_report.arc_cells):
            add(tec_report.arc_cells, "arc", 0.6)
        for c, s in tec_report.hotspot_cells:
            add([c], "point chaud", 1.0 + 3.0 * s)
        for c, v in tec_report.lips:
            add([c], "LIP", 5.0)
            rep.lip_events.append((c, v, bool(submarine[c])))
        if interior.regime == "stagnant" and V_plume > 0:
            n = max(1, int(V_plume / 2e15))
            cells = self.rng.integers(0, C, n)
            add(cells, "panache", 1.0)
        # circulation hydrothermale diffuse sur la croûte jeune
        young = (crust_age < 10.0) & ocean & submarine
        vents[young] += 0.3
        rep.vents = vents.reshape(g.shape)
        rep.volcanoes = volcanoes
        return rep

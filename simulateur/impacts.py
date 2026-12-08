"""Impacts tardifs d'astéroïdes et de comètes.

Le flux d'impacteurs décroît exponentiellement après la formation (fin de
l'accrétion, « bombardement tardif ») vers un fond constant. Tailles tirées
d'une loi de puissance brisée N(>D) ∝ D⁻² (5-10 km) puis D⁻³ (~1 impact ≥ 10 km par
100 Myr aujourd'hui). Effets selon l'énergie E = ½ m v² :

* cratère (modifie la topographie pour les grands impacteurs) ;
* crise biologique : fraction de biomasse tuée 1 - exp(-(E/E₀)^0.6) ;
* vaporisation partielle ou totale des océans (stérilisation) pour E > 10²⁶ J ;
* apport d'eau et de molécules organiques (comètes) ;
* destruction de la planète si l'énergie dépasse l'énergie de liaison
  gravitationnelle (impact catastrophique, extrêmement rare).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import G, L_VAP, CP_WATER


@dataclass
class Impact:
    time: float
    diameter_km: float
    energy: float
    cell: int
    comet: bool
    kill_fraction: float
    ocean_vaporized: float     # fraction de l'océan vaporisée
    water_delivered_kg: float
    crater_km: float
    disruptive: bool = False


class ImpactModel:
    def __init__(self, grid, rng, planet_mass, planet_radius):
        self.grid = grid
        self.rng = rng
        self.M = planet_mass
        self.R = planet_radius
        self.binding = 3.0 * G * planet_mass ** 2 / (5.0 * planet_radius)

    def rate_ge5km(self, t_myr):
        """Nombre d'impacteurs de diamètre ≥ 5 km par Myr (≈ 1 impact ≥ 10 km par 100 Myr aujourd'hui)."""
        return 0.04 * (1.0 + 5e3 * np.exp(-t_myr / 70.0))

    def step(self, t, dt, ocean_mass):
        rng = self.rng
        n = rng.poisson(self.rate_ge5km(t) * dt)
        n = min(n, 2000)
        out = []
        if n == 0:
            return out
        # loi de puissance brisée : N(>D) ∝ D⁻² jusqu'à 10 km, puis D⁻³ (les très gros corps sont rares)
        D = 5.0 * rng.uniform(0, 1, n) ** -0.5
        big = D >= 10.0
        D[big] = 10.0 * rng.uniform(0, 1, int(big.sum())) ** (-1.0 / 3.0)
        D = np.minimum(D, 1500.0)
        # on ne garde en détail que les impacteurs ≥ 10 km (les autres : effet négligeable à l'échelle globale)
        for d in D[D >= 10.0]:
            comet = rng.uniform() < 0.1
            rho = 600.0 if comet else 3000.0
            v = (rng.uniform(15, 30) if not comet else rng.uniform(30, 60)) * 1e3
            m = rho * np.pi * (d * 1e3) ** 3 / 6.0
            E = 0.5 * m * v ** 2
            # fraction de la biomasse tuée (hiver d'impact, incendies, acidification) ; les microbes
            # y résistent bien mieux que les grands organismes (voir biosphère)
            kill = float(min(1.0 - np.exp(-(E / 1.0e24) ** 0.6), 0.995))
            evap_energy = max(ocean_mass, 1.0) * (L_VAP + CP_WATER * 80.0)
            vap = float(np.clip(0.3 * E / evap_energy, 0.0, 1.0))
            water = m * (0.4 if comet else 0.02)
            crater = 10.0 * d ** 0.85
            cell = int(rng.integers(0, self.grid.size))
            out.append(Impact(t, float(d), float(E), cell, bool(comet), kill, vap, float(water), float(crater),
                              disruptive=bool(E > 0.5 * self.binding)))
        return out

    def apply_crater(self, tectonics, impact):
        """Creuse un bassin d'impact sur la croûte (impacts ≥ ~100 km de cratère)."""
        if impact.crater_km < 150.0:
            return
        g = self.grid
        center = g.xyz_flat[impact.cell]
        ang = impact.crater_km * 1e3 / self.R / 2.0
        d = np.arccos(np.clip(g.xyz_flat @ center, -1, 1))
        basin = d < ang
        rim = (d >= ang) & (d < 1.5 * ang)
        tectonics.thick[basin] = np.maximum(tectonics.thick[basin] - 4.0, 3.0)
        tectonics.thick[rim] += 1.5
        tectonics.volc[basin] += 0.5

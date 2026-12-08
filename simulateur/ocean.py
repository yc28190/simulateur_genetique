"""Océans : niveau marin, vents, courants de surface et remontées d'eau.

* **Niveau marin** : on cherche le niveau s tel que le volume des bassins
  sous s égale le volume d'eau liquide (dichotomie sur l'hypsométrie). Les
  calottes de glace continentales stockent de l'eau et font baisser la mer.
* **Vents** : profil zonal de tension (alizés, vents d'ouest, …) dont le
  nombre de cellules dépend de l'extension de la cellule de Hadley, donc de
  la vitesse de rotation de la planète.
* **Courants** : équation de vorticité barotrope de Stommel sur les bassins
  réels (côtes = parois) :

      r ∇²ψ + β ∂ψ/∂x = rot(τ) / ρ

  résolue par sur-relaxation (SOR rouge-noir). On obtient des gyres avec des
  courants de bord ouest intensifiés (type Gulf Stream / Kuroshio), qui
  émergent de β = ∂f/∂y, sans être programmés.
* **Upwelling** : divergence du transport d'Ekman (M = τ × k / ρf) avec
  transport nul à la côte : remontées équatoriales et côtières riches en
  nutriments (couplées à la biologie).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import RHO_SEAWATER

RHO_AIR = 1.2


def solve_sea_level(elevation, area, volume, ice_volume=0.0):
    """Niveau marin [m] tel que Σ A · max(0, s - e) = volume liquide."""
    V = max(volume - ice_volume, 0.0)
    if V <= 0:
        return float(elevation.min()) - 1.0
    e = elevation.ravel()
    a = area.ravel()
    lo, hi = float(e.min()), float(e.max()) + V / a.sum() + 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        vol = (a * np.clip(mid - e, 0.0, None)).sum()
        if vol > V:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def wind_stress(lat_rad, hadley_deg, pressure_bar):
    """Tension de vent zonale [N/m²] (négatif = vers l'ouest)."""
    n = 90.0 / max(hadley_deg, 10.0)
    tau0 = 0.1 * float(np.clip(pressure_bar, 0.05, 5.0)) ** 0.7
    return -tau0 * np.cos(n * lat_rad) * np.cos(lat_rad) ** 0.3


@dataclass
class OceanState:
    psi: np.ndarray        # fonction de courant [Sv]
    u: np.ndarray          # m/s (vers l'est)
    v: np.ndarray          # m/s (vers le nord)
    upwelling: np.ndarray  # indice 0..1
    max_speed: float
    gyre_sv: float


class OceanCirculation:
    H_UPPER = 250.0   # profondeur effective de la couche de surface [m]

    def __init__(self, grid, radius, rotation_period_h):
        self.grid = grid
        self.R = radius
        self.set_rotation(rotation_period_h)
        self.psi = np.zeros(grid.shape)

    def set_rotation(self, rotation_period_h):
        self.omega = 2 * np.pi / (rotation_period_h * 3600.0)

    def solve(self, ocean_mask, hadley_deg, pressure_bar, iters=600, tol=1e-4) -> OceanState:
        g = self.grid
        R = self.R
        lat = g.LAT
        dx = R * np.maximum(g.COSLAT, 1e-3) * g.dlon
        dy = R * g.dlat
        beta = 2 * self.omega * np.cos(lat) / R
        # frottement : couche limite de Stommel résolue par la grille (largeur ≥ 1 maille)
        r = 2 * self.omega / R * (R * g.dlon) * 1.0
        taux = wind_stress(lat, hadley_deg, pressure_bar)
        # rot(τ) = -(1/R cosφ) ∂(τx cosφ)/∂φ
        tc = taux * np.cos(lat)
        dtc = (g.shift_north(tc) - g.shift_south(tc)) / (2 * g.dlat)
        curl = -dtc / (R * np.maximum(np.cos(lat), 1e-3))
        F = curl / RHO_SEAWATER

        wet = ocean_mask & (np.abs(g.LAT) < np.radians(80.0))
        if wet.sum() < 4:
            self.psi = np.zeros(g.shape)
            z = np.zeros(g.shape)
            return OceanState(z, z, z, z, 0.0, 0.0)
        cE = r / dx ** 2 + beta / dx
        cW = r / dx ** 2
        cN = r / dy ** 2
        cS = r / dy ** 2
        cC = cE + cW + cN + cS
        psi = self.psi * wet
        jj, ii = np.indices(g.shape)
        red = ((jj + ii) % 2 == 0) & wet
        black = ((jj + ii) % 2 == 1) & wet
        # sur-relaxation ; le système n'étant pas symétrique (terme β), on revient à un
        # facteur plus prudent si l'itération diverge
        psi0 = psi.copy()
        k = 0
        for omega_sor in (1.85, 1.3, 1.0):
            psi = psi0.copy()
            diverged = False
            for k in range(iters):
                maxd = 0.0
                for m in (red, black):
                    new = (cE * g.shift_east(psi) + cW * g.shift_west(psi) + cN * g.shift_north(psi)
                           + cS * g.shift_south(psi) - F) / cC
                    d = (new - psi) * m
                    psi = psi + omega_sor * d
                    maxd = max(maxd, float(np.abs(d).max()))
                if not np.isfinite(maxd) or maxd > 1e14:
                    diverged = True
                    break
                if maxd < tol * (float(np.abs(psi).max()) + 1e-30):
                    break
            if not diverged:
                break
            psi0 = np.zeros(g.shape)
        if not np.all(np.isfinite(psi)):
            psi = np.zeros(g.shape)
        self.iterations = k + 1
        psi *= wet
        self.psi = psi
        # vitesses de surface (moyenne sur la couche supérieure)
        dpsidy = (g.shift_north(psi) - g.shift_south(psi)) / (2 * dy)
        dpsidx = (g.shift_east(psi) - g.shift_west(psi)) / (2 * dx)
        u = -dpsidy / self.H_UPPER * wet
        v = dpsidx / self.H_UPPER * wet
        u = np.clip(u, -2.0, 2.0)
        v = np.clip(v, -2.0, 2.0)
        # upwelling d'Ekman : divergence du transport, nul sur terre
        f = 2 * self.omega * np.sin(lat)
        f = np.where(np.abs(f) < 2 * self.omega * np.sin(np.radians(4)),
                     np.sign(f + 1e-30) * 2 * self.omega * np.sin(np.radians(4)), f)
        My = -taux / (RHO_SEAWATER * f) * ocean_mask
        div = (g.shift_north(My) - g.shift_south(My)) / (2 * dy)
        w = np.clip(div, 0.0, None) * ocean_mask           # m/s (remontée)
        up = np.clip(w / 3e-6, 0.0, 1.0)
        speed = np.sqrt(u ** 2 + v ** 2)
        return OceanState(psi=psi / 1e6, u=u, v=v, upwelling=up,
                          max_speed=float(speed.max()), gyre_sv=float(np.abs(psi).max() / 1e6))

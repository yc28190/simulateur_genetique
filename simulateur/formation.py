"""Phase 2 : différenciation, océan de magma et inventaire initial des volatils.

À partir du résultat de l'accrétion :

* rayon par la relation masse-rayon des planètes rocheuses (Zeng et al. 2016) :
  R/R⊕ = (1.07 - 0.21 CMF) (M/M⊕)^(1/3.7) ;
* noyau de fer (rayon ≈ R √CMF) formé par différenciation, l'énergie
  gravitationnelle libérée chauffe le noyau ;
* océan de magma : sa durée dépend du type de planète (Hamano et al. 2013).
  Si le flux stellaire absorbé reste sous la limite d'emballement (~280 W/m²),
  la vapeur se condense et le magma se solidifie en quelques Myr (type I).
  Sinon, l'océan de magma persiste jusqu'à ce que l'eau s'échappe (type II) ;
* inventaires de volatils (eau, carbone, azote), partagés entre manteau et
  surface, et état d'oxydo-réduction initial du manteau.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import (AU, G, L_SUN, M_EARTH, MOLAR_MASS, R_EARTH, SIGMA_SB,
                        EARTH_OCEAN_MASS)


@dataclass
class PlanetBulk:
    mass_kg: float
    radius_m: float
    core_mass_fraction: float
    gravity: float
    T_mantle0: float
    T_core0: float
    water_surface_kg: float
    water_mantle_kg: float
    carbon_surface_mol: float        # en moles de CO2 (océan + atmosphère)
    carbon_mantle_frac: float        # fraction massique de carbone dans le manteau
    nitrogen_mol: float
    argon_mol: float
    delta_iw: float                  # fugacité d'oxygène du manteau (ΔIW)
    radiogenic_factor: float
    magma_ocean_myr: float
    planet_type: str                 # "I" ou "II"
    water_lost_magma_kg: float
    events: list = field(default_factory=list)


def planet_radius(mass_kg: float, cmf: float) -> float:
    mr = mass_kg / M_EARTH
    return R_EARTH * (1.07 - 0.21 * cmf) * mr ** (1.0 / 3.7)


def form_planet(acc, star_lum_now: float, star_xuv_frac: float, rng: np.random.Generator) -> PlanetBulk:
    M = acc.mass_earth * M_EARTH
    cmf = acc.core_mass_fraction
    R = planet_radius(M, cmf)
    g = G * M / R ** 2
    events = []

    # Températures initiales : énergie d'accrétion et impacts géants
    giant_energy = sum(c.energy for c in acc.giant_impacts)
    mr = M / M_EARTH
    dT_giant = giant_energy / (M * 1000.0) * 0.1          # 10 % retenu sous forme de chaleur
    T_m0 = float(np.clip(2300.0 + 500.0 * mr ** 0.5 + dT_giant, 2000.0, 4000.0))
    T_c0 = float(np.clip(T_m0 * 1.6 + 600.0 * mr ** 0.3, 4500.0, 8000.0))
    events.append(("formation", f"Différenciation : un noyau de fer de {cmf*100:.0f} % de la masse "
                                f"se sépare du manteau (rayon {np.sqrt(cmf)*R/1e3:.0f} km)."))

    # Volatils
    water_total = acc.water_mass_fraction * M
    f_mantle_water = rng.uniform(0.2, 0.5)
    carbon_frac_total = 10 ** rng.uniform(-5.0, -4.0)
    carbon_surface_kg = 0.3 * carbon_frac_total * M
    carbon_mantle_frac = 0.7 * carbon_frac_total * M / (M * (1 - cmf))
    nitrogen_kg = 10 ** rng.uniform(np.log10(2e-7), np.log10(2e-6)) * M
    delta_iw = float(rng.uniform(1.0, 4.0))
    radiogenic = float(np.exp(rng.normal(0.0, 0.3)))

    # Océan de magma : type I ou II selon le flux absorbé
    S = star_lum_now * L_SUN / (4 * np.pi * (acc.a_au * AU) ** 2)
    absorbed = S * (1 - 0.3) / 4.0
    limit = 282.0 * (g / 9.81) ** 0.2
    water_surface = water_total * (1 - f_mantle_water)
    lost = 0.0
    if absorbed < limit:
        ptype = "I"
        t_mo = float(np.clip(1.0 + 3.0 * (water_surface / EARTH_OCEAN_MASS) ** 0.5, 0.5, 8.0))
    else:
        ptype = "II"
        # échappement limité par l'énergie (XUV saturé de l'étoile jeune)
        F_xuv = S * star_xuv_frac
        mdot = 0.15 * np.pi * F_xuv * R ** 3 / (G * M) * 9.0         # kg/s d'eau (9 = H2O/H2)
        t_loss = water_surface / max(mdot, 1e-3) / 3.15576e13          # Myr
        t_mo = float(np.clip(t_loss, 1.0, 300.0))
        lost = min(water_surface, mdot * t_mo * 3.15576e13)
        water_surface -= lost
    events.append(("formation", f"Océan de magma global (T ≈ {T_m0:.0f} K) sous une atmosphère de vapeur ; "
                                f"planète de type {ptype}, solidification en ~{t_mo:.1f} Myr."))
    if lost > 0:
        events.append(("atmosphere", f"Pendant l'océan de magma, {lost/EARTH_OCEAN_MASS:.2f} océan(s) terrestre(s) "
                                     f"d'eau s'échappent dans l'espace."))

    return PlanetBulk(
        mass_kg=M, radius_m=R, core_mass_fraction=cmf, gravity=g,
        T_mantle0=T_m0, T_core0=T_c0,
        water_surface_kg=float(water_surface),
        water_mantle_kg=float(water_total * f_mantle_water),
        carbon_surface_mol=float(carbon_surface_kg / 0.012),
        carbon_mantle_frac=float(carbon_mantle_frac),
        nitrogen_mol=float(nitrogen_kg / MOLAR_MASS["N2"]),
        argon_mol=float(0.012 * nitrogen_kg / MOLAR_MASS["N2"]),
        delta_iw=delta_iw, radiogenic_factor=radiogenic,
        magma_ocean_myr=t_mo, planet_type=ptype, water_lost_magma_kg=float(lost),
        events=events,
    )

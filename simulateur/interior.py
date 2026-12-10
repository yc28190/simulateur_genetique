"""Évolution thermique de l'intérieur : convection paramétrée du manteau et du noyau.

Modèle « à une couche » classique (Stevenson et al. 1983 ; Schubert et al.) :

    M_m c_m dT_m/dt = H(t) M_m + A_c q_c - A_s q_s
    M_c c_c dT_c/dt = -A_c q_c   (ralenti par la chaleur latente de la graine)

avec un flux de surface donné par la théorie de la couche limite :

    q_s = k ΔT / D · (Ra / Ra_c)^(1/3),   Ra = ρ g α ΔT D³ / (κ η(T_m))

et une viscosité d'Arrhenius η(T) = η_ref exp[E/R (1/T - 1/T_ref)], réduite par
l'eau du manteau. La chaleur radiogénique (U238, U235, Th232, K40) décroît selon
les demi-vies réelles. La vitesse des plaques découle du flux de chaleur
(refroidissement d'un demi-espace : v ∝ (q/kΔT)²). La dynamo existe si le flux
au noyau dépasse le flux adiabatique, ou si une graine solide croît
(convection compositionnelle).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import G, M_EARTH, R_GAS, MYR, YEAR

# (concentration actuelle dans le manteau primitif [kg/kg], chaleur [W/kg], demi-vie [Gyr])
ISOTOPES = {
    "U238": (20e-9 * 0.9928, 9.46e-5, 4.468),
    "U235": (20e-9 * 0.0072, 5.69e-4, 0.704),
    "Th232": (80e-9, 2.64e-5, 14.05),
    "K40": (240e-6 * 1.17e-4, 2.92e-5, 1.248),
}
AGE_SOLAR_SYSTEM_GYR = 4.567

REGIME_NAMES = {
    "squishy": "couvercle mou (manteau très chaud, volcanisme intense)",
    "mobile": "tectonique des plaques",
    "stagnant": "couvercle stagnant",
}


@dataclass
class InteriorState:
    T_mantle: float
    T_core: float
    q_surface: float        # W/m²
    q_core: float           # W/m²
    radiogenic_tw: float
    surface_heat_tw: float
    plate_speed_cm_yr: float
    ocean_crust_km: float
    dynamo: bool
    field_strength: float   # relatif à la Terre
    inner_core_fraction: float
    regime: str
    mantle_water_frac: float
    tidal_tw: float = 0.0   # chauffage de marée [TW]


class Interior:
    k = 4.2            # conductivité [W/m/K]
    kappa = 1.0e-6     # diffusivité thermique [m²/s]
    alpha = 3.0e-5     # dilatation thermique [1/K]
    c_m = 1250.0       # J/kg/K
    c_c = 840.0
    E_act = 3.0e5      # énergie d'activation [J/mol]
    T_ref = 1600.0
    eta_ref = 4.0e20   # Pa s à T_ref (calibré : q ≈ 87 mW/m² pour la Terre actuelle)
    Ra_cr = 1100.0
    beta = 1.0 / 3.0

    def __init__(self, mass_kg, radius_m, cmf, T_mantle0, T_core0, mantle_water_kg,
                 radiogenic_factor=1.0, mantle_carbon_frac=1e-4):
        self.M = mass_kg
        self.R = radius_m
        self.cmf = cmf
        self.Rc = radius_m * np.sqrt(cmf)
        self.D = self.R - self.Rc
        self.g = G * mass_kg / radius_m ** 2
        self.Mc = mass_kg * cmf
        self.Mm = mass_kg * (1 - cmf)
        self.A_s = 4 * np.pi * self.R ** 2
        self.A_c = 4 * np.pi * self.Rc ** 2
        self.rho_m = self.Mm / (4.0 / 3.0 * np.pi * (self.R ** 3 - self.Rc ** 3))
        self.T_m = float(T_mantle0)
        self.T_c = float(T_core0)
        self.water_mantle = float(mantle_water_kg)
        self.carbon_mantle_frac = float(mantle_carbon_frac)
        self.radiogenic_factor = float(radiogenic_factor)
        mr = mass_kg / M_EARTH
        self.f_adiabat = 1.6 * mr ** 0.2
        self.T_ic_on = 4200.0 * mr ** 0.25
        self.q_ad = 0.02 * mr ** 0.5
        self.regime = "squishy"
        self.dry_since = None
        self.state = None

    # ------------------------------------------------------------------ physique
    def radiogenic_heat(self, t_myr: float, cont_crust_rel: float = 0.0) -> float:
        """Production de chaleur radiogénique du manteau [W/kg] au temps t."""
        t_before_present = AGE_SOLAR_SYSTEM_GYR - t_myr / 1e3
        h = 0.0
        for c_now, H, half in ISOTOPES.values():
            lam = np.log(2) / half
            h += c_now * H * np.exp(lam * t_before_present)
        # la croûte continentale séquestre une partie des éléments producteurs de chaleur
        seq = 1.0 - 0.35 * float(np.clip(cont_crust_rel, 0.0, 1.5)) / 1.5
        return h * self.radiogenic_factor * seq

    def viscosity(self, T):
        w_conc = self.water_mantle / self.Mm
        wf = float(np.clip((max(w_conc, 1e-7) / 3e-4) ** -0.5, 0.3, 3.0))
        return self.eta_ref * np.exp(self.E_act / R_GAS * (1.0 / T - 1.0 / self.T_ref)) * wf

    def surface_flux(self, T_m, T_s):
        dT = max(T_m - T_s, 1.0)
        eta = self.viscosity(T_m)
        Ra = self.rho_m * self.g * self.alpha * dT * self.D ** 3 / (self.kappa * eta)
        q = self.k * dT / self.D * (max(Ra, self.Ra_cr) / self.Ra_cr) ** self.beta
        if self.regime == "stagnant":
            q *= 0.3
        elif self.regime == "squishy":
            q *= 1.0 + max(0.0, T_m - 1850.0) / 120.0     # transport advectif (« heat pipe »)
        return q

    def core_flux(self, T_m, T_c):
        T_bot = T_m * self.f_adiabat
        dT = T_c - T_bot
        if dT <= 0:
            return 0.0
        T_bl = 0.5 * (T_c + T_bot)
        eta = self.viscosity(T_bl) * 3.0e6      # raidissement par la pression
        Ra = self.rho_m * self.g * self.alpha * dT * self.D ** 3 / (self.kappa * eta)
        return 10.0 * dT / self.D * (max(Ra, self.Ra_cr) / self.Ra_cr) ** self.beta

    def inner_core_fraction(self):
        return float(np.sqrt(np.clip((self.T_ic_on - self.T_c) / (self.T_ic_on - 2200.0), 0.0, 1.0)))

    # --------------------------------------------------------------------- pas
    def step(self, dt_myr: float, t_myr: float, T_surface: float, surface_water: bool,
             cont_crust_rel: float = 0.0, tidal_w: float = 0.0) -> InteriorState:
        """Un pas de l'évolution thermique ; ``tidal_w`` : chaleur dissipée par les marées dans le manteau [W]."""
        # régime tectonique
        mr = self.M / M_EARTH
        if surface_water:
            self.dry_since = None
        elif self.dry_since is None:
            self.dry_since = t_myr
        dry_long = self.dry_since is not None and (t_myr - self.dry_since) > 300.0
        # hystérésis : on ne quitte un régime qu'avec une marge de température
        if self.T_m > 1900.0 or (self.regime == "squishy" and self.T_m > 1820.0):
            regime = "squishy"
        elif mr < 0.2 or dry_long or self.T_m < 1350.0:
            regime = "stagnant"
        else:
            regime = "mobile"
        self.regime = regime

        # intégration avec sous-pas adaptatifs
        remaining = dt_myr
        H = self.radiogenic_heat(t_myr, cont_crust_rel)
        q_s = q_c = 0.0
        while remaining > 1e-9:
            q_s = self.surface_flux(self.T_m, T_surface)
            q_c = self.core_flux(self.T_m, self.T_c)
            dTm = (H * self.Mm + tidal_w + self.A_c * q_c - self.A_s * q_s) / (self.Mm * self.c_m)  # K/s
            ic = self.inner_core_fraction()
            latent = 2.0 if 0.0 < ic < 0.98 else 1.0
            dTc = -self.A_c * q_c / (self.Mc * self.c_c * latent)
            rate = max(abs(dTm), abs(dTc)) * MYR
            h = min(remaining, 20.0 / max(rate, 1e-9))
            self.T_m += dTm * h * MYR
            self.T_c += dTc * h * MYR
            self.T_c = max(self.T_c, self.T_m * self.f_adiabat * 0.98)
            remaining -= h

        ic = self.inner_core_fraction()
        growing = 0.0 < ic < 0.98
        dynamo = (q_c > self.q_ad) or (growing and q_c > 0.3 * self.q_ad)
        strength = 0.0
        if dynamo:
            drive = max(q_c - 0.5 * self.q_ad, 0.0) + (0.02 if growing else 0.0)
            strength = float(np.clip((drive / 0.05) ** (1 / 3), 0.1, 2.5))

        # vitesse des plaques (couche limite) et épaisseur de croûte océanique (fusion)
        dT = max(self.T_m - T_surface, 1.0)
        v = 0.7 * np.pi * self.kappa * self.D * (q_s / (self.k * dT)) ** 2   # m/s
        v_cm = v * YEAR * 100.0
        if regime == "stagnant":
            v_cm = 0.0
        elif regime == "squishy":
            v_cm = min(v_cm, 40.0)
        v_cm = float(np.clip(v_cm, 0.0, 40.0))
        melt = max((self.T_m - 1350.0) / 250.0, 0.05) ** 1.5
        h_crust = float(np.clip(7.0 * melt, 0.5, 35.0))

        self.state = InteriorState(
            T_mantle=self.T_m, T_core=self.T_c, q_surface=q_s, q_core=q_c,
            radiogenic_tw=H * self.Mm / 1e12, surface_heat_tw=q_s * self.A_s / 1e12,
            plate_speed_cm_yr=v_cm, ocean_crust_km=h_crust, dynamo=bool(dynamo),
            field_strength=strength, inner_core_fraction=ic, regime=regime,
            mantle_water_frac=self.water_mantle / self.Mm, tidal_tw=tidal_w / 1e12)
        return self.state

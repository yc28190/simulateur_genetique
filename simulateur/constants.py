"""Constantes physiques et astronomiques (unités SI sauf mention contraire)."""

import math

# --- Constantes fondamentales -------------------------------------------------
G = 6.674e-11                # constante gravitationnelle [m^3 kg^-1 s^-2]
SIGMA_SB = 5.670374e-8       # constante de Stefan-Boltzmann [W m^-2 K^-4]
K_B = 1.380649e-23           # constante de Boltzmann [J/K]
R_GAS = 8.314462             # constante des gaz parfaits [J mol^-1 K^-1]
N_A = 6.02214076e23          # nombre d'Avogadro
AMU = 1.66053907e-27         # unité de masse atomique [kg]

# --- Soleil, Terre, unités de temps ---------------------------------------------
M_SUN = 1.98847e30
L_SUN = 3.828e26
R_SUN = 6.957e8
T_SUN = 5772.0
AU = 1.495978707e11
M_EARTH = 5.972e24
R_EARTH = 6.371e6
G_EARTH = 9.81
OMEGA_EARTH = 7.2921e-5      # vitesse angulaire de rotation terrestre [rad/s]
YEAR = 3.15576e7             # année julienne [s]
MYR = 1.0e6 * YEAR
GYR = 1.0e9 * YEAR
S0_EARTH = L_SUN / (4.0 * math.pi * AU ** 2)   # constante solaire ≈ 1361 W/m^2

# --- Eau ------------------------------------------------------------------------
L_VAP = 2.5e6                # chaleur latente de vaporisation [J/kg]
R_VAPOR = 461.5              # constante spécifique de la vapeur d'eau [J kg^-1 K^-1]
RHO_WATER = 1000.0
RHO_SEAWATER = 1025.0
CP_WATER = 4184.0
EARTH_OCEAN_MASS = 1.4e21    # masse des océans terrestres [kg]
EARTH_OCEAN_VOLUME = 1.335e18

# --- Masses molaires [kg/mol] ---------------------------------------------------
MOLAR_MASS = {
    "N2": 0.028,
    "CO2": 0.044,
    "O2": 0.032,
    "CH4": 0.016,
    "H2": 0.002,
    "Ar": 0.040,
    "H2O": 0.018,
}

P_BAR = 1.0e5                # 1 bar en Pa

# --- Références terrestres pour les calibrations -------------------------------
EARTH_PCO2_PREINDUSTRIAL = 280e-6   # bar
EARTH_HEAT_FLOW = 0.087             # W/m^2 (moyenne)
EARTH_PLATE_SPEED = 5.0             # cm/an
EARTH_XUV_1AU = 4.6e-3              # flux XUV actuel à 1 UA [W/m^2]

# --- Densités (kg/m^3) ----------------------------------------------------------
RHO_MANTLE = 3300.0
RHO_CONT_CRUST = 2800.0
RHO_OCEAN_CRUST = 2900.0


def saturation_vapor_pressure(T):
    """Pression de vapeur saturante de l'eau [Pa] (Clausius-Clapeyron, réf. 273.16 K).

    Fonctionne avec des scalaires ou des tableaux numpy.
    """
    import numpy as np
    T = np.asarray(T, dtype=float)
    return 611.657 * np.exp((L_VAP / R_VAPOR) * (1.0 / 273.16 - 1.0 / np.maximum(T, 50.0)))


def boiling_point(p_pa):
    """Température d'ébullition de l'eau [K] à la pression p [Pa] (inverse de C-C).

    Bornée au point critique (647 K)."""
    import numpy as np
    p = np.maximum(np.asarray(p_pa, dtype=float), 612.0)
    T = 1.0 / (1.0 / 273.16 - (R_VAPOR / L_VAP) * np.log(p / 611.657))
    return np.minimum(T, 647.0)

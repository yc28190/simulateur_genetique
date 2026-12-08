"""Composition de l'atmosphère et grands cycles biogéochimiques.

Réservoirs suivis (en moles) : N2, Ar, CO2 (pool océan + atmosphère), O2,
CH4, H2 ; carbonates continentaux et océaniques ; carbone organique enfoui.

**Cycle carbonate-silicate** (Walker, Hays & Kasting 1981) — le thermostat
de la planète. Le CO2 volcanique est retiré par l'altération des silicates :

    W_continents ∝ Σ_cellules A · ruissellement^0.65 · exp[Ea/R (1/288 - 1/T)]
                    · (1 + relief) · (p_CO2 / p0)^0.3 · (rehaussement biologique)
    W_fond_marin ∝ taux d'expansion · (p_CO2 / p0)^0.23 · exp[...]

Plus il fait chaud, plus l'altération est rapide, plus le CO2 baisse : la
température est régulée sur des millions d'années. Sous une glace globale,
l'altération s'arrête : le CO2 volcanique s'accumule jusqu'à la déglaciation.
Sans eau liquide, plus de puits : le CO2 s'accumule (scénario vénusien).
L'équation est résolue implicitement (pas géologique ≫ temps de réponse).

**Oxygène** : sources = enfouissement de carbone organique (photosynthèse) et
échappement d'hydrogène ; puits = gaz volcaniques réduits (H2, CO), oxydation
du fer de la croûte neuve, altération oxydante, oxydation du méthane. Si les
sources dépassent les puits réducteurs, l'O2 s'accumule : **Grande Oxydation**.

**Méthane / hydrogène** : états quasi stationnaires (durées de vie courtes) ;
la durée de vie du CH4 chute de ~10⁴ ans à ~10 ans en présence d'O2.

**Échappement** : hydrogène limité par la diffusion (Φ ≈ 2.5·10¹³ f_tot
cm⁻²s⁻¹) ou par l'énergie XUV ; la vapeur d'eau atteint la haute atmosphère
quand la surface est chaude (serre humide) → perte des océans. Arrachement
non thermique par le vent stellaire si la planète n'a plus de champ
magnétique ; échappement hydrodynamique total si la planète est surchauffée
(géante rouge).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import (EARTH_OCEAN_VOLUME, EARTH_XUV_1AU, G, MOLAR_MASS, N_A, P_BAR, R_GAS,
                        MYR, EARTH_PCO2_PREINDUSTRIAL, K_B, AMU)

SPECIES = ("N2", "CO2", "O2", "CH4", "H2", "Ar")
P0_CO2 = EARTH_PCO2_PREINDUSTRIAL
W_LAND_EARTH = 6.0e18          # mol/Myr : altération des silicates terrestre (calibration)
W_SEA_EARTH = 1.5e18
K_W_LAND = W_LAND_EARTH / 8.9e13
EA_WEATHERING = 45000.0
def burial_efficiency(f_o2):
    """Part de la matière organique enfouie qui échappe à l'oxydation, selon l'O2 de l'air."""
    return 1.0 / (1.0 + (f_o2 / 0.15) ** 2)


TAU_VOLC_CARBON = 15.0          # Myr : temps de transit du carbone volcanique vers l'atmosphère


@dataclass
class AtmosphereReport:
    p_co2: float
    p_o2: float
    p_ch4: float
    p_h2: float
    p_n2: float
    p_dry: float
    f_o2: float
    weathering_land: float = 0.0
    weathering_sea: float = 0.0
    volcanic_co2: float = 0.0
    o2_source: float = 0.0
    o2_abiotic: float = 0.0          # part de la source d'O2 due à la photolyse de l'eau (mol/Ma)
    o2_reductant_sink: float = 0.0
    h_escape_mol_myr: float = 0.0
    water_lost_kg: float = 0.0
    stripped_bar: float = 0.0
    uv_surface: float = 1.0
    carbon_to_mantle: float = 0.0
    regime_o2: str = "anoxique"
    notes: list = field(default_factory=list)


class Atmosphere:
    def __init__(self, radius, mass, gravity, n_N2, n_CO2, n_Ar, n_H2=0.0):
        self.R = radius
        self.M = mass
        self.g = gravity
        self.A = 4 * np.pi * radius ** 2
        self.n = {"N2": n_N2, "CO2": n_CO2, "O2": 0.0, "CH4": 0.0, "H2": n_H2, "Ar": n_Ar}
        self.carb_cont = 0.0
        self.carb_sea = 0.0
        self.org_buried = 0.0
        self.c_buffer = 0.0        # carbone volcanique en transit (mol)
        self.f_atm_co2 = 0.5
        self.last = None

    # ---------------------------------------------------------------- outils
    def mol_per_bar(self, sp):
        return self.A * P_BAR / (self.g * MOLAR_MASS[sp])

    def co2_partition(self, ocean_volume):
        """Fraction du pool de carbone océan-atmosphère présente dans l'air."""
        return 1.0 / (1.0 + 1.0 * max(ocean_volume, 0.0) / EARTH_OCEAN_VOLUME)

    def pressures(self):
        p = {}
        for sp in SPECIES:
            n = self.n[sp] * (self.f_atm_co2 if sp == "CO2" else 1.0)
            p[sp] = n / self.mol_per_bar(sp)
        return p

    def p_dry(self):
        return sum(self.pressures().values())

    def total_moles(self):
        return sum(self.n[sp] * (self.f_atm_co2 if sp == "CO2" else 1.0) for sp in SPECIES)

    def mixing(self, sp):
        n = self.n[sp] * (self.f_atm_co2 if sp == "CO2" else 1.0)
        return n / max(self.total_moles(), 1e-30)

    def uv_surface(self):
        f = self.mixing("O2")
        if f < 1e-8:
            return 1.0
        tau = 5.0 * (f / 0.21) ** 0.4
        return float(np.exp(-tau))

    # ------------------------------------------------------------------- pas
    def step(self, dt, *, volc, climate, land_mask, cell_area, relief, ocean_volume, liquid_water,
             spreading_rel, bio, xuv_flux, field_strength, T_eq, regime):
        rep_notes = []
        self.f_atm_co2 = self.co2_partition(ocean_volume)
        mpb = self.mol_per_bar("CO2") / self.f_atm_co2   # moles du pool pour 1 bar dans l'air

        # ------------------------------------------------------- carbone
        # Le carbone volcanique transite par la croûte, les fluides hydrothermaux et l'océan
        # profond avant d'atteindre l'atmosphère : réservoir tampon (conservatif) qui lisse
        # les fluctuations d'un pas à l'autre du dégazage.
        self.c_buffer += (volc.co2_mol_myr + volc.co_mol_myr) * dt
        F_out = self.c_buffer * (1.0 - float(np.exp(-dt / TAU_VOLC_CARBON))) / max(dt, 1e-9)
        self.c_buffer -= F_out * dt
        F_out += bio.get("org_remineralized", 0.0)
        T = climate.T
        land = land_mask
        snowfree = 1.0 - np.clip(climate.snow, 0.0, 1.0)
        runoff = np.clip(climate.precip * 0.45, 0.0, None)
        veg = bio.get("vegetation", np.zeros_like(T))
        # les plantes terrestres accélèrent l'altération (racines, acides organiques) : ×4
        enh = 0.25 + 0.75 * np.clip(veg, 0.0, 1.0)
        base = (cell_area * land * snowfree * runoff ** 0.65 * (1 + 0.5 * np.clip(relief / 1000.0, 0, 5)) * enh)
        Ea_R = EA_WEATHERING / R_GAS
        k_T = Ea_R / np.maximum(T, 150.0) ** 2
        fac_T = np.exp(np.clip(Ea_R * (1 / 288.0 - 1 / np.maximum(T, 150.0)), -30, 10))
        sens = climate.sensitivity
        T_deep = max(climate.T_mean - 8.0, 274.0)
        p_now = max(self.n["CO2"] / mpb, 1e-12)
        ocean_cells = ~land
        ice_oc = float((climate.sea_ice * ocean_cells * cell_area).sum() / max((ocean_cells * cell_area).sum(), 1.0))
        sea_open = 1.0 - 0.8 * ice_oc
        water_ok = 1.0 if liquid_water else 0.0

        W_cap = 20.0 * (W_LAND_EARTH + W_SEA_EARTH) * max(spreading_rel, 0.3)

        def weathering(p):
            dT = float(np.clip(sens * np.log(p / p_now), -40, 40))
            wl = K_W_LAND * float((base * fac_T * np.exp(np.clip(k_T * dT, -30, 10))).sum()) * (p / P0_CO2) ** 0.3
            Td = T_deep + dT
            ws = W_SEA_EARTH * spreading_rel * (p / P0_CO2) ** 0.23 * np.exp(np.clip(Ea_R * (1 / 278.0 - 1 / max(Td, 150)), -30, 10))
            ws *= sea_open      # un océan couvert de glace échange mal son CO2
            # l'altération est limitée par l'apport de roche fraîche (érosion, croûte neuve) :
            # saturation douce, même dans une serre très chaude
            tot = wl + ws
            if tot > 0:
                f = 1.0 / (1.0 + tot / W_cap)
                wl, ws = wl * f, ws * f
            return wl * water_ok, ws * water_ok

        # sous un air riche en O2, la matière organique est davantage dégradée avant d'être enfouie :
        # rétroaction qui régule l'oxygène (appliquée implicitement dans le bilan d'O2 ci-dessous)
        org_burial_pot = bio.get("org_burial", 0.0)
        org_burial = org_burial_pot * burial_efficiency(self.n["O2"] / max(self.total_moles(), 1.0))
        C_old = self.n["CO2"]
        # résolution implicite : C_new = C_old + dt (F_out - W(C_new) - burial)
        # le CO2 ne peut pas chuter de plus d'un facteur e en ~3 Ma (temps de mélange de
        # l'océan et des sédiments) : évite des oscillations numériques serre ↔ glaciation
        lo = max(1e-10 * mpb, C_old * float(np.exp(-dt / 3.0)))
        hi = max(C_old + dt * F_out, 1e-6 * mpb) * 1.01 + 1.0
        if lo >= hi:
            lo = 1e-10 * mpb
        for _ in range(60):
            mid = np.sqrt(lo * hi) if lo > 0 else 0.5 * hi
            wl, ws = weathering(max(mid / mpb, 1e-12))
            resid = mid - C_old - dt * (F_out - wl - ws - org_burial)
            if resid > 0:
                hi = mid
            else:
                lo = mid
        C_new = max(np.sqrt(lo * hi), 0.0)
        wl, ws = weathering(max(C_new / mpb, 1e-12))
        # si les puits sont saturés (CO2 ~ 0), on limite les flux au disponible
        avail = C_old / max(dt, 1e-9) + F_out - org_burial
        tot_w = wl + ws
        if tot_w > avail and tot_w > 0:
            wl *= max(avail, 0) / tot_w
            ws *= max(avail, 0) / tot_w
        self.n["CO2"] = C_new
        self.carb_cont += 0.6 * wl * dt
        self.carb_sea += (0.4 * wl + ws) * dt
        self.org_buried += org_burial * dt
        # carbonates subduits : la moitié repart par les arcs (déjà dans volc), l'autre vers le manteau
        sub = min(volc.carbonate_subducted_mol_myr * dt, self.carb_sea)
        self.carb_sea -= sub
        carbon_to_mantle = 0.5 * sub

        # ------------------------------------------------- H2 / CH4 / O2
        n_tot = max(self.total_moles(), 1.0)
        f_o2 = self.n["O2"] / n_tot
        S_h2 = volc.h2_mol_myr + volc.co_mol_myr            # CO ≈ réducteur équivalent à H2
        S_h2 *= (1.0 - bio.get("h2_uptake", 0.0))
        S_ch4 = volc.ch4_abiotic_mol_myr + bio.get("ch4_production", 0.0)
        P_o2 = bio.get("o2_extra", 0.0)

        # échappement d'hydrogène (diffusion) et de l'eau (serre humide)
        A_cm2 = self.A * 1e4
        k_dl = 2.5e13 * A_cm2 / N_A * MYR * (self.g / 9.81)   # mol H2/Myr pour f = 1
        T_s = climate.T_mean
        if climate.p_vapor > 0.5:
            f_strat = climate.p_vapor / (climate.p_vapor + max(self.p_dry(), 1e-3))
        elif liquid_water:
            f_strat = float(min(1.0, 5e-6 * np.exp((T_s - 288.0) / 8.5)))
        else:
            f_strat = 0.0
        el = 0.15 * np.pi * xuv_flux * self.R ** 3 / (G * self.M) * MYR / 0.002   # mol H2/Myr
        f_h2_guess = self.n["H2"] / n_tot
        f_ch4_guess = self.n["CH4"] / n_tot
        f_tot = f_h2_guess + 2 * f_ch4_guess + f_strat
        h_esc = min(k_dl * f_tot, el)
        water_frac = f_strat / max(f_tot, 1e-30)
        water_lost_mol = h_esc * water_frac
        water_lost_kg = water_lost_mol * 0.018 * dt
        # l'essentiel de l'O libéré oxyde la croûte (et tout est absorbé par un manteau très chaud)
        O_from_escape = 0.0 if regime == "squishy" else 0.5 * water_lost_mol * 0.05
        P_o2 += O_from_escape

        # bilan O2 implicite
        n_pal = 0.21 * max(n_tot, 1.8e20 * self.A / 5.1e14)
        # Conservation des électrons : hors photosynthèse oxygénique (qui casse l'eau), la biosphère
        # ne crée pas de pouvoir réducteur ; elle ne fait que transformer en CH4 (4 H2 -> CH4) le H2
        # volcanique qu'elle consomme. Le CH4 biologique « réducteur » est donc borné par ce H2.
        h2_consumed = (volc.h2_mol_myr + volc.co_mol_myr) * bio.get("h2_uptake", 0.0)
        ch4_bio_red = min(max(bio.get("ch4_production", 0.0) - bio.get("ch4_o2_neutral", 0.0), 0.0),
                          0.25 * h2_consumed)
        S_ch4_net = volc.ch4_abiotic_mol_myr + ch4_bio_red
        R_red = 0.5 * S_h2 + 2.0 * S_ch4_net + volc.fe_oxidation_capacity_mol_myr
        k_ow = 7.0e18 * float((land * cell_area).sum()) / 1.5e14 + 1e17

        def o2_resid(n):
            h = n / (n + 1e-9 * n_pal)
            W_ox = k_ow * np.sqrt(max(n, 0) / n_pal)
            P = P_o2 + org_burial_pot * burial_efficiency(n / n_tot)
            return n - self.n["O2"] - dt * (P - R_red * h - W_ox)

        lo, hi = 0.0, self.n["O2"] + dt * (P_o2 + org_burial_pot) + 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if o2_resid(mid) > 0:
                hi = mid
            else:
                lo = mid
        n_o2 = 0.5 * (lo + hi)
        self.n["O2"] = n_o2
        f_o2 = n_o2 / n_tot
        oxic_frac = n_o2 / (n_o2 + 1e-9 * n_pal)
        # réducteurs non titrés par l'O2 -> H2 et CH4 en régime stationnaire
        S_h2_left = S_h2 * (1 - oxic_frac)
        f_h2 = S_h2_left / (k_dl + 1e-30)
        tau_ch4_yr = 1.0e4 / (1.0 + (max(f_o2, 0) / 1e-5) ** 0.75)
        n_ch4 = S_ch4 / 1e6 * tau_ch4_yr
        self.n["H2"] = float(min(f_h2, 0.3) * n_tot)
        self.n["CH4"] = float(min(n_ch4, 0.2 * n_tot))

        # arrachement non thermique (pas de bouclier magnétique) et échappement hydrodynamique
        stripped = 3e-6 * (xuv_flux / EARTH_XUV_1AU) * (1 - 0.85 * min(field_strength, 1.0)) * (9.81 / self.g) ** 3 * dt
        frac = min(stripped / max(self.p_dry(), 1e-9), 0.9)
        if T_eq > 700.0:
            tau_bo = 10.0 * (1000.0 / T_eq) ** 6
            frac = 1 - (1 - frac) * np.exp(-dt / tau_bo)
        if frac > 0:
            for sp in SPECIES:
                self.n[sp] *= (1 - frac)

        p = self.pressures()
        self.last = AtmosphereReport(
            p_co2=p["CO2"], p_o2=p["O2"], p_ch4=p["CH4"], p_h2=p["H2"], p_n2=p["N2"],
            p_dry=sum(p.values()), f_o2=self.mixing("O2"),
            weathering_land=wl, weathering_sea=ws, volcanic_co2=F_out,
            o2_source=P_o2 + org_burial_pot * burial_efficiency(f_o2), o2_abiotic=O_from_escape, o2_reductant_sink=R_red, h_escape_mol_myr=h_esc,
            water_lost_kg=water_lost_kg, stripped_bar=frac * self.p_dry(),
            uv_surface=self.uv_surface(), carbon_to_mantle=carbon_to_mantle,
            regime_o2="oxique" if self.mixing("O2") > 1e-3 else "anoxique",
            notes=rep_notes)
        return self.last

    def add_moles(self, sp, n):
        self.n[sp] = max(self.n[sp] + n, 0.0)

"""Naissance de la planète : impacts géants datés, océan de magma, atmosphère de vapeur, premiers océans.

Ce module simule, pas à pas (de quelques années à quelques milliers d'années), ce qui se passe entre la
dispersion du disque de gaz et le début de la boucle principale. C'est un modèle global (0D) : la planète est
décrite par la température potentielle de son manteau, la part fondue du manteau, l'eau répartie entre le
magma, l'atmosphère, l'océan et le manteau solide, et la température de surface.

**Impacts géants.** Les collisions calculées par l'accrétion N-corps sont replacées à leur date physique
(t = t_disque + C f² t_sim, voir accretion.py). Chacune ajoute sa masse, son eau, et une part η = 0,3 de son
énergie cinétique au manteau sous forme de chaleur (le reste est rayonné ou éjecté) : le manteau refond, et un
océan existant s'évapore (l'énergie d'un impact géant, 10³⁰ à 10³² J, dépasse de loin les ~10²⁸ J qu'il faut
pour vaporiser un océan).

**Océan de magma** (Abe et Matsui 1988 ; Elkins-Tanton 2008 ; Lebrun et al. 2013 ; Hamano et al. 2013).

* Enthalpie du manteau : h(T) = c_p T + L_f φ(T), avec c_p = 1200 J/(kg K), L_f = 4 × 10⁵ J/kg et une part
  fondue φ qui va de 0 (T ≤ 1850 K, manteau cristallisé jusqu'à la surface) à 1 (T ≥ 3200 K, manteau
  entièrement fondu), en température potentielle.
* Eau : dissoute dans le magma selon la loi de solubilité X = 6,8 × 10⁻⁸ p^0,7 (fraction massique, p en Pa ;
  Lebrun et al. 2013, d'après Caroll et Holloway 1994) ; le reste forme l'atmosphère, de pression p = W g / A.
  Quand le magma cristallise, il garde 2 % de l'eau dissoute (partage solide-liquide et liquide piégé,
  Hirschmann 2006) ; le reste dégaze.
* CO₂ : presque insoluble dans le magma, il reste dans l'atmosphère dès le début (~100 bar pour une planète
  comme la Terre) ; il épaissit l'atmosphère pendant que l'eau est encore dissoute dans le magma.
* Rayonnement vers l'espace : atmosphère grise, OLR = σ T_s⁴ / (1 + ¾ τ), τ croissant avec les colonnes de
  vapeur et de CO₂ (Abe et Matsui 1985 ; Elkins-Tanton 2008) ; une atmosphère riche en vapeur ne descend pas
  sous la limite de Simpson-Nakajima, ~282 W/m² (Goldblatt et al. 2013). Une atmosphère mince laisse rayonner
  la surface presque comme un corps noir.
* L'étoile chauffe la planète de S (1 − 0,3) / 4. Si ce flux dépasse la limite de ~280 W/m², la vapeur ne
  peut pas se condenser et l'océan de magma persiste tant que l'eau ne s'est pas échappée (type II de Hamano) ;
  sinon il se fige en quelques millions d'années (type I). Aucune durée n'est imposée : elle découle du bilan.
* Échappement : l'hydrogène de la vapeur s'échappe à la limite d'énergie, ṁ = 9 ε π F_XUV R³ / (G M) avec
  ε = 0,15, tant que la vapeur n'est pas condensée (le piège froid de la tropopause l'arrête ensuite).

**Croûte, pluie et océan.** Quand le manteau est cristallisé jusqu'à la surface, une croûte se forme ; la
surface et l'atmosphère refroidissent en rayonnant (OLR − flux absorbé). Dès que la surface passe sous la
température de saturation de la vapeur (point critique : 647 K, 221 bar), la vapeur se condense en pluie : la
chaleur latente (2,5 MJ/kg) ralentit le refroidissement, et un océan chaud se forme en quelques milliers
d'années. La boucle principale reprend alors la main (climat, océans, intérieur, vie).

Limites : modèle global (pas de géographie, l'océan initial est un océan global) ; la chaleur radioactive, la
chaleur de marée et les petits impacts sont négligés pendant cette phase ; le CO₂ reste dans l'atmosphère.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import AU, EARTH_OCEAN_MASS, G, L_SUN, L_VAP, M_EARTH, MYR, R_VAPOR, SIGMA_SB, YEAR

T_SOLIDUS_POT = 1850.0       # manteau cristallisé jusqu'à la surface (température potentielle) [K]
T_LIQUIDUS_POT = 3200.0      # manteau entièrement fondu [K]
CP_MANTLE = 1200.0           # [J/(kg K)]
L_FUSION = 4.0e5             # [J/kg]
IMPACT_HEAT = 0.3            # part de l'énergie d'un impact qui chauffe le manteau
T_EMBRYO = 1500.0            # manteau d'un embryon avant son premier impact géant (solide, chaud) [K]
T_DISK = 3.0                 # dispersion du disque de gaz, début des impacts géants [Myr]
GLOBAL_MELT = 0.1            # part fondue du manteau à partir de laquelle la surface entière redevient magma
ALBEDO = 0.3
SOLUBILITY = 6.8e-8          # X = SOLUBILITY × p[Pa]^0,7
SOLUBILITY_EXP = 0.7
RETENTION = 0.02             # eau gardée par le manteau qui cristallise, relative à la teneur du magma
EPS_ESCAPE = 0.15
T_CRIT, P_CRIT = 647.1, 22.064e6
KAPPA_H2O = 0.01             # coefficient d'absorption grise de la vapeur [m²/kg] (Elkins-Tanton 2008)
KAPPA_CO2 = 0.001            # idem pour le CO₂ [m²/kg]
C_CRUST = 3.0e6              # capacité thermique de la croûte qui suit la surface [J/(m² K)]
CP_VAPOR = 2000.0            # [J/(kg K)]
T_CRUST = 1600.0             # surface au moment où la croûte se forme (transition rhéologique) [K]
MAX_YEARS_AFTER = 300.0      # au plus 300 Ma de plus après le dernier impact
REC_MIN_MYR = 2e-4           # au plus une image tous les 200 ans
REC_FRACTION = 0.08          # et au moins une tous les 8 % du temps écoulé depuis le début de la phase


@dataclass
class BirthState:
    t: float                 # Myr
    T_surface: float         # K
    T_mantle: float          # K (potentielle)
    melt: float              # part fondue du manteau
    p_steam_bar: float
    ocean_m: float           # profondeur moyenne de l'océan [m]
    crust: bool
    flash: float = 0.0       # 1 à l'instant d'un impact géant
    mass_earth: float = 1.0


@dataclass
class BirthResult:
    t_end: float                         # Myr : la boucle principale commence ici
    T_mantle: float                      # K
    water_surface_kg: float
    water_mantle_kg: float
    water_lost_kg: float
    magma_ocean_myr: float               # durée du dernier océan de magma
    planet_type: str                     # "I" (la vapeur se condense) ou "II" (emballement)
    ocean_formed: bool
    events: list = field(default_factory=list)     # (t, catégorie, message, importance)
    states: list = field(default_factory=list)     # BirthState, pour le film et le rapport


def melt_fraction(T):
    return float(np.clip((T - T_SOLIDUS_POT) / (T_LIQUIDUS_POT - T_SOLIDUS_POT), 0.0, 1.0))


def enthalpy(T):
    return CP_MANTLE * T + L_FUSION * melt_fraction(T)


def temperature(h):
    """Inverse de ``enthalpy`` (fonction croissante, linéaire par morceaux)."""
    h_sol, h_liq = enthalpy(T_SOLIDUS_POT), enthalpy(T_LIQUIDUS_POT)
    if h <= h_sol:
        return h / CP_MANTLE
    if h >= h_liq:
        return (h - L_FUSION) / CP_MANTLE
    slope = CP_MANTLE + L_FUSION / (T_LIQUIDUS_POT - T_SOLIDUS_POT)
    return T_SOLIDUS_POT + (h - h_sol) / slope


def p_saturation(T):
    """Pression de vapeur saturante [Pa] (Clausius-Clapeyron) ; infinie au-dessus du point critique."""
    if T >= T_CRIT:
        return np.inf
    return 101325.0 * np.exp(L_VAP / R_VAPOR * (1.0 / 373.15 - 1.0 / T))


def t_saturation(p):
    """Température de saturation [K] à la pression partielle de vapeur p [Pa]."""
    if p >= P_CRIT:
        return T_CRIT
    return 1.0 / (1.0 / 373.15 - R_VAPOR / L_VAP * np.log(max(p, 1.0) / 101325.0))


def olr(T_s, p_w, g, p_c=0.0):
    """Flux infrarouge sortant [W/m²] d'une surface à T_s sous une pression partielle de vapeur p_w et de CO₂
    p_c [Pa].

    Atmosphère grise (Abe et Matsui 1985 ; Elkins-Tanton 2008) : OLR = σ T_s⁴ / (1 + ¾ τ), avec une épaisseur
    optique τ = κ_H2O p_w / g + κ_CO2 p_c / g (κ_H2O = 0,01 m²/kg, κ_CO2 = 0,001 m²/kg). Une atmosphère riche en
    vapeur ne descend pas sous la limite de Simpson-Nakajima (~282 W/m² × (g/9,81)^0,2 ; Goldblatt et al. 2013),
    car la vapeur saturée fixe la température de la couche qui rayonne : c'est ce plancher qui rend la
    condensation possible ou non selon l'étoile. L'émission ne dépasse jamais celle de la surface."""
    F_lim = 282.0 * (g / 9.81) ** 0.2
    bb = SIGMA_SB * T_s ** 4
    tau = (KAPPA_H2O * max(p_w, 0.0) + KAPPA_CO2 * max(p_c, 0.0)) / g
    grey = bb / (1.0 + 0.75 * tau)
    moist = p_w / (p_w + 1e5)                       # la limite ne vaut que si la vapeur domine (> ~1 bar)
    return min(bb, max(grey, F_lim * moist))


def dissolved(p_w, melt_mass):
    return SOLUBILITY * max(p_w, 0.0) ** SOLUBILITY_EXP * melt_mass


def partition(W_free, melt_mass, area, g):
    """Eau libre répartie entre magma et atmosphère : W_atm + X(p) M_fondu = W_libre, p = W_atm g / A."""
    if W_free <= 0:
        return 0.0
    lo, hi = 0.0, W_free
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid + dissolved(mid * g / area, melt_mass) > W_free:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def planet_radius(mass_kg, cmf):
    mr = mass_kg / M_EARTH
    return (1.07 - 0.21 * cmf) * mr ** (1 / 3.7) * 6.371e6


class Birth:
    """État global de la jeune planète, intégré dans le temps."""

    def __init__(self, acc, bulk, star, t_scale):
        self.acc, self.star = acc, star
        self.step_scale = 1.0                      # < 1 : pas plus courts (calcul plus fin, voir simulate_birth)
        self.dt_cap_myr = None                     # pas maximal imposé (fenêtre recalculée par la visionneuse)
        self.cmf = acc.core_mass_fraction
        self.water_frac = acc.water_mass_fraction
        self.a = acc.a_au * AU
        cols = sorted(getattr(acc, "collisions", []) or acc.giant_impacts, key=lambda c: c.t_sim)
        self.impacts = [(T_DISK + t_scale * c.t_sim, c) for c in cols]
        m0 = cols[0].m_target if cols else acc.mass_earth
        self._set_mass(m0 * M_EARTH)
        self.co2_per_kg = getattr(bulk, "carbon_surface_mol", 0.0) * 0.044 / max(bulk.mass_kg, 1.0)
        self.W_total = self.water_frac * self.M
        self.W_trap = self.W_melt = self.W_atm = self.W_liq = self.lost = 0.0
        self.h = enthalpy(T_EMBRYO)
        self.crust = True
        # avant sa première fusion globale, l'embryon garde ses volatils dans ses roches : l'eau (W_trap) comme
        # le carbone (``degassed`` faux : pas de CO₂ dans l'air). Sa surface nue est à l'équilibre radiatif
        # avec la jeune étoile
        self.W_trap = self.W_total
        self.degassed = False
        self.T_s = self.T_equilibrium(T_DISK)
        if not cols:
            # aucune collision enregistrée : la planète naît fondue (énergie d'accrétion), comme après un impact
            self.h = enthalpy(bulk.T_mantle0)
            self.T_s = self.T_p
            self.crust = self.melt <= 0
            self.W_melt, self.W_trap = self.W_total, 0.0
            self.degassed = True
            self.mo_start = T_DISK
        self.events, self.states = [], []
        self.mo_start = getattr(self, "mo_start", None)
        self.mo_duration = 0.0
        self.type2 = False
        self.ocean_ever = False
        self.settled = False
        self.first_mo = True

    def _set_mass(self, M):
        self.M = M
        self.R = planet_radius(M, self.cmf)
        self.g = G * M / self.R ** 2
        self.A = 4 * np.pi * self.R ** 2
        self.Mm = M * (1.0 - self.cmf)

    # ---------------------------------------------------------------------- grandeurs
    @property
    def T_p(self):
        return temperature(self.h)

    @property
    def melt(self):
        return melt_fraction(self.T_p)

    def p_w(self):
        return self.W_atm * self.g / self.A

    def p_c(self):
        """Pression partielle de CO₂ [Pa] : le carbone de surface, proportionnel à la masse déjà accrétée, une
        fois dégazé par la première fusion globale (avant, il est dans les roches de l'embryon)."""
        if not getattr(self, "degassed", True):
            return 0.0
        return self.co2_per_kg * self.M * self.g / self.A

    def T_equilibrium(self, t):
        """Température de surface à l'équilibre radiatif avec l'étoile sous l'atmosphère actuelle (vapeur p_w,
        CO₂ p_c ; aucune pour un embryon) : OLR(T) = flux absorbé. Le flux de chaleur interne, conduit à travers
        la croûte (moins de 1 W/m² sous 10 km de croûte au-dessus d'un manteau à 1500 K), est négligeable devant
        le flux absorbé (~150 à 200 W/m² à 1 UA)."""
        asr, _ = self.absorbed(t)
        p_w, p_c = self.p_w(), self.p_c()
        lo, hi = 20.0, 4000.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if olr(mid, p_w, self.g, p_c) > asr:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def relax_dry(self, t):
        """Entre deux impacts, une planète à croûte sans eau en surface (embryon, planète sèche) n'est pas
        intégrée pas à pas (``done``) : sa croûte, de capacité thermique ~3·10⁶ J/(m² K), atteint l'équilibre
        radiatif en quelques années (C / 4σT³). On l'y met directement."""
        if self.crust and self.W_atm + self.W_liq < 1e-4 * EARTH_OCEAN_MASS:
            self.T_s = self.T_equilibrium(t)

    def absorbed(self, t):
        s = self.star.state(t)
        S = s.luminosity * L_SUN / (4 * np.pi * self.a ** 2)
        return S * (1 - ALBEDO) / 4.0, S * s.xuv_fraction

    def snapshot(self, t, flash=0.0) -> "BirthState":
        """État global à l'instant ``t`` (sans l'enregistrer)."""
        return BirthState(t=float(t), T_surface=float(self.T_s), T_mantle=float(self.T_p), melt=float(self.melt),
                          p_steam_bar=float(self.p_w() / 1e5), ocean_m=float(self.W_liq / (1000.0 * self.A)),
                          crust=bool(self.crust), flash=float(flash), mass_earth=float(self.M / M_EARTH))

    def record(self, t, flash=0.0):
        self.states.append(self.snapshot(t, flash))

    def event(self, t, cat, msg, imp):
        self.events.append((float(t), cat, msg, int(imp)))

    # ------------------------------------------------------------------------ impacts
    def impact(self, t, c, n_giant):
        had_ocean = self.W_liq > 0.05 * EARTH_OCEAN_MASS
        M_after = (c.m_target + c.m_impactor) * M_EARTH
        self.W_total += self.water_frac * c.m_impactor * M_EARTH
        self.W_trap += self.water_frac * c.m_impactor * M_EARTH        # l'eau de l'impacteur, dans ses roches
        self._set_mass(M_after)
        # le manteau grossit de celui de l'impacteur (même enthalpie) et reçoit la chaleur de l'impact
        self.h += IMPACT_HEAT * c.energy / self.Mm
        f_new = self.melt
        # la roche refondue rend son eau au magma ; l'océan s'évapore si la surface fond. Un petit impact ne
        # fond qu'une région : sa chaleur reste dans le manteau, sous la croûte (cratère, lac de lave local)
        if f_new >= GLOBAL_MELT or not self.crust:
            released = self.W_trap * f_new
            self.W_trap -= released
            self.W_melt += released
            self.degassed = True                   # la surface fond : le carbone des roches dégaze
        giant = c.m_impactor / max(c.m_target, 1e-9) > 0.05
        if f_new >= GLOBAL_MELT or (f_new > 0 and not self.crust):
            self.settled = False
            self.crust = False
            self.T_s = self.T_p
            self.W_atm += self.W_liq
            self.W_liq = 0.0
            if self.mo_start is None:
                self.mo_start = t
        if giant:
            msg = (f"Impact géant : un embryon de {c.m_impactor:.2f} M⊕ percute la planète ({c.m_target:.2f} M⊕) "
                   f"à {c.v_impact:.1f} km/s ; {f_new * 100:.0f} % du manteau fond")
            msg += ", l'océan s'évapore." if had_ocean and not self.crust else "."
            self.event(t, "impact", msg, 1 if f_new > 0.2 else 2)
            self.record(t, flash=1.0)

    # -------------------------------------------------------------------------- pas
    def _cap(self):
        return np.inf if self.dt_cap_myr is None else max(self.dt_cap_myr * MYR, 1.0 * YEAR)

    def step(self, t, t_max):
        """Avance d'un pas adaptatif sans dépasser ``t_max`` ; renvoie le nouveau temps [Myr]."""
        asr, f_xuv = self.absorbed(t)
        F_lim = 282.0 * (self.g / 9.81) ** 0.2
        if not self.crust:
            # ------------------------------------------------ océan de magma : surface fondue
            melt_mass = self.melt * self.Mm
            W_free = self.W_melt + self.W_atm
            self.W_atm = partition(W_free, melt_mass, self.A, self.g)
            self.W_melt = W_free - self.W_atm
            self.T_s = self.T_p
            p = self.p_w()
            F = olr(self.T_s, p, self.g, self.p_c()) - asr
            if asr > F_lim and p > 1e5:
                self.type2 = True
            dh_dt = -F * self.A / self.Mm                                  # J/(kg s)
            slope = CP_MANTLE + (L_FUSION / (T_LIQUIDUS_POT - T_SOLIDUS_POT) if self.melt > 0 else 0.0)
            dT_dt = dh_dt / slope
            dt = 5.0 * self.step_scale / max(abs(dT_dt), 1e-30)            # au plus 5 K par pas
            mdot = 9.0 * EPS_ESCAPE * np.pi * f_xuv * self.R ** 3 / (G * self.M) if p > 1e3 else 0.0
            if mdot > 0:                     # l'échappement puise dans toute l'eau libre (le magma dégaze)
                dt = min(dt, 0.02 * self.step_scale * max(self.W_atm + self.W_melt, 1.0) / mdot)
            dt = min(dt, (t_max - t) * MYR, 0.5 * MYR * self.step_scale, self._cap())
            dt = max(dt, 10.0 * YEAR * min(self.step_scale, 1.0))
            melt_before = self.melt
            self.h += dh_dt * dt
            self.h = max(self.h, enthalpy(T_SOLIDUS_POT) - 1.0) if F > 0 else self.h
            d_cryst = max(melt_before - self.melt, 0.0) * self.Mm
            if d_cryst > 0 and melt_before > 0:
                X = self.W_melt / (melt_before * self.Mm)
                trap = RETENTION * X * d_cryst
                self.W_melt -= trap
                self.W_trap += trap
                # le reste de l'eau du magma cristallisé dégaze
                out = (1.0 - RETENTION) * X * d_cryst
                self.W_melt -= out
                self.W_atm += out
            lost = min(mdot * dt, self.W_atm)
            self.W_atm -= lost
            self.lost += lost
            t_new = t + dt / MYR
            if self.melt <= 0.0:
                # ------------------------------------------- la surface se fige
                self.crust = True
                self.W_atm += self.W_melt
                self.W_melt = 0.0
                self.T_s = min(T_CRUST, self.T_p)
                dur = t_new - (self.mo_start if self.mo_start is not None else t_new)
                self.mo_duration = dur
                first = not any("croûte" in e[2] for e in self.events)
                self.event(t_new, "formation", f"La surface se fige : une croûte se forme après "
                                               f"{_dur(dur)} d'océan de magma (manteau à {self.T_p:.0f} K, "
                                               f"{self.p_w() / 1e5:.0f} bar de vapeur).", 1 if first else 2)
                self.mo_start = None
            return t_new
        # ------------------------------------------------ croûte : l'atmosphère de vapeur refroidit
        p = self.p_w()
        F = olr(self.T_s, p, self.g, self.p_c()) - asr
        if self.W_liq > 0 and (F <= 0 or self.W_atm < 0.02 * (self.W_atm + self.W_liq)):
            # l'océan est formé et la vapeur restante est à l'équilibre : le climat (effet de serre du CO₂ et de
            # la vapeur saturante) est désormais l'affaire du modèle de climat de la boucle principale
            self.settled = True
            return t
        C = (self.W_atm + self.co2_per_kg * self.M) / self.A * CP_VAPOR + C_CRUST
        T_sat = t_saturation(p)
        mdot = 9.0 * EPS_ESCAPE * np.pi * f_xuv * self.R ** 3 / (G * self.M) if (p > 1e3 and self.T_s > T_sat) else 0.0
        if self.T_s > T_sat + 0.5 or F <= 0:
            dT_dt = -F / C
            dt = 10.0 * self.step_scale / max(abs(dT_dt), 1e-30)
            if mdot > 0:
                dt = min(dt, 0.02 * self.step_scale * max(self.W_atm, 1.0) / mdot)
            dt = min(max(dt, 1.0 * YEAR * min(self.step_scale, 1.0)), (t_max - t) * MYR,
                     0.5 * MYR * self.step_scale, self._cap())
            self.T_s = max(self.T_s + dT_dt * dt, min(T_sat, self.T_s)) if F > 0 else self.T_s + dT_dt * dt
            if F <= 0 and self.T_s > T_SOLIDUS_POT:                    # emballement : la surface refond
                self.crust = False
                self.h = enthalpy(self.T_s)
                if self.mo_start is None:
                    self.mo_start = t
            lost = min(mdot * dt, self.W_atm)
            self.W_atm -= lost
            self.lost += lost
            return t + dt / MYR
        # condensation : la chaleur latente fixe la température à la saturation
        rate = F * self.A / L_VAP                                         # kg/s
        dt = 0.02 * self.step_scale * max(self.W_atm, 1.0) / max(rate, 1e-30)
        dt = min(max(dt, 1.0 * YEAR * min(self.step_scale, 1.0)), (t_max - t) * MYR, 0.5 * MYR * self.step_scale,
                 self._cap())
        dm = min(rate * dt, self.W_atm)
        if not self.ocean_ever and dm > 0:
            self.ocean_ever = True
            self.event(t, "océan", f"Premiers océans : la vapeur d'eau se condense ; des pluies torrentielles "
                                   f"forment un océan chaud ({self.T_s - 273.15:.0f} °C).", 1)
        self.W_atm -= dm
        self.W_liq += dm
        self.T_s = t_saturation(self.p_w())
        return t + dt / MYR

    def done(self):
        """La naissance est finie : croûte formée et vapeur condensée en océan (ou plus d'eau du tout)."""
        if not self.crust:
            return False
        if self.W_atm + self.W_liq < 1e-4 * EARTH_OCEAN_MASS:
            return True
        return self.settled


def _dur(myr):
    years = myr * 1e6
    if years < 1000:
        return f"{years:.0f} ans"
    if years < 1e6:
        return f"{years:,.0f} ans".replace(",", " ")
    return f"{myr:.1f} million{'s' if myr >= 2 else ''} d'années".replace(".", ",")


def simulate_birth(acc, bulk, star, t_acc_myr, record_every_myr=None, window=None, step_scale=1.0) -> BirthResult:
    """De la dispersion du disque (T_DISK) à la formation des premiers océans (ou à la planète sèche), d'un bloc
    (voir ``birth_steps`` pour les paramètres)."""
    gen = birth_steps(acc, bulk, star, t_acc_myr, record_every_myr, window, step_scale)
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


def birth_steps(acc, bulk, star, t_acc_myr, record_every_myr=None, window=None, step_scale=1.0):
    """Générateur : la naissance pas à pas. Après chaque pas de temps et chaque impact, il produit l'état
    ``Birth`` (son temps est ``b.t`` ; ``b.pre_impact`` vaut vrai pour l'état juste avant un impact, daté d'un
    milliardième de Ma plus tôt, et ``b.last_impact`` juste après). Un impact est instantané : avec ces deux
    états, une lecture qui interpole entre les images ne fait pas monter la température avant lui. À la fin, le
    générateur renvoie le ``BirthResult`` (valeur de ``StopIteration``). La simulation en direct (``direct.py``) s'en sert pour
    suivre la naissance au rythme de la lecture, en réglant ``b.dt_cap_myr`` entre deux pas.

    Pour la visionneuse (affinage.py) : ``record_every_myr`` ajoute un relevé au moins tous les
    ``record_every_myr`` Ma, dans la fenêtre ``window`` = (t0, t1) si elle est donnée ; ``step_scale`` < 1
    raccourcit d'autant tous les pas de temps (variation de température, échappement, condensation par pas).
    Le modèle ne tire aucun nombre aléatoire : avec ``step_scale`` = 1, l'histoire est identique, seuls les
    relevés sont plus serrés.
    """
    duration = max(float(acc.duration_myr), 1e-9)
    t_scale = getattr(acc, "time_scale_myr", 0.0) * (t_acc_myr / duration)
    b = Birth(acc, bulk, star, t_scale)
    b.step_scale = float(step_scale)
    b.t, b.last_impact, b.pre_impact = T_DISK, False, False
    yield b                                       # l'embryon, à la dispersion du disque
    t = T_DISK
    b.record(t)
    # relevés pour le film et le rapport : à chaque changement net (température, part fondue, océan, vapeur), et
    # au moins tous les 10 % du temps écoulé depuis le début de la phase en cours (impact, croûte, pluie) — une
    # phase lente, comme la cristallisation près du solidus, reçoit ainsi autant d'images qu'elle dure
    rec = {"t": t, "T": b.T_s, "melt": b.melt, "ocean": 0.0, "p": b.p_w(), "phase": (b.crust, False), "t0": t}

    def maybe_record(force=False):
        ocean = b.W_liq / (1000.0 * b.A)
        phase = (b.crust, b.W_liq > 0)
        if phase != rec["phase"]:
            rec["phase"], rec["t0"] = phase, t
            force = True
        dt = t - rec["t"]
        changed = (abs(b.T_s - rec["T"]) > 25.0 or abs(b.melt - rec["melt"]) > 0.02
                   or abs(ocean - rec["ocean"]) > 60.0 or abs(np.log((b.p_w() + 1e3) / (rec["p"] + 1e3))) > 0.15)
        due = dt > max(REC_MIN_MYR, REC_FRACTION * (t - rec["t0"]))
        rec_min = REC_MIN_MYR
        if record_every_myr is not None and (window is None or window[0] - 1e-12 <= t <= window[1] + 1e-12):
            rec_min = min(REC_MIN_MYR, 0.999 * record_every_myr)
            due = due or dt >= 0.999 * record_every_myr
        if force or ((changed or due) and dt > rec_min):
            b.record(t)
            rec.update(t=t, T=b.T_s, melt=b.melt, ocean=ocean, p=b.p_w())

    imps = list(b.impacts)
    n_giant = 0
    t_last_imp = imps[-1][0] if imps else T_DISK
    t_cap = t_last_imp + MAX_YEARS_AFTER
    n_steps = 0
    while True:
        t_next = imps[0][0] if imps else t_cap
        # entre deux impacts, une planète déjà « finie » (croûte et océan) n'a rien à calculer
        if b.done() and imps:
            t = t_next                            # rien ne change d'ici l'impact : on y va directement
        while t < t_next - 1e-12 and not (b.done() and not imps):
            if b.done():
                t = t_next
                break
            if record_every_myr is not None:
                # dans la fenêtre recalculée, le pas de calcul ne dépasse pas l'écart voulu entre deux images
                inside = window is None or window[0] - record_every_myr <= t <= window[1]
                b.dt_cap_myr = record_every_myr if inside else None
            t = b.step(t, t_next)
            n_steps += 1
            maybe_record()
            b.t, b.last_impact, b.pre_impact = t, False, False
            yield b
            if n_steps > 2_000_000:
                break
        if imps and t >= imps[0][0] - 1e-12:
            ti, c = imps.pop(0)
            b.relax_dry(ti)
            b.record(ti - 1e-9)                    # l'état juste avant l'impact
            b.t, b.last_impact, b.pre_impact = ti - 1e-9, False, True
            yield b
            b.pre_impact = False
            n_giant += 1
            b.impact(ti, c, n_giant)
            if b.melt > 0 and b.first_mo:
                b.first_mo = False
                b.event(ti, "formation", f"Océan de magma global : la surface est à {b.T_s:.0f} K sous une "
                                         f"atmosphère de vapeur d'eau.", 1)
            rec.update(t=ti, T=b.T_s, melt=b.melt, ocean=b.W_liq / (1000.0 * b.A), p=b.p_w(), t0=ti,
                       phase=(b.crust, b.W_liq > 0))
            b.t, b.last_impact, b.pre_impact = ti, True, False
            yield b
            continue
        if not imps and (b.done() or t >= t_cap or n_steps > 2_000_000):
            break
    b.relax_dry(t)
    b.record(t)
    # la masse finale est celle de l'accrétion
    if abs(b.M - acc.mass_earth * M_EARTH) > 1e-6 * b.M:
        b._set_mass(acc.mass_earth * M_EARTH)
    if b.lost > 0.01 * EARTH_OCEAN_MASS:
        b.event(t, "atmosphère", f"Pendant la naissance de la planète, {b.lost / EARTH_OCEAN_MASS:.2f} océan(s) "
                                 f"terrestre(s) d'eau se sont échappés dans l'espace.", 2)
    if b.type2:
        b.event(t, "formation", "L'étoile chauffait trop pour que la vapeur se condense (emballement) : l'océan "
                                "de magma a duré tant que l'eau s'échappait.", 2)
    return BirthResult(t_end=float(t), T_mantle=float(b.T_p), water_surface_kg=float(b.W_atm + b.W_liq + b.W_melt),
                       water_mantle_kg=float(b.W_trap), water_lost_kg=float(b.lost),
                       magma_ocean_myr=float(b.mo_duration), planet_type="II" if b.type2 else "I",
                       ocean_formed=b.ocean_ever and b.W_liq > 0, events=b.events, states=b.states)

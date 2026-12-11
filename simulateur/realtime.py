"""Épisodes rapides de l'horloge adaptative : la planète suivie de jour en jour ou de mois en mois.

La simulation n'a qu'une horloge, de la formation de la planète à sa destruction, dont le pas s'adapte :

* **régime stable** (``simulation.py``) : pas géologiques de 1 à 10 Ma ; la vie, à l'équilibre
  écologique, évolue de mutation fixée en mutation fixée ;
* **épisode** (ce module) : quand la situation est perturbée (apparition de la vie, impact, climat qui
  bascule, innovation majeure, oxygénation…), la géologie est gelée et l'on avance par pas courts :
  - **individus** : tant que la vie compte peu d'individus (origine, survivants d'une catastrophe),
    pas de quelques jours (au plus trois générations), démographie au hasard ;
  - **populations** : pas d'un mois à dix ans, choisi d'après la vitesse des changements (biomasse,
    abondance des espèces, température) : quand tout bouge, le temps ralentit ; quand tout se calme, il
    accélère, jusqu'au retour au régime stable.

Pendant un épisode, ce qui évolue en millions d'années (continents, manteau, étoile) est gelé ; le
climat est transitoire et résout les saisons, les éruptions explosives et les impacts sont tirés au
hasard, l'atmosphère et la biosphère évoluent à chaque pas.

**Suivi au ralenti** (simulation en direct, ``direct.py``). Quand la lecture demande des pas plus courts que
le plus court pas géologique (``MIN_GEOLOGY_STEP_YR``, 1 000 ans), la simulation passe dans ce même moteur,
avec ou sans vie : le pas est celui que demande la lecture (``Simulation.watch_yr``), d'un jour à 1 000 ans, et
jamais plus long que ce qu'exige la justesse (régimes des individus et des populations quand la vie existe). La
chimie prébiotique y avance au même rythme qu'en régime géologique. La géologie est gelée par tranches de
``WATCH_SEGMENT_YR`` (1 000 ans) : à la fin de chaque tranche, un pas de rattrapage fait avancer ce qui évolue
lentement (étoile, orbite, manteau, plaques, volcanisme, niveau de la mer) sur la durée de la tranche, sans
refaire ce que la tranche a déjà calculé (climat, atmosphère, vie, chimie, impacts), puis le suivi reprend du
même état. Le temps d'un épisode n'est donc jamais perdu pour la géologie.
"""

from __future__ import annotations

import signal
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .events import History
from .vapeur import absorbed_flux

SECONDS_PER_YEAR = 3.156e7
MONTHS = ["mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre",
          "décembre", "janvier", "février"]     # l'année commence à l'équinoxe de printemps (nord)


def format_year(year, phase0=0.0):
    """« jour 5 », ou « an 12, juillet » : date dans un épisode (fin du pas). ``phase0`` : moment de l'année où
    l'épisode a commencé (fraction d'année depuis l'équinoxe de printemps nord), pour nommer le bon mois."""
    if year < 1.0 / 12.0:
        return f"jour {max(int(round(year * 365.25)), 1)}"
    m = (int(np.floor((year + phase0) * 12 + 1e-6)) - 1) % 12
    y = int(np.floor(year - 1e-9)) + 1
    return f"an {y}, {MONTHS[m]}"


def year_phase(t_myr):
    """Moment de l'année à l'instant ``t_myr`` (fraction d'année depuis l'équinoxe de printemps nord) : un
    calendrier unique pour toute l'histoire, si bien que deux épisodes ou deux tranches de suivi successifs
    gardent des saisons continues."""
    return float((float(t_myr) * 1e6) % 1.0)


def format_step(dt_yr):
    if dt_yr < 1.0 / 12.0 - 1e-9:
        d = dt_yr * 365.25
        return f"{d:.0f} jour" + ("s" if d >= 1.5 else "") if d >= 0.95 else f"{d * 24:.0f} h"
    if dt_yr >= 1e5:
        return f"{dt_yr / 1e6:g} Ma"
    m = dt_yr * 12
    if abs(m - round(m)) < 1e-6 and m < 12:
        return f"{int(round(m))} mois"
    return f"{dt_yr:g} an" + ("s" if dt_yr >= 2 else "")

# Éruptions explosives (indice VEI ≥ 6, aérosols stratosphériques) : sur Terre, environ une tous
# les 50 ans pour VEI ≥ 6 (Pinatubo 1991), une par millénaire pour VEI ≥ 7 (Tambora 1815) et une
# tous les 50 000 ans pour VEI 8 (Toba). Le taux est proportionnel au magmatisme aérien et au volume
# de croûte continentale : les magmas explosifs, riches en silice, naissent dans les zones de
# subduction et sous les continents ; les basaltes d'une jeune planète s'épanchent sans exploser.
VEI6_PER_YEAR_EARTH = 0.02
EARTH_SUBAERIAL_MAGMA_KM3_YR = 4.0
# Augmentation d'albédo planétaire au pic, calée sur les refroidissements observés : Pinatubo
# (VEI 6) ≈ −0,4 °C, Tambora (VEI 7) ≈ −0,7 °C, Toba (VEI 8) quelques degrés.
AEROSOL_ALBEDO = {6: 0.006, 7: 0.010, 8: 0.05}
AEROSOL_EFOLD_YR = 1.0
VEI_NAMES = {6: "comparable au Pinatubo", 7: "comparable au Tambora", 8: "super-éruption, comparable au Toba"}


# Contrôle du pas pendant un épisode
EPS_STEP = 0.05                 # variation relative visée par pas (biomasse, abondances, 1 K de température)
DT_DAY = 1.0 / 365.25
DT_MIN_POP = 1.0 / 12.0         # pas minimal en régime de populations : un mois
DT_MAX_POP = 10.0               # pas maximal pendant un épisode : dix ans
N_INDIVIDUAL_REGIME = 1e9       # en dessous de ce nombre d'individus : régime des individus
STABLE_STEPS = 3                # pas calmes consécutifs au pas maximal avant le retour au régime stable
STEP_LADDER = (1.0 / 12.0, 1.0, 2.0, 5.0, 10.0)
EPS_TEMP = 0.5                  # variation de température visée par pas [K]
CALM_BIO = 0.02                 # calme : biologie qui varie de moins de 2 % par an…
CALM_TEMP = 0.1                 # … et une tendance de température de moins de 0,1 °C par an
CALM_MIN_STEP = 5.0             # le calme se juge sur des pas d'au moins 5 ans
MAX_EPISODE_YEARS = 1000.0      # durée maximale d'un épisode

# Suivi au ralenti demandé par la lecture (simulation en direct)
MIN_GEOLOGY_STEP_YR = 1000.0    # plus court pas géologique (climat à l'équilibre annuel) : en dessous, on suit
WATCH_SEGMENT_YR = 1000.0       # durée d'une tranche de géologie gelée pendant le suivi
WATCH_CAUSE = "suivi au ralenti demandé par la lecture"


@dataclass
class EpisodeSummary:
    index: int
    cause: str
    start_myr: float
    years: float = 0.0
    steps: int = 0
    steps_individuals: int = 0
    steps_populations: int = 0
    end_reason: str = ""
    dt_min: float = np.inf
    dt_max: float = 0.0


class Episode:
    """Suit la planète par pas courts, de la perturbation au retour au calme, ou tant que la lecture le demande
    (``watch``, suivi au ralenti, par tranches de ``WATCH_SEGMENT_YR`` ans de géologie gelée)."""

    def __init__(self, sim, h: dict, index: int, cause: str, watch: bool = False, carry: dict | None = None):
        self.sim = sim
        self.h = h                                 # état géologique gelé au début de l'épisode
        self.watch = bool(watch)                   # suivi au ralenti demandé par la lecture
        self.segment_end = False                   # vrai : fin d'une tranche de suivi (le suivi continue)
        self.year0 = 0.0                           # années déjà suivies dans les tranches précédentes
        self.summary = EpisodeSummary(index, cause, h["t"])
        self.rng = sim.rs["misc"]
        self.aerosol = 0.0
        if carry is not None:                      # tranche suivante d'un même suivi
            self.summary = carry["summary"]
            self.year0 = float(carry["years"])
            self.aerosol = float(carry["aerosol"])
        self.year = 0.0
        self.phase0 = year_phase(h["t"])           # moment de l'année au début (calendrier de la planète)
        self.step_count = 0
        self.cell_area = sim.area2d.ravel().astype(float)
        self.arep = h["arep"]
        self.bio_fluxes: dict = dict(h.get("bio_fluxes") or {})
        self.done = False
        self.regime = "C"
        self.dt_next = DT_DAY
        self._calm = 0
        self._fine_until = 0.0
        self.aerosol_mean = 0.0
        self._past: list = []                       # (année, pas, ln biomasse, T, parts des espèces)
        self.trace: list = []
        from .simulation import EARTH_CONT_VOL
        self.cont_rel = float(min(sim.tec.cont_volume() / EARTH_CONT_VOL, 1.5))
        pr = sim.atm.pressures()
        p_dry = max(sum(pr.values()), 1e-6)
        self.ocs = h["ocs"]
        g = sim.grid
        # sites de la chimie prébiotique (tant que la vie n'existe pas) : côtes, volcans aériens
        land, ocean = h["land"], h["ocean_mask"]
        self.coast_all = h["coast_oc"] | (land & g.dilate(ocean, 1))
        self.subaerial = sorted({v.cell for v in h["vrep"].volcanoes if not v.submarine})
        self.dt_yr = 1.0
        if carry is not None and h.get("cl") is not None:
            # suite d'un suivi : on repart de l'état transitoire laissé par la tranche précédente (le climat garde
            # sa mémoire thermique, les courants ne sont recalculés que si les vents changent)
            self._wind_key = (round(h["cl"].hadley_deg, 1), round(p_dry, 2))
            self.cl = h["cl"]
        else:
            if ocean.any():
                self.ocs = sim.ocean_circ.solve(ocean, h["cl"].hadley_deg, p_dry, iters=6000, tol=1e-6)
            self._wind_key = (round(h["cl"].hadley_deg, 1), round(p_dry, 2))
            self.cl = self._climate(p_dry, pr, transient=False)
        self.T_prev = self.cl.T_mean
        # impact qui a déclenché l'épisode (il commence juste après) : son hiver d'impact (poussières et suies) est
        # suivi pas à pas, comme celui d'un impact tiré pendant l'épisode
        for imp in h.get("impacts") or []:
            self.aerosol = min(self.aerosol + min(0.4, 0.5 * imp.kill_fraction), 0.6)
            self._fine_until = 3.0

    # ---------------------------------------------------------------------- outils
    def _event(self, cat, msg, imp=2):
        s = self.summary
        self.sim._add(self.t_myr, cat, f"[épisode {s.index}, {format_year(self.year0 + self.year, self.phase0 - self.year0)}] "
                                       f"{msg}", imp)

    @property
    def t_myr(self):
        return self.h["t"] + self.year * 1e-6

    def _climate(self, p_dry, pr, transient):
        sim, h = self.sim, self.h
        g = sim.grid
        veg = self.bio_fluxes.get("vegetation")
        currents = (self.ocs.u, self.ocs.v) if (self.ocs is not None and h["ocean_mask"].any()) else None
        dt = self.dt_yr
        return sim.climate.solve(S=h["S"], obliquity=sim.obliquity, ecc=sim.ecc, rotation_period_h=sim.rotation_h,
                                 elevation=h["elevation"], sea_level=h["sea"], ocean=h["ocean_mask"],
                                 vegetation=veg if veg is not None else np.zeros(g.shape),
                                 p_co2=pr["CO2"], p_ch4=pr["CH4"], p_total=p_dry, p_w_max=h["p_w_max"],
                                 water_factor=h["water_factor"], currents=currents,
                                 dist_ocean=h["dist_ocean"], max_iter=600 if not transient else 120,
                                 transient_dt_s=dt * SECONDS_PER_YEAR if transient else None,
                                 aerosol_albedo=self.aerosol_mean,
                                 season=((self.phase0 + self.year - dt) % 1.0, dt) if transient and dt < 1.0 else None)

    # ------------------------------------------------------------- choix du pas
    def _choose_step(self):
        bio = self.sim.bio
        alive = bio is not None and bio.alive and bio.B.shape[0] > 0     # (surface stérilisée : refuge seul)
        n_ind = float(bio.individuals(self.cell_area).sum()) if alive else 0.0
        if not alive:
            # suivi au ralenti sans vie : seul le climat transitoire (Euler implicite, stable à tout pas) avance
            self.regime = "O"
            dt = MIN_GEOLOGY_STEP_YR
        elif n_ind < N_INDIVIDUAL_REGIME:
            # régime des individus : au plus ~3 générations de la lignée dominante par pas
            ph = bio.phenotypes()
            tot = (bio.B * bio.weights[None, :]).sum(axis=1)
            tgen = float(bio.generation_time_yr(ph["mass"][int(np.argmax(tot))]))
            self.regime = "C"
            dt = float(np.clip(3.0 * tgen, DT_DAY, DT_MIN_POP))
        else:
            self.regime = "B"
            dt = self.dt_next
            if self.year < self._fine_until:
                dt = DT_MIN_POP                          # après une grande éruption ou un impact : mois par mois
            dt = float(np.clip(dt, DT_MIN_POP, DT_MAX_POP))
        # la lecture au ralenti demande des pas plus courts : on les prend (jamais plus longs que la justesse ne
        # le permet, ni plus courts qu'un jour : l'insolation est une moyenne journalière)
        w = getattr(self.sim, "watch_yr", None)
        if w is not None:
            dt = min(dt, max(float(w), DT_DAY))
        if self.watch:
            left = WATCH_SEGMENT_YR - self.year          # la tranche de géologie gelée finit à l'heure
            if left > 1e-9:
                dt = min(dt, left)
        return float(dt)

    def _update_controller(self, brep):
        """Vitesse des changements, mesurée sur des moyennes annuelles (les saisons ne comptent pas).

        On compare la dernière année (12 pas d'un mois, ou un pas d'un an ou plus) à la précédente :
        biomasse totale, composition fonctionnelle (part de chaque mode de vie : méthanogènes,
        phototrophes…) et température. Les changements de nom d'espèce dus à la dérive neutre ne
        comptent pas. Le pas suivant vise une variation de 5 % pour la biologie et de 0,5 K pour la
        température, pris sur l'échelle un mois, 1, 2, 5, 10 ans (un échelon à la fois vers le haut ; on ne
        redescend que si les changements sont nettement plus rapides). L'épisode se termine quand, sur des pas
        d'au moins 5 ans, la biologie varie de moins de 2 % par an et la température de moins de 0,1 °C par
        an : les dérives plus lentes (chimie de l'atmosphère) sont laissées au régime stable.
        """
        total = max(float(brep.total_biomass), 1e-300)
        guilds = np.array([brep.guild_biomass.get(k, 0.0) for k in self.sim.bio.guild_names]) / total
        if self._past and abs(self._past[-1][1] - self.dt_yr) > 1e-9:
            self._past = []                      # le pas a changé : on ne compare que des pas identiques
        self._past.append((self.year, self.dt_yr, np.log(total), self.cl.T_mean, guilds))
        n = int(round(1.0 / self.dt_yr)) if self.dt_yr < 1.0 - 1e-9 else 1
        if len(self._past) < 2 * n:
            self.dt_next = max(self.dt_yr, DT_MIN_POP)
            return
        self._past = self._past[-2 * n:]
        older, recent = self._past[:n], self._past[n:]
        span = max(self.dt_yr * n, 1e-9)
        rate_b = abs(np.mean([r[2] for r in recent]) - np.mean([r[2] for r in older])) / span
        rate_T = abs(np.mean([r[3] for r in recent]) - np.mean([r[3] for r in older])) / span
        g_new = np.mean([r[4] for r in recent], axis=0)
        g_old = np.mean([r[4] for r in older], axis=0)
        big = np.maximum(g_new, g_old) >= 0.05
        rate_s = float(np.abs(np.log(np.maximum(g_new[big], 0.01) / np.maximum(g_old[big], 0.01))).max()
                       / span) if big.any() else 0.0
        rate_bio = max(rate_b, rate_s)
        self.rates = (rate_b, rate_s, rate_T)
        dt = min(EPS_STEP / max(rate_bio, 1e-12), EPS_TEMP / max(rate_T, 1e-12))
        cur = int(np.argmin([abs(x - self.dt_yr) for x in STEP_LADDER]))
        allowed = [i for i, x in enumerate(STEP_LADDER) if x <= max(dt, DT_MIN_POP) + 1e-9]
        want = allowed[-1] if allowed else 0
        if want < cur and dt > 0.5 * self.dt_yr:
            want = cur                           # hystérésis : on garde le pas si l'écart est faible
        if self.dt_yr >= 1.0 - 1e-9:
            # Une fois passé aux pas annuels, on ne revient aux saisons résolues que pour un événement
            # (grande éruption, impact) : chaque bascule saisons/moyenne annuelle crée un petit
            # sursaut du climat que le contrôle prendrait pour une perturbation.
            want = max(want, STEP_LADDER.index(1.0))
        self.dt_next = float(STEP_LADDER[min(want, cur + 1)])
        calm = rate_bio < CALM_BIO and rate_T < CALM_TEMP and self.year >= self._fine_until
        if calm and self.dt_yr >= CALM_MIN_STEP - 1e-9:
            self._calm += 1
        elif not calm:
            self._calm = 0

    # ------------------------------------------------------------------- un pas
    def step(self):
        """Avance d'un pas ; renvoie False quand l'épisode se termine."""
        sim, h = self.sim, self.h
        bio = sim.bio
        g = sim.grid
        dt = self._choose_step()
        self.dt_yr = dt
        dt_myr = dt * 1e-6
        self.year += dt
        t = self.t_myr
        rng = self.rng
        sm = self.summary
        sm.steps += 1
        sm.years = self.year0 + self.year
        sm.dt_min = min(sm.dt_min, dt)
        sm.dt_max = max(sm.dt_max, dt)
        if self.regime == "C":
            sm.steps_individuals += 1
        elif self.regime == "B":
            sm.steps_populations += 1

        # ----------------------------------------------------------- éruptions explosives
        # Les aérosols décroissent en ~1 an ; le climat reçoit leur moyenne sur le pas (une éruption
        # tombe à une date au hasard dans le pas).
        tau = AEROSOL_EFOLD_YR
        decay = float(np.exp(-dt / tau))
        mean_sum = self.aerosol * tau * (1.0 - decay)
        self.aerosol *= decay
        vrep = h["vrep"]
        magma_air = vrep.magma_km3_yr * vrep.subaerial_fraction
        rate = VEI6_PER_YEAR_EARTH * magma_air / EARTH_SUBAERIAL_MAGMA_KM3_YR * self.cont_rel
        for _ in range(int(rng.poisson(rate * dt))):
            u = rng.uniform()
            vei = 8 if u < 0.01 else (7 if u < 0.06 else 6)
            left = dt * rng.uniform()                 # temps restant dans le pas après l'éruption
            a0 = AEROSOL_ALBEDO[vei]
            mean_sum += a0 * tau * (1.0 - np.exp(-left / tau))
            self.aerosol = min(self.aerosol + a0 * float(np.exp(-left / tau)), 0.3)
            if vei >= 7:
                self._fine_until = self.year + 3.0
                self._calm = 0
                self._event("volcanisme", f"Éruption explosive d'indice {vei} ({VEI_NAMES[vei]}) : un voile "
                                          f"d'aérosols soufrés assombrit le ciel pendant quelques années.")
        self.aerosol_mean = min(mean_sum / dt, 0.3)

        # ----------------------------------------------------------------- impacts
        # Conséquences géologiques comme en régime géologique (bassin creusé dans la croûte, eau apportée,
        # océan vaporisé, planète pulvérisée) ; le relief affiché reste gelé jusqu'au rattrapage géologique.
        ocean_kg = sim._ocean_liquid_kg(h["liquid_frac"])
        imps = sim.impacts.step(t - sim.t_acc, dt_myr, ocean_kg)
        for imp in imps:
            sim.impacts.apply_crater(sim.tec, imp)
            sim.water += imp.water_delivered_kg
            if imp.diameter_km >= 40.0 or imp.kill_fraction > 0.2 or imp.ocean_vaporized > 0.05:
                sim._flash_t = t
            if imp.disruptive:
                sim.fate = (f"Un impacteur de {imp.diameter_km:.0f} km pulvérise {sim.planet_name} : l'énergie "
                            f"dépasse l'énergie de liaison gravitationnelle de la planète.")
                sim._add(t, "fin", sim.fate, 1)
                sim.destroyed = True
                self._close("la planète est détruite")
                return False
            self.aerosol = min(self.aerosol + min(0.4, 0.5 * imp.kill_fraction), 0.6)
            self.aerosol_mean = max(self.aerosol_mean, self.aerosol)
            self._fine_until = self.year + 3.0
            self._event("impact", f"Un astéroïde de {imp.diameter_km:.0f} km percute la planète : poussières et "
                                  f"suies plongent la surface dans l'obscurité.", 1)
            if imp.ocean_vaporized > 0.9:
                sim.prebio.reactors = []
            if imp.ocean_vaporized > 0.0 and h["ocean_mask"].any():
                sim._impact_steam(t, imp, ocean_kg, h["S"])
                ocean_kg = sim._ocean_liquid_kg(h["liquid_frac"])
            if bio is not None and bio.alive:
                if imp.ocean_vaporized > 0.9 and h["ocean_mask"].any():
                    bio.sterilize(t)
                    self._event("extinction", "L'impact fait bouillir les océans : la surface est stérilisée.", 1)
                else:
                    n = bio.catastrophe(t, imp.kill_fraction)
                    self._event("extinction", f"Hiver d'impact : {bio.last_kill*100:.0f} % de la biomasse périt, "
                                              f"{n} espèce(s) disparaissent.", 1)
                if self.watch and bio.alive and bio.last_kill >= 0.5:
                    self._promote(f"impact d'un bolide de {imp.diameter_km:.0f} km")
            self._calm = 0

        # ------------------------------------------------------------------ climat
        pr = sim.atm.pressures()
        p_dry = max(sum(pr.values()), 1e-6)
        steam = getattr(sim, "steam", None)
        if steam is not None and abs(steam.t_start - t) > 1e-12:
            # vapeur d'un impact précédent : elle rayonne et retombe en pluie pendant le pas ; la surface est la
            # sienne tant qu'elle dure (une vapeur née à la fin de ce pas n'a pas encore évolué)
            steam.advance(dt * SECONDS_PER_YEAR, absorbed_flux(h["S"]), pr["CO2"] * 1e5)
            if steam.done:
                sim._end_steam(t)
        if getattr(sim, "steam", None) is not None:
            cl = sim._steam_climate(self.cl)
        else:
            cl = self._climate(p_dry, pr, transient=True)
        self.cl = cl
        has_ocean = bool(h["ocean_mask"].any() and cl.liquid_fraction > 0.02 and cl.T_mean < 640.0)
        key = (round(cl.hadley_deg, 1), round(p_dry, 2))
        if has_ocean and (self.ocs is None or key != self._wind_key):
            self.ocs = sim.ocean_circ.solve(h["ocean_mask"], cl.hadley_deg, p_dry, iters=6000, tol=1e-6)
            self._wind_key = key

        # -------------------------------------------------------------- atmosphère
        n_ch4_prev = sim.atm.n["CH4"]
        arep = sim.atm.step(dt_myr, volc=vrep, climate=cl, land_mask=h["land"], cell_area=sim.area2d,
                            relief=np.clip(h["elevation"] - h["sea"], 0.0, None),
                            ocean_volume=h["V_liq"] if has_ocean else 0.0, liquid_water=has_ocean,
                            spreading_rel=h["spreading_rel"], bio=self.bio_fluxes, xuv_flux=h["xuv"],
                            field_strength=h["ist"].field_strength, T_eq=h["T_eq"], regime=h["regime"])
        # le méthane n'atteint son équilibre qu'en une durée de vie photochimique
        f_o2 = max(arep.f_o2, 0.0)
        tau_ch4 = 1.0e4 / (1.0 + (f_o2 / 1e-5) ** 0.75)
        sim.atm.n["CH4"] = sim.atm.n["CH4"] + (n_ch4_prev - sim.atm.n["CH4"]) * float(np.exp(-dt / tau_ch4))
        sim.water = max(sim.water - arep.water_lost_kg, 0.0)
        # carbonates subduits vers le manteau : rendus au manteau au prochain pas géologique
        sim._c_mantle_pending = getattr(sim, "_c_mantle_pending", 0.0) + arep.carbon_to_mantle
        self.arep = arep

        # ------------------------------------------------------------------- vie
        brep = None
        if bio is not None and bio.alive and getattr(sim, "steam", None) is None:   # suspendue sous la vapeur
            env = sim._bio_env(cl, h["ocean_mask"] if has_ocean else np.zeros(g.shape, bool), vrep, self.ocs,
                               h["coast_oc"], arep, h["reductant"])
            hint = []
            if abs(cl.T_mean - self.T_prev) > 3.0:
                hint.append("changement climatique brutal")
            if self.aerosol_mean > 0.02:
                hint.append("hiver volcanique")
            brep = bio.step_realtime(t, dt, env, self.cell_area, stress_hint=", ".join(hint))
            for cat, msg in brep.events:
                self._event(cat, msg, 1 if cat in ("évolution", "extinction") else 2)
            self.bio_fluxes = brep.fluxes if brep.alive else {}
            if not bio.alive and bio.refuge is None:
                self._event("extinction", "Plus aucun être vivant ne subsiste sur la planète.", 1)

        # ------------------------------------------------------- chimie prébiotique
        # tant que la vie n'existe pas, la chimie des sites avance comme en régime géologique (par tranches de
        # 1 Ma de temps accumulé, voir PrebioticWorld.step)
        life_exists = bio is not None and (bio.alive or bio.refuge is not None)
        if not life_exists and has_ocean and (bio is None or bio.extinct_time is None or t - bio.extinct_time > 0):
            reductant = h["reductant"]
            ev, notes = sim.prebio.step(t, dt_myr, vents=vrep.vents, ocean=h["ocean_mask"], land=h["land"], T=cl.T,
                                        precip=cl.precip, volcano_cells_subaerial=self.subaerial,
                                        coast=self.coast_all, reductant=reductant, f_o2=arep.f_o2,
                                        uv=arep.uv_surface, liquid_water=has_ocean)
            for n in notes:
                sim._add(t, "chimie", n, 2)
            if ev is not None:
                sim._abiogenesis(t, ev, cl, h["ocean_mask"], vrep, self.ocs, h["coast_oc"], arep, reductant)
                if sim.bio is not None and sim.bio.alive:
                    # l'apparition de la vie est un épisode à part entière : suivie jusqu'au retour au calme
                    self._promote("apparition de la vie")
                    self._past = []
        self.T_prev = cl.T_mean
        self.step_count += 1
        self._record(cl, brep, dt)

        # ------------------------------------------------------------- fin de l'épisode ?
        bio = sim.bio
        alive = bio is not None and bio.alive
        if brep is not None and alive and brep.alive:
            self._update_controller(brep)
        if self.watch:
            if getattr(sim, "watch_yr", None) is None:
                self._close("la lecture accélère")
                return False
            if self.year >= WATCH_SEGMENT_YR - 1e-9:
                self._close("rattrapage géologique", segment=True)
                return False
            return True
        if not alive:
            self._close("la vie s'est éteinte")
            return False
        if self._calm >= STABLE_STEPS:
            self._close("la situation est redevenue stable")
            return False
        if self.year >= MAX_EPISODE_YEARS:
            self._close(f"durée maximale d'un épisode ({MAX_EPISODE_YEARS:g} ans)")
            return False
        return True

    def _close(self, reason, segment=False):
        self.done = True
        self.segment_end = bool(segment)
        sm = self.summary
        sm.years = self.year0 + self.year
        sm.end_reason = reason

    def _promote(self, cause):
        """Le suivi au ralenti devient un épisode ordinaire (apparition de la vie, impact meurtrier) : il durera
        jusqu'au retour au calme, même si la lecture accélère."""
        if not self.watch:
            return
        self.watch = False
        self.summary.cause = cause
        self._calm = 0
        self._event("horloge", f"Le suivi au ralenti devient un épisode rapide ({cause}).", 3)

    def _record(self, cl, brep, dt):
        sim = self.sim
        pr = sim.atm.pressures()
        rec = dict(t=self.t_myr, episode=self.summary.index, year=self.year0 + self.year, dt_years=dt,
                   regime={"C": 1.0, "B": 2.0}.get(self.regime, 0.0), T_mean=cl.T_mean, T_min=float(cl.T.min()),
                   T_max=float(cl.T.max()), ice_frac=cl.ice_fraction, aerosol=self.aerosol_mean,
                   p_co2=pr["CO2"], p_o2=pr["O2"], p_ch4=pr["CH4"])
        if brep is not None and brep.alive:
            gb = brep.guild_biomass
            rec.update(biomass=brep.total_biomass, individuals=brep.individuals, n_species=brep.n_species,
                       n_strains=brep.n_strains, generations=brep.generations,
                       mutants_established=brep.mutants_established,
                       **{f"guild_{i}": gb.get(name, 0.0) for i, name in enumerate(sim.bio.guild_names)})
        sim.fine.record(**rec)

"""Phase 2 : simulation en temps réel après l'apparition de la vie.

Quand la vie apparaît, la simulation géologique (pas de 1 à 10 Ma) s'arrête. On avance alors par pas
de quelques années au plus (1 an par défaut) :

* **Climat** transitoire : la température suit C dT/dt = flux absorbé − flux émis + transport, avec la
  capacité calorifique de la couche de mélange océanique (réponse en quelques années) et des terres.
* **Atmosphère** : mêmes bilans que la phase 1 (CO2, O2, CH4, H2, échappement), intégrés sur un an. Le
  méthane relaxe vers son équilibre avec sa durée de vie photochimique (10 à 10 000 ans).
* **Volcans** : les flux continus de la phase 1, plus des éruptions explosives tirées au hasard
  (indice d'explosivité 6 à 8), dont les aérosols stratosphériques refroidissent le climat 1 à 3 ans.
* **Impacts** : tirés au taux réel (rarissimes à l'échelle de quelques milliers d'années).
* **Courants marins** recalculés tous les 10 ans.
* **Vie** : populations d'individus, générations, mutations et sélection (``Biosphere.step_realtime``).

Ce qui évolue en millions d'années (dérive des continents, refroidissement du manteau, luminosité de
l'étoile, cycle des carbonates à long terme) est gelé : sur quelques milliers d'années, ces changements
sont négligeables.

La phase s'arrête après le nombre d'années demandé, si la vie s'éteint, ou quand l'utilisateur
l'interrompt (Ctrl+C). Son état peut être sauvegardé puis repris.
"""

from __future__ import annotations

import signal
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .biosphere import GUILDS
from .events import History

SECONDS_PER_YEAR = 3.156e7
MONTHS = ["mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre",
          "décembre", "janvier", "février"]     # l'année commence à l'équinoxe de printemps (nord)


def format_year(year):
    """« an 12, juillet » : l'année et le mois (fin du pas)."""
    k = int(np.floor(year * 12 + 1e-6)) - 1
    y, m = divmod(max(k, 0), 12)
    return f"an {y + 1}, {MONTHS[m]}"


def format_step(dt_yr):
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


@dataclass
class RealTimeEvent:
    year: float
    category: str
    message: str

    def line(self):
        return f"[{format_year(self.year):>16}] {self.message}"


@dataclass
class RealTimeResult:
    years: float = 0.0
    start_myr: float = 0.0
    years_per_step: float = 1.0
    end_reason: str = ""
    history: History = field(default_factory=History)
    events: list = field(default_factory=list)


class RealTimePhase:
    """Avance la planète et sa biosphère par pas de quelques années."""

    def __init__(self, sim, h: dict, years_per_step: float = 1.0 / 12.0, n_candidates: int = 40,
                 record_every: int = 1):
        self.sim = sim
        self.h = h                                 # état de la planète au moment où la vie apparaît
        self.dt_yr = float(np.clip(years_per_step, 1.0 / 365.0, 5.0))
        self.n_candidates = int(n_candidates)          # mutants examinés par an
        self.record_every = max(int(record_every), 1)
        self.res = RealTimeResult(start_myr=h["t"], years_per_step=self.dt_yr)
        self.rng = sim.rs["misc"]
        self.aerosol = 0.0
        self.year = 0.0
        self.step_count = 0
        g = sim.grid
        self.cell_area = sim.area2d.ravel().astype(float)
        self.ocs = h["ocs"]
        self.cl = h["cl"]
        self.arep = h["arep"]
        self.bio_fluxes: dict = {}
        self.T_prev = h["cl"].T_mean
        self.stopped = False
        from .simulation import EARTH_CONT_VOL
        self.cont_rel = float(min(sim.tec.cont_volume() / EARTH_CONT_VOL, 1.5))
        # Point de départ : climat d'équilibre bien convergé et courants résolus avec soin. Les
        # continents et les vents ne changent pas pendant la phase temps réel ; les courants ne sont
        # recalculés que si les vents changent (cellule de Hadley, pression).
        pr = sim.atm.pressures()
        p_dry = max(sum(pr.values()), 1e-6)
        if h["ocean_mask"].any():
            self.ocs = sim.ocean_circ.solve(h["ocean_mask"], h["cl"].hadley_deg, p_dry, iters=6000, tol=1e-6)
        self._wind_key = (round(h["cl"].hadley_deg, 1), round(p_dry, 2))
        self.cl = self._climate(p_dry, pr, transient=False)
        self.T_prev = self.cl.T_mean

    # ---------------------------------------------------------------------- outils
    def _event(self, cat, msg):
        self.res.events.append(RealTimeEvent(self.year, cat, msg))
        if self.sim.log is not None:
            self.sim._say(f"  [an {self.year:.0f}] {msg}")

    @property
    def t_myr(self):
        return self.h["t"] + self.year * 1e-6

    def _climate(self, p_dry, pr, transient):
        sim, h = self.sim, self.h
        g = sim.grid
        veg = self.bio_fluxes.get("vegetation")
        currents = (self.ocs.u, self.ocs.v) if (self.ocs is not None and h["ocean_mask"].any()) else None
        return sim.climate.solve(S=h["S"], obliquity=sim.obliquity, ecc=sim.ecc, rotation_period_h=sim.rotation_h,
                                 elevation=h["elevation"], sea_level=h["sea"], ocean=h["ocean_mask"],
                                 vegetation=veg if veg is not None else np.zeros(g.shape),
                                 p_co2=pr["CO2"], p_ch4=pr["CH4"], p_total=p_dry, p_w_max=h["p_w_max"],
                                 water_factor=h["water_factor"], currents=currents,
                                 dist_ocean=h["dist_ocean"], max_iter=600 if not transient else 120,
                                 transient_dt_s=self.dt_yr * SECONDS_PER_YEAR if transient else None,
                                 aerosol_albedo=self.aerosol,
                                 season=((self.year - self.dt_yr) % 1.0, self.dt_yr)
                                 if transient and self.dt_yr < 1.0 else None)

    # ------------------------------------------------------------------- un pas
    def step(self):
        sim, h = self.sim, self.h
        bio = sim.bio
        g = sim.grid
        dt = self.dt_yr
        dt_myr = dt * 1e-6
        self.year += dt
        t = self.t_myr
        rng = self.rng

        # ----------------------------------------------------------- éruptions explosives
        self.aerosol *= float(np.exp(-dt / AEROSOL_EFOLD_YR))
        vrep = h["vrep"]
        magma_air = vrep.magma_km3_yr * vrep.subaerial_fraction
        rate = VEI6_PER_YEAR_EARTH * magma_air / EARTH_SUBAERIAL_MAGMA_KM3_YR * self.cont_rel
        for _ in range(int(rng.poisson(rate * dt))):
            u = rng.uniform()
            vei = 8 if u < 0.01 else (7 if u < 0.06 else 6)
            self.aerosol = min(self.aerosol + AEROSOL_ALBEDO[vei], 0.3)
            if vei >= 7:
                self._event("volcanisme", f"Éruption explosive d'indice {vei} ({VEI_NAMES[vei]}) : un voile "
                                          f"d'aérosols soufrés assombrit le ciel pendant quelques années.")

        # ----------------------------------------------------------------- impacts
        imps = sim.impacts.step(t - sim.t_acc, dt_myr, sim.water * h["liquid_frac"])
        for imp in imps:
            self.aerosol = min(self.aerosol + min(0.4, 0.5 * imp.kill_fraction), 0.6)
            self._event("impact", f"Un astéroïde de {imp.diameter_km:.0f} km percute la planète : poussières et "
                                  f"suies plongent la surface dans l'obscurité.")
            if bio is not None and bio.alive:
                n = bio.catastrophe(t, imp.kill_fraction)
                self._event("extinction", f"Hiver d'impact : {bio.last_kill*100:.0f} % de la biomasse périt, "
                                          f"{n} espèce(s) disparaissent.")

        # ------------------------------------------------------------------ climat
        pr = sim.atm.pressures()
        p_dry = max(sum(pr.values()), 1e-6)
        cl = self._climate(p_dry, pr, transient=True)
        self.cl = cl
        has_ocean = bool(h["ocean_mask"].any() and cl.liquid_fraction > 0.02 and cl.T_mean < 640.0)

        # ---------------------------------------------------------- courants marins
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
        k = float(np.exp(-dt / tau_ch4))
        sim.atm.n["CH4"] = sim.atm.n["CH4"] + (n_ch4_prev - sim.atm.n["CH4"]) * k
        sim.water = max(sim.water - arep.water_lost_kg, 0.0)
        self.arep = arep

        # ------------------------------------------------------------------- vie
        brep = None
        if bio is not None and bio.alive:
            env = sim._bio_env(cl, h["ocean_mask"] if has_ocean else np.zeros(g.shape, bool), vrep, self.ocs,
                               h["coast_oc"], arep, h["reductant"])
            hint = []
            if abs(cl.T_mean - self.T_prev) > 3.0:
                hint.append("changement climatique brutal")
            if self.aerosol > 0.05:
                hint.append("hiver volcanique")
            n_cand = int(rng.poisson(self.n_candidates * dt))
            brep = bio.step_realtime(t, dt, env, self.cell_area, n_candidates=n_cand,
                                     stress_hint=", ".join(hint))
            for cat, msg in brep.events:
                self._event(cat, msg)
            self.bio_fluxes = brep.fluxes if brep.alive else {}
            if not bio.alive:
                self._event("extinction", "Plus aucun être vivant ne subsiste sur la planète.")
        self.T_prev = cl.T_mean
        self.step_count += 1
        if self.step_count % self.record_every == 0 or brep is None or not brep.alive:
            self._record(cl, arep, brep)
        return brep

    def _record(self, cl, arep, brep):
        pr = self.sim.atm.pressures()
        rec = dict(year=self.year, T_mean=cl.T_mean, T_min=float(cl.T.min()), T_max=float(cl.T.max()),
                   ice_frac=cl.ice_fraction, albedo=cl.albedo_mean, aerosol=self.aerosol,
                   p_co2=pr["CO2"], p_o2=pr["O2"], p_ch4=pr["CH4"], p_h2=pr["H2"])
        if brep is not None and brep.alive:
            gb = brep.guild_biomass
            rec.update(biomass=brep.total_biomass, n_species=brep.n_species, n_strains=brep.n_strains,
                       productivity=brep.productivity_rel, oxygenic=brep.oxygenic_rel,
                       generations=brep.generations, extinctions=brep.extinctions,
                       originations=brep.originations, mutants_tried=brep.mutants_tried,
                       mutants_established=brep.mutants_established,
                       **{f"guild_{i}": gb.get(name, 0.0) for i, name in enumerate(GUILDS)})
            for k in ("T_opt", "size", "hetero", "mutrate", "dispersal", "o2_tol"):
                rec[f"trait_{k}"] = brep.mean_traits.get(k, np.nan)
        self.res.history.record(**rec)

    # --------------------------------------------------------------- boucle
    def run(self, n_years: float, progress_every_s: float = 5.0, max_minutes=None):
        """Avance de ``n_years`` années, ou jusqu'à l'extinction de la vie, ou jusqu'à Ctrl+C, ou
        jusqu'à ``max_minutes`` minutes de calcul."""
        sim = self.sim
        n_steps = int(np.ceil(n_years / self.dt_yr - 1e-9))
        last = time.time()
        wall0 = time.time()
        reason = "terminée"
        # Ctrl+C : on termine le pas en cours, puis on s'arrête proprement
        self._stop = False
        old_handler = None
        if threading.current_thread() is threading.main_thread():
            def _handler(signum, frame):
                self._stop = True
            old_handler = signal.signal(signal.SIGINT, _handler)
        try:
            for _ in range(n_steps):
                if self._stop:
                    reason = "interrompue par l'utilisateur"
                    self.stopped = True
                    break
                brep = self.step()
                if sim.bio is None or not sim.bio.alive:
                    reason = "arrêtée : la vie s'est éteinte"
                    break
                if max_minutes is not None and time.time() - wall0 > 60.0 * max_minutes:
                    reason = f"arrêtée après {max_minutes:g} minutes de calcul"
                    break
                if sim.log is not None and time.time() - last > progress_every_s:
                    last = time.time()
                    sim._say(f"  … {format_year(self.year):>16} | T = {self.cl.T_mean-273.15:6.1f} °C | "
                             f"{brep.n_species} espèces, {brep.n_strains} souches | "
                             f"{brep.generations:.0f} générations/an | mutants établis "
                             f"{brep.mutants_established}")
        except KeyboardInterrupt:
            reason = "interrompue par l'utilisateur"
            self.stopped = True
        finally:
            if old_handler is not None:
                signal.signal(signal.SIGINT, old_handler)
        self.res.years = self.year
        self.res.end_reason = reason
        return self.res

"""Orchestrateur : de la poussière du disque à la destruction de la planète.

Déroulement
-----------
1. **Étoile** : modèle d'évolution (luminosité, rayon, masse, XUV).
2. **Accrétion** : N-corps des embryons planétaires ; impacts géants, lune,
   rotation, obliquité, eau apportée par les embryons lointains.
3. **Formation** : différenciation noyau/manteau, océan de magma, volatils.
4. **Boucle principale** (pas de temps adaptatif, en millions d'années) :
   intérieur → tectonique → impacts → niveau marin → volcanisme → climat →
   courants océaniques → atmosphère → chimie prébiotique → biosphère.
   Chaque module lit l'état des autres : tout est couplé (le volcanisme
   alimente l'effet de serre, l'altération des roches le retire, la vie
   change l'atmosphère, le climat change la vie, …).
5. **Fin** : engloutissement par l'étoile géante rouge, vaporisation par une
   supernova, impact destructeur — ou survie gelée autour d'une naine blanche.

Le temps ``t`` est compté en millions d'années (Ma) depuis la naissance de
l'étoile.
"""

from __future__ import annotations

import copy
import gzip
import os
import pickle
import signal
import threading
import time
import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .accretion import run_accretion
from .atmosphere import W_LAND_EARTH, Atmosphere
from .biosphere import BioEnv, Biosphere
from .climate import Climate
from .config import RandomStreams, SimConfig
from .constants import (AU, CP_WATER, EARTH_OCEAN_MASS, L_SUN, L_VAP, M_EARTH, M_SUN, R_EARTH, R_SUN,
                        RHO_SEAWATER, MYR, SIGMA_SB, YEAR)
from .events import Chronicle, History, format_time
from .formation import form_planet
from .birth import T_DISK, simulate_birth
from .mantle import tidal_heating
from .grid import SphericalGrid
from .impacts import ImpactModel
from .interior import REGIME_NAMES, Interior
from .names import NameGenerator
from .ocean import OceanCirculation, solve_sea_level
from .prebiotic import SITE_NAMES, PrebioticWorld
from .realtime import MIN_GEOLOGY_STEP_YR, N_INDIVIDUAL_REGIME, WATCH_CAUSE, Episode, format_step, format_year
from .star import PHASE_NAMES, Star
from .tectonics import Tectonics
from .vapeur import MIN_STEAM_PA, ImpactSteam, absorbed_flux
from .volcanism import EARTH_NEW_CRUST_AREA, Volcanism

EARTH_CONT_VOL = 7.0e15     # aire × épaisseur de la croûte continentale terrestre [m²·km]
EARTH_Q_CORE = 0.066        # flux de chaleur à la limite noyau-manteau terrestre [W/m²]
IMPACT_EPISODE_GAP_MYR = 10.0   # écart minimal entre deux épisodes déclenchés par un impact
REGIME_NAMES = {"G": "géologique, sans vie", "A": "stable", "B": "populations", "C": "individus",
                "O": "suivi au ralenti, sans vie"}
EARTH_SO2_MOL_MYR = 2.5e17     # dégazage volcanique de SO2 de la Terre (~ 15 Mt/an)
BIO_FLUX_TAU_MYR = 30.0     # temps de réponse des flux biogéochimiques (nutriments, sédiments) [Ma]


@dataclass
class Snapshot:
    time: float
    elevation: np.ndarray
    sea_level: float
    ocean: np.ndarray
    T: np.ndarray
    ice: np.ndarray
    plate_id: np.ndarray
    cont: np.ndarray
    precip: np.ndarray
    vents: np.ndarray
    psi: np.ndarray | None = None
    biomass: np.ndarray | None = None
    vegetation: np.ndarray | None = None
    guild: np.ndarray | None = None
    label: str = ""


@dataclass
class SimulationResult:
    config: SimConfig
    planet_name: str
    star_description: str
    accretion: object
    bulk: object
    chronicle: Chronicle
    history: History
    snapshots: list
    species: list
    fate: str
    end_time: float
    summary: dict
    grid: SphericalGrid
    runtime_s: float = 0.0
    transitions: dict = field(default_factory=dict)
    episodes: list = field(default_factory=list)
    fine: object = None
    clock: list = field(default_factory=list)
    paused: bool = False
    guild_names: list = field(default_factory=list)
    founding: list = field(default_factory=list)       # premières populations, cellule par cellule
    biographies: list = field(default_factory=list)    # vies d'individus suivies
    genealogies: list = field(default_factory=list)    # ascendances jusqu'à la première cellule
    lineages: object = None                            # registre complet des lignées
    bestiary: list = field(default_factory=list)       # formes des organismes marquants
    film: list = field(default_factory=list)           # images légères de la planète (film.py)
    birth_end: float | None = None                     # fin de la naissance de la planète (birth.py) [Ma]


def load_state(path) -> "Simulation":
    """Relit un état écrit par ``Simulation.dump`` (compressé ou non)."""
    with open(path, "rb") as f:
        magic = f.read(2)
    with (gzip.open(path, "rb") if magic == b"\x1f\x8b" else open(path, "rb")) as f:
        return pickle.load(f)


class Simulation:
    def __init__(self, cfg: SimConfig, log=None):
        self.cfg = cfg
        if log is None and cfg.verbose:
            log = print
        self.log = log
        self.rs = RandomStreams(cfg.seed)
        self.grid = SphericalGrid(cfg.nlat, cfg.nlon)
        self.names = NameGenerator(self.rs["names"])
        self.planet_name = self.names.planet()
        self.chron = Chronicle(log)
        self.hist = History()
        self.snapshots: list[Snapshot] = []
        self.film: list[dict] = []          # images légères de la planète, pour le film (film.py)
        self.fate = ""
        self.destroyed = False
        self.flags: dict = {}
        self.bio: Biosphere | None = None
        # horloge adaptative
        self._L = None                  # état de la boucle (reprise après une suspension)
        self.episode = None             # épisode rapide en cours
        self.episodes: list = []
        self.fine = History()           # séries des pas courts (épisodes)
        self.clock: list = []           # (temps en Ma, pas en années, régime) de chaque pas
        self._last_episode_end = -1e9
        self._last_impact_episode = -1e9
        # suivi au ralenti (simulation en direct) : pas voulu par la lecture [années], ou None
        self.watch_yr = None
        self._h_last = None             # état géologique du dernier pas (point de départ d'un suivi)
        self._watch_carry = None        # suivi en cours entre deux tranches (résumé, années, aérosols)
        self._geo_owed_myr = 0.0        # durée des épisodes que la géologie doit encore rattraper [Ma]
        self._c_mantle_pending = 0.0    # carbone des carbonates subduits, à rendre au manteau [mol]
        self.steam = None               # atmosphère de vapeur laissée par un impact (vapeur.py)
        self._flash_t = None            # instant du dernier grand impact (éclair dans les images)
        self._paused = False
        self._finished = False
        self._runtime = 0.0
        self.supercontinent_name = None

    # ======================================================================= outils
    def _say(self, msg):
        if self.log is not None:
            self.log(msg)

    def _add(self, t, cat, msg, imp=2, **kw):
        return self.chron.add(t, cat, msg, imp, **kw)

    # ================================================================ mise en place
    def _setup(self):
        """Étoile, accrétion, formation, naissance de la planète, puis mise en place des sous-systèmes."""
        self._setup_formation()
        self._setup_after_birth(simulate_birth(self.acc, self.bulk, self.star, self.t_acc))

    def _setup_formation(self):
        """Étoile, accrétion et formation, jusqu'aux entrées de la naissance (``self._birth_inputs``)."""
        cfg = self.cfg
        rs = self.rs
        star = Star(cfg.star_mass, rs["star"])
        self.star = star
        self._say(f"=== Simulation de la planète {self.planet_name} (graine {cfg.seed}) ===")
        self._add(0.0, "étoile", f"Naissance de l'étoile. {star.describe()}", 1)

        # ---------------------------------------------------------------- accrétion
        s0 = star.state(star.t_zams + 1.0)          # la composition du disque est calée sur l'étoile de la ZAMS
        t_wall = time.time()
        acc = run_accretion(cfg, cfg.star_mass, s0.luminosity, rs["accretion"], log=self.log)
        if cfg.obliquity_deg is not None:
            acc.obliquity_deg = float(cfg.obliquity_deg)
        self.acc = acc
        t_acc = float(np.clip(acc.duration_myr, 3.0, 300.0))
        self.t_acc = t_acc
        self._add(0.3, "formation", f"Le disque protoplanétaire contient {acc.initial_disk_mass:.1f} masses "
                                    f"terrestres de roches ; {cfg.n_embryos} embryons planétaires s'y forment "
                                    f"({acc.n_wet_embryos} riches en eau, venus d'au-delà de la ligne des glaces).", 2)
        # les impacts géants sont datés et racontés par la naissance de la planète (birth.py)
        t_acc_end = T_DISK + t_acc
        if acc.moon_mass_ratio > 0:
            self._add(t_acc_end, "formation", f"Le dernier impact géant éjecte un disque de débris qui s'agglomère en "
                                          f"une lune de {acc.moon_mass_ratio*100:.1f} % de la masse de la planète : "
                                          f"elle stabilisera l'axe de rotation.", 1)
        else:
            self._add(t_acc_end, "formation", "Aucune grosse lune ne se forme : l'axe de rotation sera instable "
                                          "(variations chaotiques de l'obliquité).", 2)
        if acc.siblings:
            sib = ", ".join(f"{m:.2f} M⊕ à {a:.2f} UA" for m, a, e in acc.siblings[:4])
            self._add(t_acc_end, "formation", f"{len(acc.siblings)} autre(s) planète(s) rocheuse(s) dans le système : {sib}.", 3)
        self._add(t_acc_end + 1e-6, "formation", f"Fin de l'accrétion ({acc.n_collisions_total} collisions) : {self.planet_name} "
                                      f"pèse {acc.mass_earth:.2f} M⊕, orbite à {acc.a_au:.2f} UA (e = {acc.eccentricity:.3f}), "
                                      f"journée de {acc.spin_period_h:.1f} h, obliquité {acc.obliquity_deg:.0f}°, "
                                      f"eau = {acc.water_mass_fraction*100:.3f} % de la masse.", 1)
        self._say(f"  (accrétion calculée en {time.time()-t_wall:.1f} s)")

        # ---------------------------------------------------------------- formation
        s = star.state(t_acc_end)
        bulk = form_planet(acc, s.luminosity, s.xuv_fraction, rs["formation"])
        self.bulk = bulk
        # naissance pas à pas : impacts géants datés, océan de magma, atmosphère de vapeur, pluie (birth.py) ;
        # elle remplace l'estimation de la durée de l'océan de magma et le partage de l'eau faits par form_planet
        # entrées de la naissance, gardées telles quelles : la visionneuse peut la recalculer plus finement
        # (affinage.py), à l'identique puisqu'elle ne tire aucun nombre aléatoire
        self._birth_inputs = (copy.deepcopy(bulk), float(t_acc))
        self._t_acc_end = t_acc_end

    def _setup_after_birth(self, birth):
        """Suite de la mise en place, une fois la naissance calculée (d'un bloc par ``_setup``, ou pas à pas par
        la simulation en direct, ``direct.py``)."""
        cfg, rs, star, acc, bulk = self.cfg, self.rs, self.star, self.acc, self.bulk
        t_acc_end = self._t_acc_end
        self.birth = birth
        self._setup_done = True
        bulk.water_surface_kg = birth.water_surface_kg
        bulk.water_mantle_kg = birth.water_mantle_kg
        bulk.water_lost_magma_kg = birth.water_lost_kg
        bulk.magma_ocean_myr = birth.magma_ocean_myr
        bulk.planet_type = birth.planet_type
        bulk.T_mantle0 = birth.T_mantle
        for cat, msg in bulk.events:
            if cat == "formation" and msg.startswith("Différenciation"):
                self._add(t_acc_end, cat, msg, 2)
        for tt, cat, msg, imp in birth.events:
            self._add(tt, cat, msg, imp)
        if birth.ocean_formed:
            self.flags["ocean_ever"] = True
        t0 = max(birth.t_end, t_acc_end)
        self.t0 = t0
        self._add(t0, "formation", f"La planète est formée : rayon {bulk.radius_m/1e3:.0f} km, gravité "
                                   f"{bulk.gravity:.2f} m/s², manteau à {bulk.T_mantle0:.0f} K ; la géologie, le "
                                   f"climat et la chimie prennent le relais.", 2)

        # ------------------------------------------------------------- sous-systèmes
        g = self.grid
        R, M, grav = bulk.radius_m, bulk.mass_kg, bulk.gravity
        self.R, self.M, self.g = R, M, grav
        self.A = 4 * np.pi * R ** 2
        self.area2d = g.area(R)
        self.area = self.area2d.ravel()
        self.interior = Interior(M, R, bulk.core_mass_fraction, bulk.T_mantle0, bulk.T_core0,
                                 bulk.water_mantle_kg, bulk.radiogenic_factor, bulk.carbon_mantle_frac)
        n_plates = int(rs["tectonics"].integers(8, 16))
        self.tec = Tectonics(g, R, rs["tectonics"], t0, 15.0, n_plates)
        self.volc = Volcanism(g, rs["volcanism"])
        self.climate = Climate(g, R, grav)
        self.rotation_h = float(acc.spin_period_h)
        self.obliquity = float(acc.obliquity_deg)
        self.ocean_circ = OceanCirculation(g, R, self.rotation_h)
        n_h2 = 2e-3 * bulk.nitrogen_mol * 10 ** (-0.5 * (bulk.delta_iw - 1.0))
        self.atm = Atmosphere(R, M, grav, bulk.nitrogen_mol, bulk.carbon_surface_mol, bulk.argon_mol, n_h2)
        self.impacts = ImpactModel(g, rs["impacts"], M, R)
        self.prebio = PrebioticWorld(g, rs["prebiotic"], cfg.prebiotic_reactors, cfg.prebiotic_steps)
        self.water = float(bulk.water_surface_kg)
        self.water0 = max(self.water, 1.0)
        self.delta_iw = float(bulk.delta_iw)
        self.a_au = float(acc.a_au)
        self.ecc = float(acc.eccentricity)
        self.M_star_ref = star.state(t0).mass
        self.a_ref = self.a_au
        self.moon = float(acc.moon_mass_ratio)
        # l'étoile atteint la séquence principale pendant la naissance de la planète : on le note ici ; sinon la
        # boucle principale le notera au passage
        if star.t_zams <= t0:
            self._add(star.t_zams, "étoile", "L'étoile atteint la séquence principale : la fusion de l'hydrogène "
                                             "s'allume dans son cœur ; sa contraction s'arrête et elle devient "
                                             "stable pour des milliards d'années.", 1)
        self.flags["star_phase"] = star.state(t0).phase
        self.chron.events.sort(key=lambda e: e.time)          # la naissance a été racontée après l'accrétion
        self._birth_film(birth)

    def _star_light(self, t):
        """Température de l'étoile et flux reçu (relatif au flux solaire actuel sur la Terre), pour le film."""
        st = self.star.state(t)
        return float(st.teff), float(st.luminosity / max(getattr(self, "a_au", self.acc.a_au), 1e-3) ** 2)

    def _birth_film(self, birth):
        """Images du film pendant la naissance : un modèle global, donc des champs uniformes (température de
        surface, océan global, nuages de la condensation), aux instants calculés par birth.py."""
        if not float(getattr(self.cfg, "film_every_myr", 0.0) or 0.0):
            return
        self.__dict__.setdefault("film", []).extend(self.birth_frames(birth.states))

    def birth_frames(self, states) -> list:
        """Images du film tirées des relevés de birth.py (champs uniformes : la naissance est un modèle global)."""
        g = self.grid
        film = []
        zeros8 = np.zeros(g.shape, np.uint8)
        for st in states:
            teff, s_rel = self._star_light(st.t)
            raining = st.crust and st.p_steam_bar > 1.0 and st.T_surface < 650.0
            film.append({
                "t": float(st.t), "sea": float(st.ocean_m),
                "elevation": np.zeros(g.shape, np.float16), "ocean": np.full(g.shape, st.ocean_m > 5.0),
                "T": np.full(g.shape, st.T_surface, np.float16), "ice": zeros8,
                "precip": np.full(g.shape, 255 if raining else 0, np.uint8),
                "vegetation": zeros8, "biomass": zeros8,
                "steam": float(st.p_steam_bar), "flash": float(st.flash), "teff": teff, "s_rel": s_rel,
                "melt": float(st.melt) if not st.crust else 0.0, "life": None, "life_map": zeros8,
            })
        return film

    # ================================================================== simulation
    def run(self) -> SimulationResult:
        """Simule la planète avec une horloge unique à pas adaptatif.

        Peut être rappelée après une suspension (Ctrl+C, ``max_minutes``, ``max_steps``) : la simulation
        reprend exactement là où elle s'était arrêtée.
        """
        wall0 = time.time()
        cfg = self.cfg
        if self._L is None:
            if not getattr(self, "_setup_done", False):      # la simulation en direct la fait elle-même
                self._setup()
            g = self.grid
            t = self.t0
            step = 0
            next_snap = t
            T_surf = 1500.0
            liquid_frac = 1.0
            cl = ocs = arep = None
            bio_fluxes: dict = {}
            has_ocean = bool(getattr(getattr(self, "birth", None), "ocean_formed", False))   # océan de la naissance
            ocean_mask = np.zeros(g.shape, dtype=bool)
            dist_ocean = np.zeros(g.shape)
            recent: dict = {}
            T_prev_mean = None
            elevation = sea = vrep = None
        else:
            L = self._L
            t, step, next_snap, T_surf, liquid_frac = L["t"], L["step"], L["next_snap"], L["T_surf"], L["liquid_frac"]
            cl, ocs, arep, bio_fluxes, has_ocean = L["cl"], L["ocs"], L["arep"], L["bio_fluxes"], L["has_ocean"]
            ocean_mask, dist_ocean, recent, T_prev_mean = L["ocean_mask"], L["dist_ocean"], L["recent"], L["T_prev_mean"]
            elevation, sea, vrep = L["elevation"], L["sea"], L["vrep"]
            self._say(f"=== Reprise à {format_time(t)} ===")
        if not hasattr(self, "_c_mantle_pending"):            # état enregistré par une version antérieure
            self._c_mantle_pending = arep.carbon_to_mantle if arep is not None else 0.0
        g = self.grid
        star = self.star
        rng = self.rs["misc"]
        last_print = time.time()
        self._paused = False
        steps_this_run = 0
        self._stop = False
        old_handler = None
        if threading.current_thread() is threading.main_thread():
            def _handler(signum, frame):
                self._stop = True
            old_handler = signal.signal(signal.SIGINT, _handler)

        def save():
            self._L = dict(t=t, step=step, next_snap=next_snap, T_surf=T_surf, liquid_frac=liquid_frac, cl=cl,
                           ocs=ocs, arep=arep, bio_fluxes=bio_fluxes, has_ocean=has_ocean, ocean_mask=ocean_mask,
                           dist_ocean=dist_ocean, recent=recent, T_prev_mean=T_prev_mean, elevation=elevation,
                           sea=sea, vrep=vrep)

        while True:
            # ---------------------------------------------------------- arrêt demandé
            why = None
            hook = getattr(self, "on_step", None)      # suivi par la visionneuse (affinage.py) ; vrai = arrêter
            if hook is not None and hook(self, t):
                self._stop = True
            if self._stop:
                why = "interrompue par l'utilisateur"
            elif cfg.max_minutes is not None and time.time() - wall0 > 60.0 * cfg.max_minutes:
                why = f"{cfg.max_minutes:g} minutes de calcul écoulées"
            elif cfg.max_steps is not None and steps_this_run >= cfg.max_steps:
                why = f"{cfg.max_steps} pas effectués"
            elif getattr(cfg, "pause_at_myr", None) is not None and t >= cfg.pause_at_myr - 1e-9:
                why = f"arrêt demandé à {format_time(cfg.pause_at_myr)}"
            if why is not None:
                self._paused = True
                self.fate = (f"Simulation suspendue à {format_time(t)} ({why}) : elle peut être reprise là où elle "
                             f"s'est arrêtée.")
                break
            steps_this_run += 1

            # ----------------------------------------------- épisode rapide en cours
            if self.episode is not None:
                ep = self.episode
                going = ep.step()
                t = ep.t_myr
                self.clock.append((t, ep.dt_yr, ep.regime))
                if self.log is not None and time.time() - last_print > 5.0:
                    last_print = time.time()
                    b = self.bio
                    n_ind = float(b.individuals(ep.cell_area).sum()) if b is not None and b.alive else 0.0
                    self._say(f"  … épisode {ep.summary.index} ({ep.summary.cause}), {format_year(ep.year)} | pas "
                              f"{format_step(ep.dt_yr)} | régime {REGIME_NAMES[ep.regime]} | "
                              f"T = {ep.cl.T_mean-273.15:5.1f} °C | {n_ind:.1e} individus")
                if self.destroyed:
                    self._end_episode(ep)
                    break
                if not going:
                    # la suite part de l'état laissé par l'épisode (climat transitoire, atmosphère, courants)
                    bio_fluxes = dict(ep.bio_fluxes)
                    cl, ocs, arep = ep.cl, ep.ocs, ep.arep
                    T_surf = cl.T_mean
                    self._end_episode(ep)
                save()
                continue

            start_cause = None
            pending_impact = None
            # ------------------------------------------------- suivi au ralenti (lecture)
            watch = getattr(self, "watch_yr", None)
            owed = float(getattr(self, "_geo_owed_myr", 0.0))
            if watch is None and getattr(self, "_watch_carry", None) is not None:
                self._finish_watch(t)
            # pendant un suivi, entre deux tranches : pas de rattrapage (la géologie seule, sur la durée suivie)
            catch_up = owed > 0.0 and watch is not None
            hl = getattr(self, "_h_last", None)
            if watch is not None and not catch_up and hl is not None and abs(hl["t"] - t) < 1e-9 and not self.destroyed:
                self._start_watch(hl)
                save()
                continue
            # ----------------------------------------------------------- pas de temps
            age = t - self.t0
            dt = cfg.dt_early_myr if age < 300.0 else cfg.dt_myr
            s = star.state(t)
            if s.phase >= 1:
                rate = star.luminosity_rate(t, h=0.5)
                dt = float(np.clip(0.08 / max(rate, 1e-9), 0.25, dt))
            dead = (not has_ocean) and (self.bio is None or not self.bio.alive) and age > 500.0
            if dead and s.phase == 0:
                dt = max(dt, min(5.0 * cfg.dt_myr, 50.0))
                t_ms_end = star.t_zams + star.t_ms * 0.97
                if t < t_ms_end:
                    dt = min(dt, max(t_ms_end - t, cfg.dt_myr))
            steam = getattr(self, "steam", None)
            if steam is not None:
                # la pluie qui rend l'océan dure quelques milliers d'années : on la suit par au moins quatre pas
                S_now = s.luminosity * L_SUN / (4 * np.pi * (self.a_au * AU) ** 2)
                rem = steam.remaining_s(absorbed_flux(S_now), self.atm.pressures()["CO2"] * 1e5) / MYR
                dt = min(dt, max(rem / 4.0, MIN_GEOLOGY_STEP_YR * 1e-6))
            if t + dt > cfg.max_time_myr:
                dt = cfg.max_time_myr - t
            if catch_up:
                dt = 0.0
            elif dt <= 1e-6:
                self.fate = (f"La simulation s'arrête à {format_time(t)} : {self.planet_name} existe toujours.")
                self._add(t, "fin", self.fate, 1)
                break
            pb = getattr(cfg, "pause_before_myr", None)
            if pb is not None and t + dt > pb + 1e-9:
                # arrêt au dernier pas qui ne dépasse pas ``pause_before_myr`` (visionneuse : la reprise de
                # l'histoire s'arrête juste avant le passage à recalculer)
                self._paused = True
                self.fate = (f"Simulation suspendue à {format_time(t)} (arrêt demandé avant "
                             f"{format_time(pb)}) : elle peut être reprise là où elle s'est arrêtée.")
                break
            t_new = t + dt
            # ce qui évolue lentement (étoile, orbite, manteau, plaques, volcanisme) avance aussi sur la durée des
            # épisodes qui viennent de se terminer : le temps suivi pas à pas n'est pas perdu pour la géologie
            dts = dt + owed
            self._geo_owed_myr = 0.0
            s = star.state(t_new)

            # ----------------------------------------------------- étoile et orbite
            if s.phase != self.flags.get("star_phase", 0):
                old = self.flags.get("star_phase", 0)
                self.flags["star_phase"] = s.phase
                msg = {0: "L'étoile atteint la séquence principale : la fusion de l'hydrogène s'allume dans son "
                          "cœur ; sa contraction s'arrête et elle devient stable pour des milliards d'années.",
                       1: "L'étoile quitte la séquence principale : son cœur d'hydrogène est épuisé, elle enfle "
                          "(sous-géante).",
                       2: "L'étoile devient une géante rouge : son rayon et sa luminosité explosent.",
                       3: "Flash de l'hélium : l'étoile se contracte et brûle de l'hélium (branche horizontale).",
                       4: "Branche asymptotique des géantes : l'étoile gonfle à nouveau et souffle ses couches "
                          "externes (vent stellaire intense).",
                       5: "L'étoile expulse une nébuleuse planétaire ; il ne reste qu'une naine blanche brûlante qui "
                          "refroidit lentement.",
                       6: "SUPERNOVA : le cœur de l'étoile massive s'effondre, l'explosion libère plus d'énergie que "
                          "l'étoile n'en a émis pendant toute sa vie."}.get(s.phase, PHASE_NAMES.get(s.phase, ""))
                if s.phase > old:
                    self._add(t_new, "étoile", msg, 1)
            if s.phase == 6:
                self.fate = (f"{self.planet_name} est vaporisée par l'onde de choc et le rayonnement de la supernova "
                             f"de son étoile.")
                self._add(t_new, "fin", self.fate, 1)
                t = t_new
                self.destroyed = True
                break
            # perte de masse de l'étoile : l'orbite s'élargit (a × M = constante)
            a_ad = self.a_ref * self.M_star_ref / max(s.mass, 1e-3)
            self.a_au = a_ad if self.flags.get("tidal_decay", 0.0) == 0.0 else min(self.a_au, a_ad)
            R_star_au = s.radius * R_SUN / AU
            if s.phase in (2, 3, 4):
                # marées dans l'enveloppe convective de la géante : l'orbite se rétrécit
                x = R_star_au / max(self.a_au, 1e-6)
                k = 8.5e7 * (self.M / M_SUN / 3.0e-6) * (x ** 8) * 3.0e-6
                if k * dts > 1e-4:
                    self.a_au *= float(np.exp(-k * dts))
                    self.flags["tidal_decay"] = 1.0
                    self._add(t_new, "étoile", f"Les marées de l'étoile géante freinent la planète : son orbite "
                                               f"se rétrécit ({self.a_au:.2f} UA).", 2,
                              throttle_key="tide", throttle_myr=200.0)
            if R_star_au >= self.a_au * (1.0 - self.ecc):
                self.fate = (f"{self.planet_name} est engloutie par son étoile devenue géante rouge "
                             f"(rayon {R_star_au:.2f} UA) : elle plonge dans l'enveloppe stellaire, freinée, "
                             f"et se vaporise en quelques milliers d'années.")
                self._add(t_new, "fin", self.fate, 1)
                t = t_new
                self.destroyed = True
                self._record(t, s, None, None, None, None, None, liquid_frac, has_ocean, 0.0, 0.0)
                break
            S = s.luminosity * L_SUN / (4 * np.pi * (self.a_au * AU) ** 2)
            xuv = s.xuv_fraction * S
            T_eq = (S * 0.7 / (4 * SIGMA_SB)) ** 0.25
            # rotation : marées de la lune (ralentissement) et de l'étoile (verrouillage)
            P_orb_h = 365.25 * 24.0 * self.a_au ** 1.5 / np.sqrt(max(s.mass, 1e-3))
            if self.moon > 0:
                P = self.rotation_h
                P = (P ** 2.5 + 1.0 * (self.moon / 0.0123) * dts) ** 0.4
                self.rotation_h = float(min(P, P_orb_h))
            t_lock = 1.0e4 * (self.a_au / 0.2) ** 6 * (self.M / M_EARTH) ** 0.5 / max(s.mass, 0.1) ** 2
            if age > t_lock and not self.flags.get("locked"):
                self.flags["locked"] = True
                self.rotation_h = P_orb_h
                self._add(t_new, "étoile", f"Verrouillage par effet de marée : {self.planet_name} présente "
                                           f"toujours la même face à son étoile.", 1)
            if self.flags.get("locked"):
                self.rotation_h = P_orb_h
            if self.moon < 0.005:
                # sans grosse lune, l'obliquité varie de façon chaotique
                self.obliquity = float(self.obliquity + rng.normal(0, 2.0) * np.sqrt(dts / 5.0)
                                       + 0.002 * dts * (30.0 - self.obliquity))
                self.obliquity = float(np.clip(abs(self.obliquity), 0.0, 90.0))
            self.ocean_circ.set_rotation(self.rotation_h)

            # --------------------------------------------------------------- intérieur
            cont_rel = self.tec.cont_volume() / EARTH_CONT_VOL
            # marées de l'étoile : chaleur dissipée dans le manteau (excentricité, rotation non synchrone) ;
            # l'excentricité s'amortit d'autant (mantle.tidal_heating)
            P_tide, de_dt = tidal_heating(s.mass * M_SUN, self.a_au * AU, self.ecc,
                                          2 * np.pi / (self.rotation_h * 3600.0), self.M, self.R,
                                          self.interior.viscosity(self.interior.T_m))
            self.ecc = float(max(self.ecc + de_dt * dts * MYR, 0.0))
            ist = self.interior.step(dts, t_new, T_surf, has_ocean, cont_rel, tidal_w=P_tide)
            if ist.tidal_tw > 1.0 and not self.flags.get("tidal_heat"):
                self.flags["tidal_heat"] = True
                self._add(t_new, "intérieur", f"Les marées de l'étoile chauffent l'intérieur de la planète : "
                                              f"{ist.tidal_tw:.0f} TW dissipés dans le manteau (excentricité "
                                              f"{self.ecc:.3f}).", 1)
            if T_surf > 1400.0:
                regime = "squishy"
            else:
                regime = ist.regime

            # -------------------------------------------------------------- tectonique
            core_rel = max(ist.q_core, 0.0) / EARTH_Q_CORE
            arc_melt = 1.0 if has_ocean else 0.25
            trep = self.tec.step(t_new, dts, ist.plate_speed_cm_yr, ist.ocean_crust_km, regime, core_rel, arc_melt)
            self._tectonic_events(t_new, trep)

            # ----------------------------------------------------------------- impacts
            stress = []
            # la vapeur d'un impact précédent rayonne et retombe en pluie pendant le pas
            if getattr(self, "steam", None) is not None and dt > 0:
                self.steam.advance(dt * MYR, absorbed_flux(S), self.atm.pressures()["CO2"] * 1e5)
                if self.steam.done:
                    self._end_steam(t_new)
            ocean_kg = self._ocean_liquid_kg(liquid_frac)
            # (un rattrapage ne tire pas d'impacts : le suivi pas à pas les a déjà tirés)
            imps = [] if catch_up else self.impacts.step(t_new - self.t_acc, dt, ocean_kg)
            for imp in imps:
                self.impacts.apply_crater(self.tec, imp)
                self.water += imp.water_delivered_kg
                if imp.diameter_km >= 40.0 or imp.kill_fraction > 0.2 or imp.ocean_vaporized > 0.05:
                    self._flash_t = t_new
                if imp.disruptive:
                    self.fate = (f"Un impacteur de {imp.diameter_km:.0f} km pulvérise {self.planet_name} : "
                                 f"l'énergie dépasse l'énergie de liaison gravitationnelle de la planète.")
                    self._add(t_new, "fin", self.fate, 1)
                    self.destroyed = True
                    break
                if imp.diameter_km >= 40.0:
                    kind = "Une comète" if imp.comet else "Un astéroïde"
                    extra = ""
                    if imp.ocean_vaporized > 0.05 and has_ocean:
                        extra = f" ; {imp.ocean_vaporized*100:.0f} % de l'océan est vaporisé"
                    self._add(t_new, "impact", f"{kind} de {imp.diameter_km:.0f} km percute la planète "
                                               f"(cratère de {imp.crater_km:.0f} km, {imp.energy:.1e} J){extra}.",
                              1 if imp.diameter_km > 150 else
                              (2 if imp.diameter_km >= 80 or imp.kill_fraction > 0.2
                               or imp.ocean_vaporized > 0.05 else 3))
                if imp.kill_fraction > 0.05:
                    recent["impact"] = t_new
                    stress.append("impact d'astéroïde")
                    if (self.bio is not None and self.bio.alive and start_cause is None
                            and t_new - self._last_impact_episode > IMPACT_EPISODE_GAP_MYR):
                        pending_impact = imp
                    if self.bio is not None and self.bio.alive:
                        if imp.ocean_vaporized > 0.9 and has_ocean:
                            self.bio.sterilize(t_new)
                            self._add(t_new, "extinction", "L'impact fait bouillir les océans : la surface est "
                                                           "stérilisée.", 1)
                        else:
                            n = self.bio.catastrophe(t_new, imp.kill_fraction)
                            if n > 0:
                                self._add(t_new, "extinction", f"Hiver d'impact (bolide de {imp.diameter_km:.0f} km) : "
                                                               f"{self.bio.last_kill*100:.0f} % de la biomasse périt, "
                                                               f"{n} espèce(s) disparaissent.", 2 if n >= 5 else 3)
                if imp.ocean_vaporized > 0.9:
                    self.prebio.reactors = []
                if has_ocean and imp.ocean_vaporized > 0.0:
                    self._impact_steam(t_new, imp, ocean_kg, S)
                    ocean_kg = self._ocean_liquid_kg(liquid_frac)
            if self.destroyed:
                t = t_new
                break
            if pending_impact is not None and self.bio is not None and self.bio.last_kill >= 0.5:
                start_cause = f"impact d'un bolide de {pending_impact.diameter_km:.0f} km"
                self._last_impact_episode = t_new

            # ------------------------------------------------------------ niveau marin
            elevation = self.tec.elevation(t_new)
            V_liq = self._ocean_liquid_kg(liquid_frac) / RHO_SEAWATER       # sans la vapeur d'un impact
            ice_vol = 0.0
            if cl is not None:
                ice_vol = float((cl.snow * (~ocean_mask) * self.area2d).sum() * 1500.0)
                ice_vol = min(ice_vol, 0.5 * V_liq)
            if V_liq > 1e9:
                sea = solve_sea_level(elevation, self.area2d, V_liq, ice_vol)
                ocean_mask = elevation < sea
            else:
                sea = float(elevation.min()) - 1.0
                ocean_mask = np.zeros(g.shape, dtype=bool)
            land = ~ocean_mask
            ocean_area = float(self.area2d[ocean_mask].sum())

            # -------------------------------------------------------------- volcanisme
            crust_age = (t_new - self.tec.birth).reshape(g.shape)
            vrep = self.volc.compute(dts, trep, self.interior, elevation, sea, ocean_mask, self.atm.carb_sea,
                                     ocean_area, crust_age.ravel(), self.delta_iw)
            regas = vrep.regassing_kg_myr * min(1.0, self.water / EARTH_OCEAN_MASS)
            dW = (vrep.h2o_mantle_kg_myr - regas) * dts
            dW = float(np.clip(dW, -0.5 * self.water, 0.5 * self.interior.water_mantle))
            self.water += dW
            self.interior.water_mantle -= dW
            c_out = max(vrep.co2_mol_myr - 0.5 * vrep.carbonate_subducted_mol_myr, 0.0) * dts
            Mm = self.interior.Mm
            # carbonates subduits depuis le pas précédent (et pendant les épisodes) : rendus au manteau
            c_out -= self._c_mantle_pending
            self._c_mantle_pending = 0.0
            self.interior.carbon_mantle_frac = float(max(self.interior.carbon_mantle_frac - c_out * 0.012 / Mm, 1e-7))
            if regime == "mobile":
                self.delta_iw = float(min(self.delta_iw + 2e-4 * dts, 4.5))
            for c, v, sub in vrep.lip_events:
                recent["lip"] = t_new
                stress.append("éruptions de trapps")
                la, lo = g.LAT.ravel()[c], g.LON.ravel()[c]
                where = "sous la mer" if sub else "sur les terres"
                self._add(t_new, "volcanisme", f"Grande province magmatique {where} ({np.degrees(la):.0f}°, "
                                               f"{np.degrees(lo):.0f}°) : {v/1e9:.1e} km³ de lave en quelques "
                                               f"millions d'années, avec d'énormes émissions de CO2.",
                          2 if v > 3.0e15 else 3, throttle_key="lip" if v <= 3.0e15 else None, throttle_myr=100.0)

            # ------------------------------------------------------------------ climat
            pr = self.atm.pressures()
            p_dry = max(sum(pr.values()), 1e-6)
            p_w_max = self.water * self.g / self.A / 1e5
            ocean_frac = g.fraction(ocean_mask)
            # humidité disponible : océans de surface, ou eau passée en vapeur (serre emballée)
            water_factor = (max(float(np.clip(ocean_frac / 0.15, 0.03, 1.0)), 1.0 - liquid_frac)
                            if p_w_max > 1e-4 else 0.0)
            if step % max(cfg.currents_every, 1) == 0 or cl is None:
                dist_ocean = g.distance_to(ocean_mask, self.R, max_iter=12) if ocean_mask.any() else \
                    np.full(g.shape, 5e6)
            veg = bio_fluxes.get("vegetation") if bio_fluxes else None
            currents = (ocs.u, ocs.v) if (ocs is not None and ocean_mask.any()) else None
            # eau passée presque entièrement en vapeur : l'air est humide partout, même sans mer
            humid_everywhere = p_w_max > 1.0 and liquid_frac < 0.5
            # Vapeur d'impact : la surface est la sienne (chaude, fond des mers à sec). Une vapeur née à la fin de ce
            # pas n'agit que sur l'état d'arrivée (image, niveau de la mer) : pendant le pas, il n'y en avait pas.
            steam_now = getattr(self, "steam", None)
            fresh_steam = steam_now is not None and abs(steam_now.t_start - t_new) < 1e-12
            if catch_up:
                pass                # rattrapage : le climat est celui, transitoire, que le suivi a laissé
            elif steam_now is not None and not fresh_steam and cl is not None:
                cl = self._steam_climate(cl)
            else:
                cl = self.climate.solve(S=S, obliquity=self.obliquity, ecc=self.ecc, rotation_period_h=self.rotation_h,
                                        elevation=elevation, sea_level=sea, ocean=ocean_mask,
                                        vegetation=veg if veg is not None else np.zeros(g.shape),
                                        p_co2=pr["CO2"], p_ch4=pr["CH4"], p_total=p_dry, p_w_max=p_w_max,
                                        water_factor=water_factor, currents=currents,
                                        dist_ocean=np.zeros(g.shape) if humid_everywhere else dist_ocean,
                                        max_iter=cfg.climate_iterations)
            cl_step = cl                        # climat qu'ont connu, pendant le pas, l'atmosphère, la chimie et la vie
            if fresh_steam and not catch_up:
                cl = self._steam_climate(cl)
            liquid_frac = cl.liquid_fraction if p_w_max > 0 else 0.0
            T_surf = cl.T_mean
            had_ocean = has_ocean
            # Sous une banquise globale, la chaleur interne limite l'épaisseur de la glace
            # (h = k ΔT / q) : l'océan ne gèle jusqu'au fond que s'il est peu profond.
            frozen_solid = False
            if cl.ice_fraction > 0.999 and ocean_area > 0:
                h_ice = 2.2 * max(273.0 - cl.T_mean, 0.0) / max(ist.q_surface, 0.005)
                frozen_solid = h_ice > 0.9 * V_liq / ocean_area
            has_ocean = bool(ocean_mask.any() and liquid_frac > 0.02 and self.water > 1e-5 * EARTH_OCEAN_MASS
                             and cl.T_mean < 640.0 and not frozen_solid)

            # ------------------------------------------------------- courants marins
            if has_ocean and (step % max(cfg.currents_every, 1) == 0 or ocs is None):
                ocs = self.ocean_circ.solve(ocean_mask, cl.hadley_deg, p_dry)
            elif not has_ocean:
                ocs = None

            # ------------------------------------------------------------ atmosphère
            spreading_rel = trep.new_crust_area / max(dts, 1e-9) / EARTH_NEW_CRUST_AREA
            relief = np.clip(elevation - sea, 0.0, None)
            if not catch_up:        # rattrapage : l'atmosphère a déjà été suivie pas à pas
                ocean_step = had_ocean if fresh_steam else has_ocean
                V_step = self.water * liquid_frac / RHO_SEAWATER if fresh_steam else V_liq
                arep = self.atm.step(dt, volc=vrep, climate=cl_step, land_mask=land, cell_area=self.area2d,
                                     relief=relief, ocean_volume=V_step if ocean_step else 0.0, liquid_water=ocean_step,
                                     spreading_rel=spreading_rel, bio=bio_fluxes or {}, xuv_flux=xuv,
                                     field_strength=ist.field_strength, T_eq=T_eq, regime=regime)
                self._c_mantle_pending += arep.carbon_to_mantle
                self.water = max(self.water - arep.water_lost_kg, 0.0)
                if getattr(self, "steam", None) is not None and not fresh_steam:
                    self.steam.W = max(self.steam.W - arep.water_lost_kg, 0.0)
                if T_eq > 700.0:
                    self.water *= float(np.exp(-dt / (10.0 * (1000.0 / T_eq) ** 6)))

            # ------------------------------------------------------- chimie prébiotique
            reductant = float(np.clip(0.2 + 0.3 * np.sqrt(arep.p_h2 / 1e-4) + 0.2 * np.sqrt(arep.p_ch4 / 1e-4)
                                      + 0.2 * max(0.0, 3.0 - self.delta_iw), 0.0, 2.0))
            if arep.f_o2 > 1e-4:
                reductant *= 0.1
            coast_oc = ocean_mask & g.dilate(land, 1)
            coast_all = coast_oc | (land & g.dilate(ocean_mask, 1))
            life_exists = self.bio is not None and (self.bio.alive or self.bio.refuge is not None)
            if not catch_up and not life_exists and has_ocean and (self.bio is None or self.bio.extinct_time is None
                                                                   or t_new - self.bio.extinct_time > 0):
                subaerial = sorted({v.cell for v in vrep.volcanoes if not v.submarine})
                ev, notes = self.prebio.step(t_new, dt, vents=vrep.vents, ocean=ocean_mask, land=land, T=cl_step.T,
                                             precip=cl_step.precip, volcano_cells_subaerial=subaerial, coast=coast_all,
                                             reductant=reductant, f_o2=arep.f_o2, uv=arep.uv_surface,
                                             liquid_water=has_ocean)
                for n in notes:
                    self._add(t_new, "chimie", n, 2)
                if ev is not None:
                    self._abiogenesis(t_new, ev, cl, ocean_mask, vrep, ocs, coast_oc, arep, reductant)
                    if self.bio.alive:
                        start_cause = "apparition de la vie"

            # ---------------------------------------------------------------- biosphère
            brep = None
            # pendant la phase de vapeur, la vie de surface est suspendue (stérilisée, elle n'est pas recolonisée)
            steam_block = getattr(self, "steam", None) is not None and not fresh_steam
            if catch_up:
                pass                # la vie a déjà été suivie pas à pas
            elif steam_block:
                bio_fluxes = self._relax_fluxes(bio_fluxes, {}, dt)
            elif (self.bio is not None and (self.bio.alive or self.bio.refuge is not None)
                    and start_cause != "apparition de la vie"):
                hint = list(dict.fromkeys(stress))
                if self.flags.get("snowball"):
                    hint.append("glaciation globale")
                if recent.get("goe") is not None and t_new - recent["goe"] < 150.0:
                    hint.append("crise de l'oxygène")
                if T_prev_mean is not None and abs(cl.T_mean - T_prev_mean) > 8.0:
                    hint.append("changement climatique brutal")
                if cl.T_mean > 330.0:
                    hint.append("chaleur extrême")
                env = self._bio_env(cl_step, ocean_mask if has_ocean else np.zeros(g.shape, bool), vrep, ocs,
                                    coast_oc, arep, reductant)
                # régime stable : écologie à l'équilibre, mutations fixées à leur taux théorique
                brep = self.bio.step_stable(t_new, dt * 1e6, env, self.area2d.ravel(),
                                            stress_hint=", ".join(hint[:2]))
                for cat, msg in brep.events:
                    self._add(t_new, cat, msg, 1 if cat in ("évolution", "extinction") else 2)
                    if start_cause is None and cat == "évolution":
                        start_cause = "innovation : " + msg.split(" :")[0].lower()
                    elif start_cause is None and msg.startswith("Extinction de masse"):
                        start_cause = "extinction de masse"
                bio_fluxes = self._relax_fluxes(bio_fluxes, brep.fluxes if brep.alive else {}, dt)
                if not self.bio.alive and self.bio.refuge is None and not self.flags.get("life_dead"):
                    self.flags["life_dead"] = True
                    self._add(t_new, "extinction", "Plus aucun être vivant ne subsiste sur la planète.", 1)
            else:
                bio_fluxes = self._relax_fluxes(bio_fluxes, {}, dt)

            # ------------------------------------------------------------- chronique
            self._state_events(t_new, s, ist, cl, arep, ocean_mask, has_ocean, had_ocean, liquid_frac, recent,
                               regime, T_eq)
            if self.bio is not None and self.bio.alive and start_cause is None:
                if recent.get("goe") == t_new:
                    start_cause = "oxygénation de l'atmosphère"
                elif (T_prev_mean is not None and abs(cl.T_mean - T_prev_mean) > 5.0
                      and t_new - self._last_episode_end > 20.0):
                    start_cause = "changement climatique brutal"
            T_prev_mean = cl.T_mean
            if catch_up:
                start_cause = None  # le suivi continue : il couvre déjà tout ce qui arrive

            # ----------------------------------------------------------------- bilan
            t = t_new
            step += 1
            if not catch_up:
                self.clock.append((t, dt * 1e6, "A" if (self.bio is not None and self.bio.alive) else "G"))
            self._record(t, s, ist, cl, arep, vrep, brep, liquid_frac, has_ocean, sea, ocean_frac, trep=trep,
                         ocs=ocs, S=S, regime=regime)
            if t >= next_snap:
                self._snapshot(t, elevation, sea, ocean_mask, cl, ocs, vrep)
                next_snap = t + cfg.snapshot_every_myr
            self._film_frame(t, elevation, sea, ocean_mask, cl)
            if self.log is not None and (time.time() - last_print > 5.0):
                last_print = time.time()
                life = ""
                if self.bio is not None and brep is not None and brep.alive:
                    life = f", vie : {brep.n_species} espèces"
                self._say(f"  … {format_time(t):>9} | T = {cl.T_mean-273.15:6.1f} °C | océans "
                          f"{ocean_frac*100:4.0f} % | CO2 {pr['CO2']:.2e} bar | O2 {arep.p_o2:.1e} bar{life}")

            # ---------------------------------------- perturbation : le temps ralentit
            # état géologique gelé d'un épisode ou d'une tranche de suivi au ralenti
            h = dict(t=t, S=S, xuv=xuv, T_eq=T_eq, ist=ist, regime=regime, elevation=elevation,
                     sea=sea, ocean_mask=ocean_mask, land=land, V_liq=V_liq, vrep=vrep, cl=cl,
                     ocs=ocs, arep=arep, reductant=reductant, coast_oc=coast_oc,
                     dist_ocean=np.zeros(g.shape) if humid_everywhere else dist_ocean,
                     p_w_max=p_w_max, water_factor=water_factor, liquid_frac=liquid_frac,
                     spreading_rel=spreading_rel, bio_fluxes=bio_fluxes,
                     # l'impact qui déclenche l'épisode le précède immédiatement : son hiver est suivi (les autres
                     # impacts du pas sont tombés n'importe quand dans le pas, leur hiver de quelques années est fini)
                     impacts=[pending_impact] if (pending_impact is not None and start_cause is not None
                                                  and start_cause.startswith("impact")) else [])
            self._h_last = h
            if start_cause is not None and self.bio is not None and self.bio.alive and has_ocean:
                self._start_episode(h, start_cause)
            save()
            self._maybe_checkpoint(t)

            # ------------------------------------------------------- fin de l'histoire
            if s.phase == 5 and t > star.t_wd + 300.0:
                self.fate = (f"{self.planet_name} a survécu à la mort de son étoile : planète gelée et stérile en "
                             f"orbite à {self.a_au:.2f} UA d'une naine blanche qui s'éteint lentement. "
                             f"Dans des milliards d'années, une étoile de passage ou la désintégration lente "
                             f"de l'orbite achèveront son histoire.")
                self._add(t, "fin", self.fate, 1)
                break

        if old_handler is not None:
            signal.signal(signal.SIGINT, old_handler)
        save()
        if not self._paused:
            self._finished = True
            try:
                self._snapshot(t, elevation, sea, ocean_mask, cl, ocs, vrep, label="final")
                self._film_frame(t, elevation, sea, ocean_mask, cl, force=True)
            except (NameError, UnboundLocalError, AttributeError, TypeError):
                pass
        return self._result(t, wall0)

    # ============================================================ points de reprise
    def dump(self, path, compress=False):
        """Écrit l'état complet de la simulation (pickle, compressé par gzip si ``compress``), de façon atomique
        (fichier temporaire puis renommage) ; ``Simulation.run()`` sur l'objet relu par ``load_state`` reprend
        exactement là où il en était. La demande de suivi au ralenti de la lecture n'est pas enregistrée : une
        simulation relue suit le pas de sa configuration (et la simulation en direct la redemande à chaque pas)."""
        log, clog = self.log, self.chron.log
        hook = self.__dict__.pop("on_step", None)
        watch = self.__dict__.get("watch_yr")
        self.log = None
        self.chron.log = None
        self.watch_yr = None
        try:
            tmp = path + ".tmp"
            with (gzip.open(tmp, "wb", compresslevel=1) if compress else open(tmp, "wb")) as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        finally:
            self.log, self.chron.log = log, clog
            self.watch_yr = watch
            if hook is not None:
                self.on_step = hook

    def snapshot(self) -> bytes:
        """État complet en mémoire, sans les images du film : la simulation en direct y revient quand la lecture
        ralentit nettement (``direct.py``) ; ``pickle.loads`` en refait une simulation qui reprend à cet instant."""
        log, clog = self.log, self.chron.log
        hook = self.__dict__.pop("on_step", None)
        film = self.__dict__.pop("film", None)
        self.log = None
        self.chron.log = None
        try:
            return pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            self.log, self.chron.log = log, clog
            if film is not None:
                self.film = film
            if hook is not None:
                self.on_step = hook

    def _maybe_checkpoint(self, t):
        """Point de reprise tous les ``checkpoint_every_myr`` Ma (dossier ``reprises/`` de la sortie) : la
        visionneuse y repart pour recalculer un passage avec un pas plus fin sans refaire toute l'histoire."""
        every = float(getattr(self.cfg, "checkpoint_every_myr", 0.0) or 0.0)
        out = getattr(self.cfg, "output_dir", None)
        if every <= 0 or not out or self.episode is not None:
            return
        last = getattr(self, "_last_checkpoint", None)
        if last is not None and t < last + every - 1e-9:
            return
        self._last_checkpoint = t
        d = os.path.join(out, "reprises")
        os.makedirs(d, exist_ok=True)
        # sans les images du film déjà faites (elles sont dans film.npz) : le point de reprise reste léger
        film, self.film = getattr(self, "film", []), []
        try:
            self.dump(os.path.join(d, f"t{t:011.4f}.pkl.gz"), compress=True)
        finally:
            self.film = film

    # ============================================================ horloge adaptative
    def _start_episode(self, h, cause):
        idx = len(self.episodes) + 1
        self.episode = Episode(self, h, idx, cause)
        n_ind = float(self.bio.individuals(self.area2d.ravel()).sum()) if self.bio is not None else 0.0
        rythm = "jour après jour" if n_ind < N_INDIVIDUAL_REGIME else "mois après mois"
        self._add(h["t"], "horloge", f"Le temps ralentit (épisode {idx}, {cause}) : la planète est suivie "
                                     f"{rythm}.", 2)

    def _end_episode(self, ep):
        self.episode = None
        # la géologie rattrapera la durée de l'épisode au prochain pas géologique
        self._geo_owed_myr = float(getattr(self, "_geo_owed_myr", 0.0)) + ep.year * 1e-6
        sm = ep.summary
        if ep.watch and ep.segment_end and not self.destroyed:
            # fin d'une tranche de suivi au ralenti : le suivi continue après le rattrapage géologique
            self._watch_carry = dict(summary=sm, years=ep.year0 + ep.year, aerosol=ep.aerosol)
            return
        self.episodes.append(sm)
        self._last_episode_end = ep.t_myr
        if ep.watch:
            self._add(ep.t_myr, "horloge", f"Fin du suivi au ralenti après {sm.years:.1f} ans ({sm.end_reason}) : "
                                           f"{sm.steps} pas, de {format_step(sm.dt_min)} à {format_step(sm.dt_max)}.", 3)
            return
        self._add(ep.t_myr, "horloge", f"Fin de l'épisode {sm.index} après {sm.years:.1f} ans ({sm.end_reason}) : "
                                       f"{sm.steps} pas, de {format_step(sm.dt_min)} à {format_step(sm.dt_max)}. "
                                       f"Le temps accélère de nouveau.", 2)

    # ============================================================ vapeur d'impact
    def _ocean_liquid_kg(self, liquid_frac):
        """Eau liquide en surface [kg] : l'eau de surface, moins la vapeur du climat et celle d'un impact."""
        st = getattr(self, "steam", None)
        return max(self.water * float(liquid_frac) - (st.W if st is not None else 0.0), 0.0)

    def _impact_steam(self, t, imp, ocean_kg, S):
        """Un impact vaporise une part de l'océan : au-delà de ~1 bar, une atmosphère de vapeur se forme
        (``vapeur.py``) ; l'énergie de l'impact au-delà de celle qui a vaporisé l'eau la chauffe. Une vapeur qui
        n'émet pas assez pour se condenser seule (quelques bar) reste à l'équilibre avec le climat ordinaire : pas
        de phase de vapeur à part."""
        W = float(imp.ocean_vaporized) * float(ocean_kg)
        if W * self.g / self.A < MIN_STEAM_PA:
            return
        excess = 0.0
        if imp.ocean_vaporized >= 0.999:
            excess = max(0.3 * imp.energy - max(ocean_kg, 1.0) * (L_VAP + CP_WATER * 80.0), 0.0)
        new = getattr(self, "steam", None) is None
        if new:
            trial = ImpactSteam(0.0, 0.0, self.A, self.g, t)
            trial.add(W, excess)
            if not trial.condensable(absorbed_flux(S), self.atm.pressures()["CO2"] * 1e5):
                return
            self.steam = ImpactSteam(0.0, 0.0, self.A, self.g, t)
            # état du modèle de climat juste avant l'impact : il le reprendra à la fin de la pluie (sans cela, le
            # climat calculé sur un fond de mer à sec, froid, ferait basculer la planète dans la glace au retour
            # de l'océan, qui revient chaud)
            c = self.climate
            self.steam.climate_before = (None if c.T0 is None else c.T0.copy(),
                                         None if getattr(c, "T_run", None) is None else c.T_run.copy())
        self.steam.add(W, excess)
        # Vaporiser la zone éclairée de l'océan (~200 m d'eau) stérilise sa surface (Sleep et al. 1989) : seule une
        # lignée des profondeurs peut survivre et recoloniser (Biosphere.sterilize). En dessous, la vie des eaux plus
        # profondes survit ; elle est suspendue pendant la phase de vapeur (le modèle n'a pas de profondeur).
        bio = self.bio
        if self.steam.sterilizing and bio is not None and bio.B.shape[0] > 0:
            bio.sterilize(t)
            self._add(t, "extinction", "La vapeur de l'impact ébouillante la surface des océans : seule la vie des "
                                       "profondeurs peut survivre." if bio.refuge is not None else
                      "La vapeur de l'impact ébouillante la surface des océans : aucune lignée ne survit.", 1)
        if new:
            frac = imp.ocean_vaporized * 100.0
            dry = "le fond des océans est à sec" if imp.ocean_vaporized >= 0.999 else \
                (f"{frac:.0f} % de l'océan est parti en vapeur" if frac >= 1.0 else
                 f"{frac:.1f} % de l'océan est parti en vapeur".replace(".", ","))
            self._add(t, "océan", f"Une atmosphère de vapeur de {self.steam.p_bar:.0f} bar enveloppe la planète : "
                                  f"{dry}, la surface est à {self.steam.T - 273.15:.0f} °C. La vapeur rayonne "
                                  f"vers l'espace et retombera en pluie.", 1 if self.steam.p_bar > 10 else 2)

    def _end_steam(self, t):
        st = self.steam
        self.steam = None
        before = getattr(st, "climate_before", None)
        if before is not None and before[0] is not None:
            self.climate.T0 = before[0].copy()
            self.climate.T_run = None if before[1] is None else before[1].copy()
        years = st.elapsed_s / YEAR
        dur = f"{years:,.0f} ans".replace(",", " ") if years >= 1.0 else f"{years * 12:.0f} mois"
        self._add(t, "océan", f"La vapeur de l'impact s'est condensée : après {dur}, l'océan est revenu.", 2)

    def _steam_climate(self, cl):
        """Climat pendant la phase de vapeur : surface à la température de la vapeur, ni glace ni neige ; il pleut
        tant que la vapeur se condense. Le reste (insolation, circulation) est celui du dernier climat calculé, et
        l'état du modèle de climat n'est pas touché : à la fin de la phase, il reprend là où il en était."""
        st = self.steam
        g = self.grid
        T = np.full(g.shape, float(st.T))
        zeros = np.zeros(g.shape)
        rain = getattr(st, "rain_kg_s", 0.0) * YEAR / (self.A * 1000.0) if st.raining else 0.0     # m/an
        return dataclasses.replace(cl, T0=T, T=T.copy(), T_summer=T.copy(), T_winter=T.copy(), sea_ice=zeros,
                                   snow=zeros.copy(), precip=np.full(g.shape, max(rain, 1e-6)),
                                   T_mean=float(st.T), p_vapor=float(st.p_bar), runaway=False, ice_fraction=0.0)

    # ============================================================ suivi au ralenti
    def _start_watch(self, h):
        """La lecture demande des pas plus courts que le plus court pas géologique : la planète est suivie par le
        moteur des épisodes (climat transitoire), par tranches de géologie gelée (``realtime.WATCH_SEGMENT_YR``)."""
        carry = getattr(self, "_watch_carry", None)
        self._watch_carry = None
        if carry is not None:
            self.episode = Episode(self, h, carry["summary"].index, carry["summary"].cause, watch=True, carry=carry)
            return
        idx = len(self.episodes) + 1
        self.episode = Episode(self, h, idx, WATCH_CAUSE, watch=True)
        self._add(h["t"], "horloge", f"Suivi au ralenti (épisode {idx}) : la lecture demande des pas de moins de "
                                     f"1 000 ans ; le climat est suivi en régime transitoire.", 3)

    def _finish_watch(self, t):
        """La lecture a accéléré entre deux tranches de suivi : le suivi se termine."""
        carry = self._watch_carry
        self._watch_carry = None
        sm = carry["summary"]
        sm.years = carry["years"]
        sm.end_reason = "la lecture accélère"
        self.episodes.append(sm)
        self._last_episode_end = t
        self._add(t, "horloge", f"Fin du suivi au ralenti après {sm.years:.1f} ans ({sm.end_reason}) : "
                                f"{sm.steps} pas, de {format_step(sm.dt_min)} à {format_step(sm.dt_max)}.", 3)

    def _episode_summaries(self):
        """Tous les épisodes, y compris celui en cours et un suivi au ralenti entre deux tranches."""
        out = list(self.episodes)
        carry = getattr(self, "_watch_carry", None)
        if carry is not None:
            out.append(carry["summary"])
        if self.episode is not None:
            out.append(self.episode.summary)
        return out

    def _result(self, t, wall0):
        cfg = self.cfg
        star = self.star
        self._t_end = t
        self._runtime += time.time() - wall0
        runtime = self._runtime
        species = self.bio.phylogeny() if self.bio is not None else []
        genealogies = []
        if self.bio is not None:
            # les biographies de fin ne s'écrivent qu'à la vraie fin : une suspension ne doit rien changer à
            # l'état, pour qu'une simulation suspendue puis reprise suive exactement la même histoire
            if (self.bio.alive and self.bio.genomes and not self._paused
                    and not getattr(self, "_final_bio_done", False)):
                self.bio.final_biographies(t)
                self._final_bio_done = True
            genealogies = self._genealogies()
        summary = self._summary(t, runtime)
        self._say(f"=== Fin : {format_time(t)} simulés en {runtime:.0f} s ===")
        return SimulationResult(config=cfg, planet_name=self.planet_name, star_description=star.describe(),
                                accretion=self.acc, bulk=self.bulk, chronicle=self.chron, history=self.hist,
                                snapshots=self.snapshots, species=species, fate=self.fate, end_time=t,
                                summary=summary, grid=self.grid, runtime_s=runtime,
                                transitions=dict(self.bio.transitions) if self.bio else {},
                                episodes=self._episode_summaries(),
                                fine=self.fine, clock=list(self.clock), paused=self._paused,
                                guild_names=list(self.bio.guild_names) if self.bio else [],
                                founding=list(getattr(self, "founding_stories", [])),
                                biographies=list(self.bio.biographies) if self.bio else [],
                                genealogies=genealogies,
                                bestiary=list(getattr(self.bio, "bestiary", [])) if self.bio else [],
                                film=list(getattr(self, "film", [])), birth_end=getattr(self, "t0", None),
                                lineages=self.bio.lineages if self.bio else None)

    def _genealogies(self, n=3):
        """Ascendance des organismes les plus complexes et du plus abondant (ou des dernières lignées)."""
        bio = self.bio
        book = bio.lineages
        if len(book) == 0:
            return []
        if bio.genomes:
            ph = bio.phenotypes()
            tot = (bio.B * bio.weights[None, :]).sum(axis=1)
            cand = list(np.argsort(-(ph["mass"] * (tot > 0.005 * tot.sum()))))[:n - 1] + [int(np.argmax(tot))]
            lids = []
            for i in cand:
                lid = bio.strain_lineage[int(i)]
                if lid not in lids:
                    lids.append(lid)
            labels = {bio.strain_lineage[int(i)]: bio.organization(ph, int(i)) for i in cand}
        else:
            ended = [(e if e is not None else -1.0, k) for k, e in enumerate(book.ended)]
            lids = [k for _, k in sorted(ended, reverse=True)[:1]]
            labels = {lids[0]: "dernière lignée"} if lids else {}
        out = []
        for lid in lids:
            sm = book.summary(lid)
            sp = bio.species.get(book.species[lid])
            sm["species"] = sp.name if sp else "?"
            sm["organization"] = labels.get(lid, "")
            sm["lid"] = lid
            out.append(sm)
        return out

    @staticmethod
    def _relax_fluxes(old, new, dt, tau=BIO_FLUX_TAU_MYR):
        """Flux biogéochimiques transmis à l'atmosphère, relaxés vers ceux de la biosphère.

        Les stocks de nutriments de l'océan et des sédiments répondent en quelques dizaines de Ma :
        sans ce délai, un monde proche du seuil d'oxygénation basculerait à chaque pas.
        """
        w = 1.0 - float(np.exp(-dt / tau))
        out = dict(new)
        for k in ("org_burial", "ch4_production", "ch4_o2_neutral", "h2_uptake"):
            a, b = (old or {}).get(k, 0.0), new.get(k, 0.0)
            v = a + w * (b - a)
            if v > 1e-12 * max(abs(a), 1.0) or k in new:
                out[k] = v
        return out

    # ============================================================ apparition de la vie
    def _bio_env(self, cl, ocean_mask, vrep, ocs, coast_oc, arep, reductant):
        T = np.where(ocean_mask, np.maximum(cl.T0, 271.5), cl.T).ravel()
        return BioEnv(T=T, ocean=ocean_mask.ravel(), land=(~ocean_mask).ravel(), sea_ice=cl.sea_ice.ravel(),
                      snow=cl.snow.ravel(), insolation=cl.insolation.ravel(), precip=cl.precip.ravel(),
                      vents=vrep.vents.ravel(),
                      upwelling=(ocs.upwelling.ravel() if ocs is not None else np.zeros(self.grid.size)),
                      coast=coast_oc.ravel().astype(float), f_o2=arep.f_o2, p_h2=arep.p_h2, uv=arep.uv_surface,
                      weathering_rel=arep.weathering_land / W_LAND_EARTH,
                      h2_supply=vrep.h2_mol_myr + vrep.co_mol_myr, reductant=reductant,
                      u=(ocs.u.ravel() if ocs is not None else None), v=(ocs.v.ravel() if ocs is not None else None),
                      p_co2=arep.p_co2, p_ch4=arep.p_ch4, so2_rel=vrep.so2_mol_myr / EARTH_SO2_MOL_MYR,
                      gravity=float(self.bulk.gravity))

    def _abiogenesis(self, t, ev, cl, ocean_mask, vrep, ocs, coast_oc, arep, reductant):
        if self.bio is None:
            self.bio = Biosphere(self.grid, self.rs["biosphere"], self.names, max_strains=self.cfg.max_strains,
                                 substep_myr=self.cfg.bio_substep_myr, mutants_per_myr=self.cfg.mutants_per_myr,
                                 mut_parents=self.cfg.mut_parents, mut_cells=self.cfg.mut_cells,
                                 stable_rounds=self.cfg.stable_rounds)
            self.bio.set_cell_area(self.area2d.ravel())
        env = self._bio_env(cl, ocean_mask, vrep, ocs, coast_oc, arep, reductant)
        sp = self.bio.seed(t, ev.cell, ev.kind, ev.T, ev.sequences, env, expression=ev.expression)
        la = np.degrees(self.grid.LAT.ravel()[ev.cell])
        lo = np.degrees(self.grid.LON.ravel()[ev.cell])
        # la première cellule, pour la vue rapprochée de la visionneuse : ce qu'elle a enfermé
        self.first_cell = {"t": float(t), "site": ev.kind, "T": float(ev.T), "reseau": int(ev.raf_size),
                           "expression": float(ev.expression), "vesicules": int(ev.n_vesicles), "espece": sp.name,
                           "lat": float(la), "lon": float(lo),
                           # [séquence, catalyseur de son réseau] : ses catalyseurs, puis ses polymères les plus nombreux
                           "molecules": [[q, True] for q in getattr(ev, "catalysts", [])[:10]]
                                        + [[q, False] for q in ev.sequences[:16] if q not in getattr(ev, "catalysts", [])]}
        seqs = ", ".join(ev.sequences[:3])
        again = " de nouveau" if self.flags.get("life_dead") else ""
        self.flags["life_dead"] = False
        self._add(t, "vie", f"APPARITION DE LA VIE{again} dans une {SITE_NAMES[ev.kind]} ({la:.0f}°, {lo:.0f}°, "
                            f"{ev.T-273.15:.0f} °C) : un réseau autocatalytique de {ev.raf_size} réactions "
                            f"(polymères {seqs}…) s'enferme dans une vésicule et se divise. Premier être vivant : "
                            f"{sp.name}.", 1)
        fs = self.bio.founding_story
        if fs:
            self.founding_stories = getattr(self, "founding_stories", []) + [fs]
            self._add(t, "vie", "Premières heures, cellule par cellule : " + fs["lines"][-1][1], 2)
        if not self.bio.alive:
            self.flags["life_dead"] = True
            self._add(t, "extinction", "La première population s'est éteinte avant de s'établir : la vie devra "
                                       "réapparaître par la chimie.", 2)
        self._snapshot_pending = True

    # ============================================================ événements d'état
    def _tectonic_events(self, t, trep):
        for m in trep.rifts:
            if m[0] == "suture":
                self._add(t, "tectonique", "Collision continentale : deux plaques se soudent et une chaîne de "
                                           "montagnes s'élève.", 3, throttle_key="suture", throttle_myr=60.0)
            elif m[0] == "rift" and len(m) >= 5 and m[3] > 0:
                self._add(t, "tectonique", "Un rift déchire une plaque continentale : un nouvel océan commence "
                                           "à s'ouvrir.", 3, throttle_key="rift", throttle_myr=60.0)

    def _state_events(self, t, s, ist, cl, arep, ocean_mask, has_ocean, had_ocean, liquid_frac, recent, regime,
                      T_eq):
        F = self.flags
        g = self.grid
        # régime tectonique, dynamo, graine
        if F.get("regime") != regime:
            if F.get("regime") is not None or regime == "mobile":
                self._add(t, "intérieur", f"Régime géodynamique : {REGIME_NAMES.get(regime, regime)}.",
                          1 if regime != "squishy" else 2, throttle_key="regime", throttle_myr=150.0)
            F["regime"] = regime
        if F.get("dynamo") != ist.dynamo:
            if ist.dynamo:
                self._add(t, "intérieur", "La convection du noyau de fer allume une dynamo : un champ magnétique "
                                          "protège l'atmosphère du vent stellaire.", 1 if F.get("dynamo") is None else 2,
                          throttle_key="dyn", throttle_myr=50.0)
            elif F.get("dynamo") is not None:
                self._add(t, "intérieur", "La dynamo s'éteint : la planète perd son champ magnétique ; le vent "
                                          "stellaire érode l'atmosphère.", 1, throttle_key="dyn", throttle_myr=50.0)
            F["dynamo"] = ist.dynamo
        if ist.inner_core_fraction > 0.01 and not F.get("inner_core"):
            F["inner_core"] = True
            self._add(t, "intérieur", "Le centre du noyau commence à cristalliser : naissance de la graine solide "
                                      "(la chaleur latente relance la dynamo).", 2)
        # océans
        if has_ocean and not F.get("ocean_ever"):
            F["ocean_ever"] = True
            self._add(t, "océan", f"Premiers océans : la vapeur d'eau se condense ; la mer couvre "
                                  f"{g.fraction(ocean_mask)*100:.0f} % de la surface (T = {cl.T_mean-273.15:.0f} °C).", 1)
        elif had_ocean and not has_ocean:
            if getattr(self, "steam", None) is not None:
                why = "un impact les a vaporisés"
            elif cl.T_mean > 400:
                why = "ils se sont évaporés (emballement de l'effet de serre)"
            elif self.water < 0.01 * self.water0:
                why = "l'eau a été perdue dans l'espace ou piégée dans le manteau"
            else:
                why = "ils ont gelé jusqu'au fond"
            self._add(t, "océan", f"Les océans disparaissent : {why}.", 1, throttle_key="oceanloss", throttle_myr=200)
        elif has_ocean and not had_ocean and F.get("ocean_ever"):
            self._add(t, "océan", "Les océans se reforment.", 1, throttle_key="oceanback", throttle_myr=200)
        if self.water < 1e-3 * self.water0 and F.get("ocean_ever") and not F.get("water_lost"):
            F["water_lost"] = True
            self._add(t, "atmosphère", "Il ne reste presque plus d'eau sur la planète : l'hydrogène s'est échappé "
                                       "dans l'espace.", 1)
        # climat
        if cl.ice_fraction > 0.85 and not F.get("snowball") and has_ocean:
            F["snowball"] = True
            F["snowball_t"] = t
            n_sb = F.get("n_snowball", 0) + 1
            F["n_snowball"] = n_sb
            # les cycles glaciation / dégel répétés (planète au bord externe de la zone habitable)
            # ne sont détaillés que pour les premiers et quand ils sont espacés
            recent_sb = t - F.get("snowball_end", -1e9) < 400.0
            imp = 1 if n_sb == 1 else (3 if recent_sb or n_sb > 6 else 2)
            nth = "" if n_sb == 1 else f" (n° {n_sb})"
            self._add(t, "climat", f"Glaciation globale (« boule de neige »){nth} : la glace couvre "
                                   f"{cl.ice_fraction*100:.0f} % de la planète (T = {cl.T_mean-273.15:.0f} °C).", imp)
            F["snowball_imp"] = imp
        elif F.get("snowball") and cl.ice_fraction < 0.5:
            F["snowball"] = False
            F["snowball_end"] = t
            dur = t - F.get("snowball_t", t)
            self._add(t, "climat", f"Fin de la glaciation globale après {dur:.0f} Ma : le CO2 volcanique accumulé "
                                   f"sous la glace provoque un dégel brutal.", F.get("snowball_imp", 1))
        if cl.runaway and cl.T_mean > 373.0 and not F.get("runaway") and F.get("ocean_ever"):
            F["runaway"] = True
            self._add(t, "climat", f"Emballement de l'effet de serre : la vapeur d'eau piège la chaleur, la "
                                   f"surface atteint {cl.T_mean-273.15:.0f} °C.", 1)
        elif F.get("runaway") and not cl.runaway and cl.T_mean < 340:
            F["runaway"] = False
        if cl.T_mean > 1400 and not F.get("molten"):
            F["molten"] = True
            self._add(t, "climat", f"La surface fond à nouveau : un océan de magma couvre la planète "
                                   f"(T = {cl.T_mean:.0f} K).", 1)
        hot = has_ocean and cl.T_mean > 333.0 and getattr(self, "steam", None) is None
        if hot and not F.get("hot_ocean"):
            F["hot_ocean"] = True
            # chaleur due au CO2 (jeune planète, volcanisme) ou à l'étoile qui brille davantage
            F["hot_by_co2"] = arep.p_co2 > 0.05
            if F["hot_by_co2"]:
                msg = f"Océan chaud sous une atmosphère épaisse de CO2 ({cl.T_mean-273.15:.0f} °C)."
            else:
                msg = (f"Océan chaud : l'étoile, devenue plus brillante, réchauffe la planète "
                       f"({cl.T_mean-273.15:.0f} °C).")
            self._add(t, "climat", msg, 2, throttle_key="hot", throttle_myr=500)
        elif F.get("hot_ocean") and 275.0 < cl.T_mean < 315.0:
            F["hot_ocean"] = False
            if F.get("hot_by_co2"):
                msg = (f"L'altération des roches a retiré le CO2 : le climat devient tempéré "
                       f"({cl.T_mean-273.15:.0f} °C).")
            else:
                msg = f"Le climat redevient tempéré ({cl.T_mean-273.15:.0f} °C)."
            self._add(t, "climat", msg, 2, throttle_key="temperate", throttle_myr=500)
        # atmosphère
        if arep.f_o2 > 1e-3 and not F.get("goe"):
            F["goe"] = True
            recent["goe"] = t
            alive = self.bio is not None and self.bio.alive
            # photosynthèse oxygénique active au pas précédent (la vie a pu succomber à ce pas)
            oxygenic = self.bio is not None and "photosynthèse oxygénique" in self.bio.transitions and arep.o2_source > arep.o2_abiotic
            # l'oxygène est biologique si la photosynthèse fournit l'essentiel de la source
            biotic = oxygenic and arep.o2_abiotic < 0.5 * arep.o2_source
            if not F.get("goe_ever"):
                F["goe_ever"] = True
                if biotic:
                    self._add(t, "atmosphère", f"GRANDE OXYDATION : l'oxygène produit par la vie dépasse les puits "
                                               f"volcaniques et s'accumule dans l'air ({arep.p_o2*1e3:.1f} mbar d'O2). "
                                               f"Le méthane s'effondre.", 1)
                else:
                    if oxygenic:
                        who = "bien plus vite que ne le produit la photosynthèse"
                    elif alive:
                        who = "la vie, qui ne pratique pas la photosynthèse oxygénique, n'y est pour rien"
                    elif self.bio is not None:
                        who = "alors que la vie a disparu"
                    else:
                        who = "sans aucune vie"
                    self._add(t, "atmosphère", f"Oxygène abiotique : la vapeur d'eau photolysée perd son hydrogène "
                                               f"dans l'espace et l'oxygène s'accumule ({arep.p_o2*1e3:.0f} mbar d'O2), "
                                               f"{who}.", 1)
            else:
                self._add(t, "atmosphère", f"L'oxygène s'accumule de nouveau dans l'air ({arep.p_o2*1e3:.1f} mbar).",
                          2, throttle_key="o2back", throttle_myr=500)
        elif F.get("goe") and arep.f_o2 < 1e-5:
            F["goe"] = False
            self._add(t, "atmosphère", "L'oxygène disparaît de l'atmosphère.", 2, throttle_key="o2loss",
                      throttle_myr=500)
        if arep.uv_surface < 0.3 and not F.get("ozone"):
            F["ozone"] = True
            self._add(t, "atmosphère", "Une couche d'ozone se forme : la surface est protégée des UV.", 2)
        if arep.stripped_bar > 0.01 and not F.get("stripping"):
            F["stripping"] = True
            self._add(t, "atmosphère", "Le vent stellaire arrache l'atmosphère (plus de bouclier magnétique ou "
                                       "étoile trop active).", 2)
        # continents et supercontinents
        land = ~ocean_mask
        cont_frac = g.fraction(self.tec.cont.reshape(g.shape))
        if cont_frac > 0.02 and not F.get("continents"):
            F["continents"] = True
            self._add(t, "tectonique", "Les premiers continents (croûte granitique légère) émergent au-dessus "
                                       "des arcs volcaniques.", 1)
        land_frac = g.fraction(land)
        if has_ocean and 0.05 < land_frac < 0.8 and int(t) % 5 == 0:
            labels, sizes = g.label_components(land)
            if len(sizes) > 0:
                areas = np.bincount(labels.ravel()[labels.ravel() >= 0], weights=g.weights.ravel()[labels.ravel() >= 0])
                big = areas.max() / max(areas.sum(), 1e-12)
                if big > 0.75 and not F.get("superc"):
                    F["superc"] = True
                    self.supercontinent_name = self.names.landmass()
                    self._add(t, "tectonique", f"Formation du supercontinent {self.supercontinent_name} : "
                                               f"{big*100:.0f} % des terres émergées sont réunies.", 1)
                elif big < 0.5 and F.get("superc"):
                    F["superc"] = False
                    self._add(t, "tectonique", f"Le supercontinent {self.supercontinent_name} se disloque.", 1)

    # ============================================================ séries temporelles
    def _record(self, t, s, ist, cl, arep, vrep, brep, liquid_frac, has_ocean, sea, ocean_frac, trep=None,
                ocs=None, S=None, regime=None):
        g = self.grid
        rec = dict(t=t, age=t - self.t0, L_star=s.luminosity, R_star=s.radius, M_star=s.mass, phase=s.phase,
                   a_au=self.a_au, insolation=S if S is not None else np.nan, rotation_h=self.rotation_h,
                   obliquity=self.obliquity, water_oceans=self.water / EARTH_OCEAN_MASS,
                   ocean_frac=ocean_frac, has_ocean=float(has_ocean))
        if ist is not None:
            rec.update(T_mantle=ist.T_mantle, T_core=ist.T_core, q_surface=ist.q_surface * 1e3,
                       plate_speed=ist.plate_speed_cm_yr, dynamo=float(ist.dynamo), field=ist.field_strength,
                       inner_core=ist.inner_core_fraction, radiogenic_tw=ist.radiogenic_tw,
                       tidal_tw=ist.tidal_tw, eccentricity=self.ecc,
                       regime={"squishy": 0, "mobile": 1, "stagnant": 2}.get(regime or ist.regime, 1),
                       mantle_water_oceans=self.interior.water_mantle / EARTH_OCEAN_MASS)
        if cl is not None:
            rec.update(T_mean=cl.T_mean, T_min=float(cl.T.min()), T_max=float(cl.T.max()),
                       ice_frac=cl.ice_fraction, albedo=cl.albedo_mean, p_vapor=cl.p_vapor,
                       precip_mean=g.mean(cl.precip), hadley=cl.hadley_deg)
        if arep is not None:
            rec.update(p_co2=arep.p_co2, p_o2=arep.p_o2, p_ch4=arep.p_ch4, p_h2=arep.p_h2, p_n2=arep.p_n2,
                       p_dry=arep.p_dry, f_o2=arep.f_o2, weathering=arep.weathering_land + arep.weathering_sea,
                       volcanic_co2=arep.volcanic_co2, uv=arep.uv_surface, carb_cont=self.atm.carb_cont,
                       carb_sea=self.atm.carb_sea, org_buried=self.atm.org_buried)
        if vrep is not None:
            rec.update(magma_rate=vrep.magma_km3_yr, h2o_outgas=vrep.h2o_kg_myr)
        if trep is not None:
            rec.update(n_plates=trep.n_plates, cont_frac=g.fraction(self.tec.cont.reshape(g.shape)),
                       sea_level=sea, land_frac=1.0 - ocean_frac)
        if ocs is not None:
            rec.update(gyre_sv=ocs.gyre_sv, current_max=ocs.max_speed)
        if brep is not None and brep.alive:
            gb = brep.guild_biomass
            rec.update(biomass=brep.total_biomass, n_species=brep.n_species, n_strains=brep.n_strains,
                       productivity=brep.productivity_rel, oxygenic=brep.oxygenic_rel, land_cover=brep.land_cover,
                       extinctions=brep.extinctions, originations=brep.originations,
                       mutants_tried=brep.mutants_tried, mutants_established=brep.mutants_established,
                       **{f"guild_{i}": gb.get(name, 0.0) for i, name in enumerate(self.bio.guild_names)})
            for k in ("T_opt", "size", "hetero", "n_genes", "oxygenic", "mutrate", "phago", "n_cells", "max_mass",
                      "max_cells", "predators"):
                rec[f"trait_{k}"] = brep.mean_traits.get(k, np.nan)
        self.hist.record(**rec)

    def _snapshot(self, t, elevation, sea, ocean_mask, cl, ocs, vrep, label=""):
        if cl is None:
            return
        g = self.grid
        bio = self.bio
        snap = Snapshot(
            time=float(t), elevation=elevation.astype(np.float32), sea_level=float(sea),
            ocean=ocean_mask.copy(), T=cl.T.astype(np.float32),
            ice=np.clip(cl.sea_ice + cl.snow, 0, 1).astype(np.float32),
            plate_id=self.tec.plate_id.reshape(g.shape).astype(np.int16),
            cont=self.tec.cont.reshape(g.shape).copy(), precip=cl.precip.astype(np.float32),
            vents=vrep.vents.astype(np.float32),
            psi=(ocs.psi.astype(np.float32) if ocs is not None else None),
            biomass=(bio.biomass_map().astype(np.float32) if bio is not None and bio.alive else None),
            vegetation=(bio.vegetation.reshape(g.shape).astype(np.float32) if bio is not None and bio.alive else None),
            guild=(bio.guild_map.reshape(g.shape).copy() if bio is not None and bio.alive else None),
            label=label)
        if self.snapshots and abs(self.snapshots[-1].time - snap.time) < 1e-6:
            self.snapshots[-1] = snap
        else:
            self.snapshots.append(snap)

    def _film_frame(self, t, elevation, sea, ocean_mask, cl, force=False):
        """Image légère de la planète pour le film (relief, mer, températures, glace, pluie, vie), tous les
        ``film_every_myr`` Ma. Une image pèse ~30 ko en grille 48 × 96 (flottants 16 bits et octets)."""
        every = float(getattr(self.cfg, "film_every_myr", 0.0) or 0.0)
        if cl is None or (every <= 0 and not force):
            return
        film = self.__dict__.setdefault("film", [])
        if not force and film and t < film[-1]["t"] + every - 1e-9:
            return
        if film and abs(film[-1]["t"] - t) < 1e-9:
            film.pop()
        film.append(self._frame_dict(t, elevation, sea, ocean_mask, cl))

    def frame_now(self):
        """Image de l'état courant, pour la simulation en direct : l'épisode rapide en cours (climat transitoire,
        mois après mois), sinon le dernier pas géologique. ``None`` avant le premier pas."""
        ep = self.episode
        if ep is not None and getattr(ep, "cl", None) is not None:
            h = ep.h
            sea, mask = h["sea"], h["ocean_mask"]
            if getattr(self, "steam", None) is not None:
                # vapeur d'impact pendant un épisode : la mer baisse de ce qui est parti en vapeur
                V = self._ocean_liquid_kg(h["liquid_frac"]) / RHO_SEAWATER
                sea = solve_sea_level(h["elevation"], self.area2d, V, 0.0) if V > 1e9 else \
                    float(h["elevation"].min()) - 1.0
                mask = h["elevation"] < sea
            return self._frame_dict(ep.t_myr, h["elevation"], sea, mask, ep.cl)
        L = self._L
        if not L or L.get("cl") is None or L.get("elevation") is None:
            return None
        return self._frame_dict(L["t"], L["elevation"], L["sea"], L["ocean_mask"], L["cl"])

    def _frame_dict(self, t, elevation, sea, ocean_mask, cl) -> dict:
        bio = self.bio
        alive = bio is not None and bio.alive
        g = self.grid
        u8 = lambda x: np.clip(np.rint(np.asarray(x, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
        bm = bio.biomass_map() if alive else np.zeros(g.shape)
        life, life_map = bio.life_summary() if alive else (None, None)
        if life is not None and getattr(self, "first_cell", None):
            life["premiere_cellule"] = self.first_cell
        chem = self.prebio.summary() if not alive and getattr(self, "prebio", None) is not None else None
        return {
            "life": life, "life_map": life_map if life_map is not None else np.zeros(g.shape, np.uint8),
            "chem": chem,
            "t": float(t), "sea": float(sea),
            "elevation": np.asarray(elevation, dtype=np.float16),
            "ocean": np.asarray(ocean_mask, dtype=bool).copy(),
            "T": np.asarray(cl.T, dtype=np.float16),
            "ice": u8(np.clip(cl.sea_ice + cl.snow, 0, 1)),
            "precip": u8(np.clip(np.asarray(cl.precip) / max(float(np.max(cl.precip)), 1e-9), 0, 1)),
            "vegetation": u8(bio.vegetation.reshape(g.shape)) if alive else np.zeros(g.shape, np.uint8),
            # biomasse en échelle logarithmique : 0 → 10⁻⁶, 255 → 1 (unités internes)
            "biomass": u8((np.log10(np.maximum(bm, 1e-6)) + 6.0) / 6.0) if alive else np.zeros(g.shape, np.uint8),
            # vapeur d'un impact (voile clair) ; éclair au pas d'un grand impact
            "steam": float(self.steam.p_bar) if getattr(self, "steam", None) is not None else 0.0,
            "flash": 1.0 if (getattr(self, "_flash_t", None) is not None and abs(t - self._flash_t) < 1e-9) else 0.0,
            **dict(zip(("teff", "s_rel"), self._star_light(t))),
        }

    # ================================================================== résumé
    def _summary(self, t_end, runtime):
        h = self.hist
        acc, bulk = self.acc, self.bulk
        out = {
            "planète": self.planet_name,
            "graine": self.cfg.seed,
            "étoile": self.star.describe(),
            "masse (M⊕)": round(acc.mass_earth, 3),
            "rayon (km)": round(bulk.radius_m / 1e3),
            "gravité (m/s²)": round(bulk.gravity, 2),
            "orbite initiale (UA)": round(acc.a_au, 3),
            "excentricité": round(acc.eccentricity, 3),
            "journée initiale (h)": round(acc.spin_period_h, 1),
            "obliquité initiale (°)": round(acc.obliquity_deg, 1),
            "lune (masse relative)": round(acc.moon_mass_ratio, 4),
            "noyau (fraction de masse)": round(bulk.core_mass_fraction, 3),
            "eau initiale (océans terrestres)": round((bulk.water_surface_kg + bulk.water_mantle_kg) / EARTH_OCEAN_MASS, 3),
            "fin de l'accrétion (Ma)": round(self.t_acc, 1),
            "fin de la simulation": format_time(t_end),
            "destin": self.fate,
            "durée de calcul (s)": round(runtime, 1),
        }
        if h.n:
            T = h["T_mean"]
            ok = np.isfinite(T)
            if ok.any():
                out["température moyenne min/max (°C)"] = (round(float(np.nanmin(T)) - 273.15, 1),
                                                          round(float(np.nanmax(T)) - 273.15, 1))
            oc = h["has_ocean"]
            ages = h["t"]
            if np.nansum(oc) > 0:
                dts = np.diff(np.concatenate([[self.t0], ages]))
                out["durée avec océans liquides (Ga)"] = round(float((dts * (oc > 0)).sum()) / 1000.0, 2)
        if self.bio is not None:
            sp = self.bio.phylogeny()
            out["apparition de la vie"] = format_time(sp[0].born) if sp else "—"
            out["espèces apparues"] = len(sp)
            out["mutants tirés / établis"] = f"{self.bio.mut_tried} / {self.bio.mut_established}"
            ns = h["n_species"]
            out["diversité maximale (espèces simultanées)"] = int(np.nanmax(ns)) if np.isfinite(ns).any() else 0
            out["grandes transitions"] = {k: format_time(v) for k, v in self.bio.transitions.items()}
            if self.bio.extinct_time is not None:
                out["extinction de la vie"] = format_time(self.bio.extinct_time)
        else:
            out["apparition de la vie"] = "jamais"
        # horloge adaptative
        if self.clock:
            reg = np.array([c[2] for c in self.clock])
            dts = np.array([c[1] for c in self.clock], dtype=float)
            parts = []
            for k in ("G", "A", "B", "C", "O"):
                m = reg == k
                if m.any():
                    parts.append(f"{REGIME_NAMES[k]} : {int(m.sum())} pas")
            out["horloge : pas par régime"] = " ; ".join(parts)
            out["horloge : pas le plus court / le plus long"] = (f"{format_step(float(dts.min()))} / "
                                                              f"{format_step(float(dts.max()))}")
        eps = self._episode_summaries()
        if eps:
            out["épisodes rapides"] = len(eps)
            out["durée totale des épisodes (années)"] = round(float(sum(e.years for e in eps)), 1)
            gens = self.fine["generations"]
            if np.isfinite(gens).any():
                out["générations par an (moyenne pendant les épisodes)"] = round(float(np.nanmean(gens)), 1)
        return out

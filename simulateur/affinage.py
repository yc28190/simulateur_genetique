"""Calcul plus fin d'un passage de la simulation, pour la visionneuse (``visionneuse.py``).

La simulation enregistre une image de la planète tous les ``film_every_myr`` Ma (et, pendant la naissance, à
chaque changement net). Quand on regarde un passage au ralenti, ces images sont trop espacées : on recalcule
alors le passage avec un pas de temps plus court, qui donne à la fois plus d'images et un calcul plus juste.

* **Naissance** (impacts géants, océan de magma, croûte, pluie ; ``birth.py``). Le modèle ne tire aucun
  nombre aléatoire : on reconstruit la planète depuis la graine (accrétion, formation : quelques secondes) et
  on refait toute la naissance avec des pas ``step_scale`` fois plus courts et un relevé au moins tous les
  ``frame_myr`` Ma dans la fenêtre demandée. L'histoire est la même ; elle est seulement calculée plus finement.
* **Vie géologique de la planète** (boucle principale de ``simulation.py``). On repart du dernier point de
  reprise avant la fenêtre (``--points-reprise``), ou à défaut du début, et l'on refait l'histoire **avec les
  pas d'origine** jusqu'au début de la fenêtre : la simulation étant déterministe, on retrouve exactement
  l'état enregistré. Puis on avance avec un pas de ``frame_myr`` Ma. Sous ``MIN_GEOLOGY_STEP_MYR`` (1 000 ans),
  la planète est suivie au ralenti par le moteur des épisodes (``realtime.py`` : climat transitoire, saisons,
  géologie rattrapée toutes les 1 000 ans suivies), jusqu'à un jour par image (``MIN_WATCH_STEP_MYR``).
  Au-delà du début de la fenêtre, le passage recalculé est une nouvelle réalisation : les événements tirés au
  hasard (impacts, éruptions, mutations) n'y tombent pas aux mêmes instants qu'avec le pas d'origine, si bien
  qu'à la fin de la fenêtre l'état diffère un peu de l'histoire principale.
"""
from __future__ import annotations

import copy
import dataclasses
import glob
import json
import os
import re
import time

import numpy as np

from .birth import simulate_birth
from .config import SimConfig
from .film import FilmData, frames_to_arrays

# un pas géologique plus court que ~1000 ans n'a plus de sens : le climat y est calculé à l'équilibre annuel
# (il s'ajuste en ~1000 ans) ; en dessous, c'est le rôle du moteur des épisodes (realtime.py), qui suit le climat
# en régime transitoire jusqu'au jour (l'insolation y est une moyenne journalière)
MIN_GEOLOGY_STEP_MYR = 1e-3
MIN_WATCH_STEP_MYR = 1e-6 / 365.25
BIRTH_STEP_SCALE = 0.2         # naissance affinée : pas 5 fois plus courts (au plus 1 K de variation par pas)


# ------------------------------------------------------------------------------------------- dossier
def load_config(run_dir) -> SimConfig:
    """Configuration d'une simulation terminée, relue dans ``resume.json`` (même graine, mêmes réglages)."""
    with open(os.path.join(run_dir, "resume.json"), encoding="utf-8") as f:
        conf = json.load(f)["configuration"]
    names = {f.name for f in dataclasses.fields(SimConfig)}
    cfg = SimConfig(**{k: v for k, v in conf.items() if k in names})
    cfg.verbose = False
    cfg.max_minutes = cfg.max_steps = None
    cfg.pause_at_myr = None
    cfg.checkpoint_every_myr = 0.0
    return cfg


def checkpoints(run_dir) -> list:
    """Points de reprise d'une simulation : liste triée de (temps [Ma], chemin)."""
    out = []
    for p in glob.glob(os.path.join(run_dir, "reprises", "t*.pkl*")):
        m = re.match(r"t([0-9.]+)\.pkl(\.gz)?$", os.path.basename(p))
        if m:
            out.append((float(m.group(1)), p))
    return sorted(out)


def birth_end(run_dir) -> float | None:
    z = np.load(os.path.join(run_dir, "film.npz"), allow_pickle=False)
    return json.loads(str(z["meta"])).get("birth_end")


# ------------------------------------------------------------------------------------------- naissance
def refine_birth(cfg: SimConfig, t0: float, t1: float, frame_myr: float, step_scale: float = BIRTH_STEP_SCALE):
    """Naissance recalculée finement entre ``t0`` et ``t1`` [Ma] : (images, événements de la fenêtre)."""
    from .simulation import Simulation
    sim = Simulation(copy.deepcopy(cfg), log=None)
    sim._setup()
    bulk, t_acc = sim._birth_inputs
    res = simulate_birth(sim.acc, copy.deepcopy(bulk), sim.star, t_acc, record_every_myr=frame_myr,
                         window=(t0, t1), step_scale=step_scale)
    st = res.states
    ts = np.array([s.t for s in st])
    # la fenêtre, plus une image de part et d'autre pour raccorder l'interpolation
    i0 = max(int(np.searchsorted(ts, t0, side="right")) - 1, 0)
    i1 = min(int(np.searchsorted(ts, t1, side="left")) + 1, len(st))
    frames = sim.birth_frames(st[i0:i1])
    events = [dict(time=t, category=c, message=m, importance=i) for t, c, m, i in res.events if t0 <= t <= t1]
    return frames, events


# ------------------------------------------------------------------------------------------- géologie
def refine_geology(cfg: SimConfig, run_dir: str, t0: float, t1: float, frame_myr: float, emit=None,
                   should_stop=None, start_path=None, end_path=None):
    """Vie de la planète recalculée avec un pas de ``frame_myr`` Ma entre ``t0`` et ``t1``.

    ``emit(kind, payload)`` reçoit l'avancement : ``("replay", (t, t0))`` pendant la reprise de l'histoire
    jusqu'à la fenêtre, puis ``("frames", [images])`` au fil du calcul fin. ``should_stop()`` vrai interrompt.
    ``start_path`` : état de départ déjà sur un passage recalculé (fin du calcul fin précédent) ; on continue
    alors ce passage sans reprendre l'histoire. ``end_path`` : où écrire l'état à la fin de la fenêtre.
    Renvoie (images, événements de la fenêtre).
    """
    from .simulation import Simulation, load_state
    emit = emit or (lambda kind, payload: None)
    should_stop = should_stop or (lambda: False)
    dt = max(float(frame_myr), MIN_WATCH_STEP_MYR)
    watch = dt < MIN_GEOLOGY_STEP_MYR                   # suivi au ralenti (moteur des épisodes)
    start = [p for (tc, p) in checkpoints(run_dir) if tc <= t0 + 1e-9]
    if start_path:
        sim = load_state(start_path)
    elif start:
        sim = load_state(start[-1])
    else:
        sim = Simulation(copy.deepcopy(cfg), log=None)
    sim.cfg.verbose = False
    sim.log = None
    sim.chron.log = None
    c = sim.cfg
    c.max_minutes = c.max_steps = None
    c.checkpoint_every_myr = 0.0
    c.output_dir = None
    # 1) l'histoire d'origine, avec ses pas, jusqu'au dernier pas avant la fenêtre
    c.film_every_myr = 0.0
    c.pause_at_myr = None
    c.pause_before_myr = t0
    last = [0.0]

    def follow_replay(s, t):
        if time.time() - last[0] > 0.5:
            last[0] = time.time()
            emit("replay", (float(t), float(t0)))
        return should_stop()

    sim.on_step = follow_replay
    if not start_path:
        sim.run()
    if should_stop():
        return [], []
    c.pause_before_myr = None
    t_start = float(sim._L["t"]) if sim._L else t0
    n_events = len(sim.chron.events)
    if t_start < t0 - 1e-9 and not start_path:
        # un pas intermédiaire, plus court que le pas d'origine, mène exactement au début de la fenêtre
        c.dt_myr = c.dt_early_myr = t0 - t_start
        c.pause_at_myr = t0
        sim.run()
        if should_stop():
            return [], []
        t_start = float(sim._L["t"])
    # 2) la fenêtre, avec le pas fin : une image par pas
    c.dt_myr = c.dt_early_myr = max(dt, MIN_GEOLOGY_STEP_MYR)
    c.film_every_myr = 0.0 if watch else dt
    c.pause_at_myr = t1
    sim.film = []
    sent = [0]
    seen = [-1e18]

    def follow_fine(s, t):
        film = s.film
        if watch:
            # suivi au ralenti : l'état après chaque pas, une image tous les ``dt`` au plus
            s.watch_yr = dt * 1e6
            f = s.frame_now()
            if f is not None and f["t"] >= seen[0] + 0.999 * dt:
                seen[0] = f["t"]
                film.append(f)
        if len(film) > sent[0] and time.time() - last[0] > 0.3:
            last[0] = time.time()
            emit("frames", film[sent[0]:])
            sent[0] = len(film)
        return should_stop()

    sim.on_step = follow_fine
    sim.run()
    sim.on_step = None
    if watch:
        f = sim.frame_now()
        if f is not None and f["t"] > seen[0] + 1e-12:
            sim.film.append(f)
    if len(sim.film) > sent[0]:
        emit("frames", sim.film[sent[0]:])
    if end_path and not should_stop():
        film, sim.film = sim.film, []
        sim.dump(end_path, compress=True)
        sim.film = film
    events = [dict(time=e.time, category=e.category, message=e.message, importance=e.importance)
              for e in sim.chron.events[n_events:] if t_start - 1e-9 <= e.time <= t1 + 1e-9]
    return list(sim.film), events


# ------------------------------------------------------------------------------------------- chronologie
@dataclasses.dataclass
class Zoom:
    """Passage recalculé finement : ses images et les événements qui s'y produisent."""
    t0: float
    t1: float
    frame_myr: float
    kind: str                          # "naissance" ou "géologie"
    data: FilmData
    events: list
    path: str | None = None

    @property
    def span(self):
        return float(self.data.t[0]), float(self.data.t[-1])


def save_zoom(z: Zoom, run_dir) -> str:
    d = os.path.join(run_dir, "zooms")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"zoom_{z.t0:011.4f}_{z.t1:011.4f}_{z.frame_myr:.2e}.npz")
    arrays = {"t": z.data.t, "sea": z.data.sea, **z.data.f, **z.data.s}
    if z.data.life is not None:
        arrays["life"] = json.dumps(z.data.life, ensure_ascii=False)
        arrays["life_map"] = z.data.life_map
    if z.data.chem is not None:
        arrays["chem"] = json.dumps(z.data.chem, ensure_ascii=False)
    np.savez_compressed(path, events=json.dumps(z.events, ensure_ascii=False),
                        meta=json.dumps(dict(t0=z.t0, t1=z.t1, frame_myr=z.frame_myr, kind=z.kind)), **arrays)
    z.path = path
    return path


def load_zooms(run_dir) -> list:
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "zooms", "zoom_*.npz"))):
        fd = FilmData(p)
        m = fd.meta
        out.append(Zoom(m["t0"], m["t1"], m["frame_myr"], m["kind"], fd, fd.events, p))
    return out


def zoom_from_frames(frames, events, t0, t1, frame_myr, kind) -> Zoom | None:
    frames = sorted(frames, key=lambda f: f["t"])
    if len(frames) < 2:
        return None
    return Zoom(t0, t1, frame_myr, kind, FilmData(arrays=frames_to_arrays(frames)), list(events))


class Chronologie:
    """L'histoire enregistrée (film.npz) et les passages recalculés plus finement par-dessus."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.base = FilmData(os.path.join(run_dir, "film.npz"))
        self.zooms: list[Zoom] = load_zooms(run_dir)
        self.birth_end = self.base.meta.get("birth_end")

    def add(self, z: Zoom):
        self.zooms.append(z)

    def source(self, t):
        """Le jeu d'images qui couvre ``t`` le plus finement (un passage recalculé, sinon l'histoire)."""
        gap = self.base.bracket(t)[1]
        best, best_key = self.base, gap if gap > 0 else np.inf       # images identiques : tout recalcul l'emporte
        for z in self.zooms:
            a, b = z.span
            if a - 1e-12 <= t <= b + 1e-12 and len(z.data.t) >= 2 and z.frame_myr < best_key:
                best, best_key = z.data, z.frame_myr
        return best, best.bracket(t)[1]

    def at(self, t):
        src, _ = self.source(t)
        return src.at(t)

    def spacing(self, t) -> float:
        """Écart [Ma] entre les deux images qui encadrent ``t`` (résolution disponible ici)."""
        return self.source(t)[1]

    def events(self):
        ev = [dict(e, zoom=False) for e in self.base.events]
        for z in self.zooms:
            ev += [dict(e, zoom=True) for e in z.events]
        return sorted(ev, key=lambda e: e["time"])

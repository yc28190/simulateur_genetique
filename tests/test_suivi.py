"""Suivi au ralenti : sous 1 000 ans par pas, la planète est suivie par le moteur des épisodes (climat transitoire,
saisons), avec ou sans vie, et la géologie rattrape le temps suivi."""

import queue
import time

import numpy as np

from simulateur.realtime import WATCH_CAUSE, WATCH_SEGMENT_YR, format_year, year_phase
from simulateur.simulation import Simulation
from tests.test_simulation import _petite


def _jusqua(sim, t):
    sim.cfg.pause_at_myr = t
    sim.run()
    sim.cfg.pause_at_myr = None


def _pas(sim, n, watch):
    sim.watch_yr = watch
    sim.cfg.max_steps = n
    sim.run()
    sim.cfg.max_steps = None


def test_calendrier_des_episodes():
    assert format_year(1.0 / 12.0) == "an 1, mars"
    assert format_year(1.0) == "an 1, février"
    assert format_year(1.0 / 12.0, phase0=0.5) == "an 1, septembre"     # commencé à l'équinoxe d'automne
    assert format_year(13.0 / 12.0) == "an 2, mars"
    assert abs(year_phase(100.0 + 2.25e-6) - 0.25) < 1e-6


def test_suivi_au_ralenti_sans_vie_saisons_et_rattrapage_geologique():
    """Pas d'un mois : les saisons apparaissent ; tranches de 1 000 ans : la géologie rattrape tout le temps suivi
    (la rotation, freinée par la lune, en est l'horloge : P^2,5 croît exactement comme le temps écoulé)."""
    sim = Simulation(_petite(5, max_time_myr=200.0, moon_mass_ratio=0.0123, obliquity_deg=23.4))
    _jusqua(sim, 40.0)
    assert sim.bio is None and sim.episode is None
    t1, P1 = sim._L["t"], sim.rotation_h
    # un mois par pas : régime « suivi au ralenti, sans vie », saisons résolues
    north = []
    sim.watch_yr = 1.0 / 12.0
    sim.cfg.max_steps = 1
    for _ in range(25):
        sim.run()
        f = sim.frame_now()
        T = np.asarray(f["T"], float)
        north.append(float(T[T.shape[0] // 2:].mean()))       # hémisphère nord (latitudes croissantes)
    ep = sim.episode
    assert ep is not None and ep.watch and ep.summary.cause == WATCH_CAUSE
    clk = sim.clock[-20:]
    assert all(c[2] == "O" and abs(c[1] - 1.0 / 12.0) < 1e-9 for c in clk)
    year = np.array(north[-12:])
    assert year.max() - year.min() > 1.0                       # un cycle saisonnier de plus de 1 K
    # pas de 300 ans : une tranche se termine, la géologie rattrape, le même suivi continue
    _pas(sim, 8, 300.0)
    ep = sim.episode
    assert ep is not None and ep.watch and ep.year0 >= WATCH_SEGMENT_YR - 1e-6
    assert not sim.episodes                                    # un seul suivi, pas une suite d'épisodes
    # la lecture accélère : le suivi se termine, la géologie reprend
    _pas(sim, 4, None)
    assert sim.episode is None and len(sim.episodes) == 1
    sm = sim.episodes[0]
    assert sm.cause == WATCH_CAUSE and sm.end_reason == "la lecture accélère" and sm.years > WATCH_SEGMENT_YR
    assert sim._geo_owed_myr == 0.0
    t2 = sim._L["t"]
    assert t2 > t1 + 5.0                                       # des pas géologiques ont suivi
    lost = (P1 ** 2.5 + (sim.moon / 0.0123) * (t2 - t1)) - sim.rotation_h ** 2.5
    assert abs(lost) < 1e-9 * sim.rotation_h ** 2.5, lost      # aucune année suivie n'est perdue pour la géologie


def test_suivi_au_ralenti_avec_vie():
    """Avec la vie, le pas reste celui de la lecture (un mois), jamais plus long que la justesse ne le permet."""
    sim = Simulation(_petite(13, water_mass_fraction=6e-4, max_time_myr=130.0))
    # premier instant où la vie existe, hors épisode et hors vapeur d'impact
    _jusqua(sim, 60.0)
    sim.cfg.max_steps = 1
    while not (sim.bio is not None and sim.bio.alive and sim.episode is None and sim.steam is None):
        assert sim._L["t"] < 130.0 - 1e-6, "pas de vie installée avant 130 Ma"
        sim.run()
    sim.cfg.max_steps = None
    assert sim.bio is not None and sim.bio.alive
    n0 = sim.fine.n
    _pas(sim, 30, 1.0 / 12.0)
    ep = sim.episode
    assert ep is not None and ep.watch
    clk = sim.clock[-25:]
    assert all(c[2] in ("B", "C") and c[1] <= 1.0 / 12.0 + 1e-9 for c in clk)
    assert sim.bio.alive and sim.fine.n > n0
    assert np.isfinite(sim.fine["biomass"][-1])


def test_ralentir_sous_1000_ans_en_direct(tmp_path):
    """Lecture rapide, puis 24 ans par seconde : le moteur revient à l'instant regardé (l'avance prise au pas
    grossier durerait des jours à regarder) et envoie une image tous les 2 ans, climat transitoire."""
    from tests.test_appli import _live
    cfg = _petite(5, max_time_myr=200.0)
    ctrl, q, th = _live(cfg.to_dict(), str(tmp_path), speed=1e7)
    frames, cuts, states = [], [], []
    view, wall = [3.0], [time.time()]
    t_slow = None
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            kind, p = q.get(timeout=0.02)
        except queue.Empty:
            kind = None
        if kind == "images":
            frames.extend(p)
        elif kind == "couper":
            cuts.append(p)
            frames = [f for f in frames if f["t"] <= p]
        elif kind == "etat":
            states.append(p)
        elif kind in ("fini", "erreur"):
            raise AssertionError(p)
        now = time.time()
        if frames:                                             # la lecture avance, sans revenir en arrière
            view[0] = max(view[0], min(view[0] + ctrl["speed"].value * 1e-6 * (now - wall[0]), frames[-1]["t"]))
            ctrl["t_view"].value = view[0]
        wall[0] = now
        if t_slow is None and frames and frames[-1]["t"] > 40.0:
            t_slow = view[0]
            ctrl["speed"].value = 24.0
        if t_slow is not None and sum(f["t"] > t_slow for f in frames) > 40:
            break
    ctrl["stop"].value = 1
    assert t_slow is not None and cuts and cuts[0] <= t_slow
    after = np.array([f["t"] for f in frames if f["t"] > t_slow])
    assert len(after) > 40
    assert (after[0] - t_slow) * 1e6 < 10.0                    # la suite commence à l'instant regardé
    gaps = np.diff(after) * 1e6
    assert np.median(gaps) < 3.0                               # ~2 ans par image (et non 1 000)
    assert any(s.get("phase") == "suivi au ralenti" for s in states)

"""Impacts : atmosphère de vapeur quand l'océan est vaporisé, hiver d'impact au début de l'épisode qui suit, éclair
dans les images ; simulation en direct : le pas suivant se calcule pendant qu'on regarde le pas courant."""

import copy
import queue
import time
from types import SimpleNamespace as NS

import numpy as np

from simulateur.birth import t_saturation
from simulateur.constants import EARTH_OCEAN_MASS, YEAR
from simulateur.impacts import Impact
from simulateur.simulation import Simulation
from simulateur.vapeur import ImpactSteam, absorbed_flux
from tests.test_simulation import _petite

A_EARTH = 4 * np.pi * 6.371e6 ** 2


def _duree_ans(S):
    st = ImpactSteam(EARTH_OCEAN_MASS, t_saturation(EARTH_OCEAN_MASS * 9.81 / A_EARTH) + 300.0, A_EARTH, 9.81, 0.0)
    rendu, t, T = 0.0, 0.0, [st.T]
    while not st.done and t < 1e6:
        rendu += st.advance(50 * YEAR, absorbed_flux(S), 30.0)
        t += 50.0
        T.append(st.T)
    return t, rendu, np.array(T)


def test_un_ocean_terrestre_vaporise_retombe_en_quelques_milliers_d_annees():
    """Sleep et al. (1989) : quelques milliers d'années de pluie ; plus vite sous une étoile jeune et pâle."""
    t_now, rendu, T = _duree_ans(1361.0)
    t_young, _, _ = _duree_ans(0.72 * 1361.0)
    assert 3000 < t_now < 20000 and 1000 < t_young < 6000 and t_young < t_now
    assert abs(rendu - EARTH_OCEAN_MASS) < 1e-6 * EARTH_OCEAN_MASS          # toute l'eau revient à l'océan
    assert np.all(np.diff(T) <= 1e-9)                                        # la surface ne fait que refroidir


def _impact(vap, kill=0.0, d=240.0, E=7e27):
    return Impact(time=0.0, diameter_km=d, energy=E, cell=0, comet=False, kill_fraction=kill, ocean_vaporized=vap,
                  water_delivered_kg=0.0, crater_km=1000.0)


def _planete_avec_ocean():
    from simulateur.appli import TERRE                 # étoile et orbite de la Terre : la vapeur peut retomber
    sim = Simulation(_petite(5, max_time_myr=200.0, **TERRE))
    sim.cfg.pause_at_myr = 40.0
    sim.run()
    sim.cfg.pause_at_myr = None
    assert sim._L["has_ocean"] and sim._L["ocean_mask"].any()
    return sim


def test_impact_qui_vaporise_l_ocean():
    """L'océan part en vapeur : voile de vapeur, fond des mers à sec, surface brûlante, éclair ; la pluie le rend
    en quelques milliers d'années, suivie par des pas d'au plus 1/4 de la durée restante."""
    sim = _planete_avec_ocean()
    water0 = sim.water
    w = sim.grid.weights
    temoin = copy.deepcopy(sim)                                    # la même planète, sans l'impact
    once = [_impact(1.0)]
    real = sim.impacts.step
    sim.impacts.step = lambda t, dt, ocean: [once.pop()] if once else real(t, dt, ocean)
    sim.cfg.max_steps = 1
    sim.run()
    t_imp = sim._L["t"]
    assert sim.steam is not None and sim.steam.p_bar > 1.0
    f = sim.frame_now()
    assert f["steam"] > 1.0 and f["flash"] == 1.0
    assert not f["ocean"].any()                                    # le fond des océans est à sec
    assert float(np.mean(np.asarray(f["T"], float))) > 373.0
    assert any("atmosphère de vapeur" in e.message for e in sim.chron.events)
    # la pluie rend l'océan
    times = [t_imp]
    while sim.steam is not None and len(times) < 200:
        sim.run()
        times.append(sim._L["t"])
        f = sim.frame_now()
        assert f["flash"] == 0.0
    assert sim.steam is None and f["ocean"].any() and f["steam"] == 0.0
    years = (times[-1] - t_imp) * 1e6
    assert 500 < years < 50000 and len(times) >= 4                 # quelques milliers d'années, au moins 4 pas
    assert abs(sim.water - water0) < 0.02 * water0                 # (moins l'eau échappée dans l'espace)
    assert any("vapeur de l'impact s'est condensée" in e.message for e in sim.chron.events)
    # l'océan revenu, le climat reprend son cours : pas de bascule dans la glace (comparé à la planète témoin)
    sim.run()
    T_apres = float((np.asarray(sim.frame_now()["T"], float) * w).sum())
    T_temoin = []
    temoin.cfg.max_steps = 1
    while True:                                                    # trajectoire de la témoin sur le même intervalle
        T_temoin.append(float((np.asarray(temoin.frame_now()["T"], float) * w).sum()))
        if temoin._L["t"] >= sim._L["t"]:
            break
        temoin.run()
    assert min(T_temoin) - 6.0 < T_apres < max(T_temoin) + 6.0, (T_temoin, T_apres)


def test_hiver_d_impact_au_debut_du_suivi():
    """L'épisode (ou le suivi) qui commence juste après un impact meurtrier suit son hiver : la surface se refroidit
    sous les poussières dès les premiers mois."""
    sim = _planete_avec_ocean()
    froid = copy.deepcopy(sim)
    froid._h_last = dict(froid._h_last, impacts=[_impact(0.0, kill=0.8, d=60.0, E=5e25)])
    T = {}
    for nom, s in (("calme", sim), ("impact", froid)):
        s.watch_yr = 1.0 / 12.0
        s.cfg.max_steps = 7
        s.run()
        T[nom] = s.episode.cl.T_mean
    assert froid.episode.aerosol_mean > 0.05 or froid.episode.aerosol > 0.05
    assert T["impact"] < T["calme"] - 2.0, T


def test_le_pas_suivant_se_calcule_pendant_qu_on_regarde():
    """Pas longs à l'écran (plusieurs secondes) : le calcul repart dès que la lecture entre dans le dernier pas
    envoyé, sans attendre qu'elle arrive à sa fin."""
    from simulateur.direct import AVANCE_S, Pacer
    ctrl = dict(t_view=NS(value=0.0), speed=NS(value=1e3), stop=NS(value=0))      # 1 000 ans par seconde
    pace = Pacer(ctrl, queue.Queue())
    pace.sent([0.0, 0.005, 0.010])                                  # pas de 5 000 ans : 5 s à l'écran chacun
    ctrl["t_view"].value = 0.004                                    # la lecture est dans l'avant-dernier pas
    t0 = time.time()
    th_done = []

    def later():
        time.sleep(0.4)
        ctrl["t_view"].value = 0.0051                               # elle entre dans le dernier pas envoyé
    import threading
    threading.Thread(target=later, daemon=True).start()
    assert pace.wait(0.010) is False
    waited = time.time() - t0
    assert 0.3 < waited < 2.0                                       # repart dès l'entrée dans le dernier pas
    lead_s = (0.010 - 0.0051) / (1e3 * 1e-6)
    assert lead_s > AVANCE_S                                        # bien avant la fin (4,9 s d'avance)

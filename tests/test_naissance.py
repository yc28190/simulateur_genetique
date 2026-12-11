"""Tests de la naissance de la planète : étoile jeune (contraction), océan de magma, vapeur, pluie."""

import types

import numpy as np

from simulateur import birth
from simulateur.constants import EARTH_OCEAN_MASS, M_EARTH, SIGMA_SB
from simulateur.star import Star


def test_etoile_jeune_se_contracte_puis_s_allume():
    s = Star(1.0)
    # le Soleil atteint la séquence principale vers 40 Ma (modèles détaillés : 30 à 50 Ma)
    assert 30.0 < s.t_zams < 50.0
    # étoile T Tauri : plus lumineuse et plus froide au début, puis plus faible juste avant la ZAMS
    a, b, c = s.state(1.0), s.state(5.0), s.state(s.t_zams + 1.0)
    assert a.phase == -1 and c.phase == 0
    assert a.luminosity > 1.2 > c.luminosity > b.luminosity
    assert 4000 < a.teff < 4600 and 5400 < c.teff < 6000
    assert a.xuv_fraction == 1e-3
    # continuité au raccord avec la séquence principale
    assert abs(s.state(s.t_zams - 0.01).luminosity / s.state(s.t_zams + 0.01).luminosity - 1.0) < 0.02
    # les étoiles légères se contractent plus longtemps, les lourdes plus vite
    assert Star(0.5).t_zams > s.t_zams > Star(2.0).t_zams


def test_rayonnement_limite_par_la_vapeur():
    g = 9.81
    # atmosphère épaisse de vapeur : plafond de Simpson-Nakajima, quelle que soit la température de surface
    for T in (500.0, 1000.0, 1500.0):
        assert abs(birth.olr(T, 300e5, g) - 282.0) < 1.0
    # sans atmosphère : la surface rayonne comme un corps noir (presque)
    assert birth.olr(1500.0, 0.0, g) > 0.9 * SIGMA_SB * 1500.0 ** 4
    # une surface de magma très chaude perce l'atmosphère
    assert birth.olr(3000.0, 50e5, g, 50e5) > 1000.0
    # saturation : 100 °C à 1 atm, point critique au-delà de 221 bar
    assert abs(birth.t_saturation(101325.0) - 373.15) < 0.5
    assert birth.t_saturation(300e5) == birth.T_CRIT


def _planet(a_au=1.0, water=5e-4, m=1.0, collisions=True, carbon=True):
    c = types.SimpleNamespace(t_sim=1.0, m_target=0.7 * m, m_impactor=0.3 * m, v_impact=9.0,
                              energy=0.5 * 0.3 * m * M_EARTH * 9e3 ** 2)
    acc = types.SimpleNamespace(core_mass_fraction=0.32, water_mass_fraction=water, a_au=a_au, mass_earth=m,
                                collisions=[c] if collisions else [], giant_impacts=[c] if collisions else [],
                                duration_myr=10.0, time_scale_myr=10.0)
    bulk = types.SimpleNamespace(carbon_surface_mol=(2e21 if carbon else 0.0) * m, mass_kg=m * M_EARTH,
                                 T_mantle0=3000.0)
    return acc, bulk


def test_ocean_de_magma_puis_pluie_planete_comme_la_terre():
    acc, bulk = _planet()
    r = birth.simulate_birth(acc, bulk, Star(1.0), 10.0)
    # l'impact à 13 Ma fond le manteau ; l'océan de magma dure de l'ordre du million d'années (type I)
    assert r.planet_type == "I" and r.ocean_formed
    assert 0.1 < r.magma_ocean_myr < 10.0
    assert 13.0 < r.t_end < 30.0
    # l'eau est conservée : surface + manteau + perdue dans l'espace = eau totale
    total = acc.water_mass_fraction * acc.mass_earth * M_EARTH
    assert abs(r.water_surface_kg + r.water_mantle_kg + r.water_lost_kg - total) < 1e-6 * total
    assert r.water_mantle_kg < 0.2 * total                 # le magma dégaze presque toute son eau
    titles = " ".join(e[2] for e in r.events)
    assert "Impact géant" in titles and "croûte" in titles and "Premiers océans" in titles
    # la surface passe du magma (> 1850 K) à un océan chaud (< 650 K)
    T = [s.T_surface for s in r.states]
    assert max(T) > 2000.0 and T[-1] < 650.0


def test_trop_pres_de_l_etoile_la_vapeur_ne_se_condense_pas():
    acc, bulk = _planet(a_au=0.6)
    r = birth.simulate_birth(acc, bulk, Star(1.0), 10.0)
    # flux absorbé > limite de Simpson-Nakajima : emballement, l'eau s'échappe pendant l'océan de magma
    assert r.planet_type == "II"
    acc1, bulk1 = _planet()
    r1 = birth.simulate_birth(acc1, bulk1, Star(1.0), 10.0)
    assert r.water_lost_kg > 3 * r1.water_lost_kg
    assert r.magma_ocean_myr > r1.magma_ocean_myr


def test_planete_seche_fige_vite():
    acc, bulk = _planet(water=0.0, carbon=False)
    r = birth.simulate_birth(acc, bulk, Star(1.0), 10.0)
    # sans couverture de vapeur ni de CO₂, le magma rayonne librement : il fige en moins de 10 000 ans
    assert r.magma_ocean_myr < 0.01 and not r.ocean_formed
    assert r.water_surface_kg == 0.0


def test_conditions_initiales_imposees():
    """--moon, --day, --final-orbit et --eccentricity remplacent le résultat de l'accrétion sans changer la
    planète tirée par la graine (masse, composition)."""
    from simulateur.accretion import run_accretion
    from simulateur.config import RandomStreams, make_config
    from simulateur.star import Star

    def accrete(**over):
        cfg = make_config("rapide", seed=3, verbose=False, n_embryos=12, accretion_sim_years=200.0, **over)
        rs = RandomStreams(cfg.seed)
        star = Star(cfg.star_mass, rs["star"])
        return run_accretion(cfg, cfg.star_mass, star.state(star.t_zams + 1.0).luminosity, rs["accretion"])

    libre = accrete()
    impose = accrete(moon_mass_ratio=0.0123, day_length_h=5.0, final_orbit_au=1.0, eccentricity=0.017)
    assert impose.mass_earth == libre.mass_earth
    assert impose.core_mass_fraction == libre.core_mass_fraction
    assert impose.water_mass_fraction == libre.water_mass_fraction
    assert impose.moon_mass_ratio == 0.0123
    assert impose.spin_period_h == 5.0
    assert impose.a_au == 1.0 and impose.eccentricity == 0.017


def test_surface_de_l_embryon_a_l_equilibre_radiatif():
    """Avant son premier impact géant, l'embryon garde eau et carbone dans ses roches : sa surface nue est à
    l'équilibre radiatif avec la jeune étoile (et non à une température fixée), et se refroidit quand l'étoile
    pâlit en se contractant."""
    from simulateur.config import make_config
    from simulateur.simulation import Simulation
    cfg = make_config("rapide", seed=100, verbose=False, n_embryos=12, accretion_sim_years=200.0, star_mass=1.0,
                      orbit_au=1.0, final_orbit_au=1.0)
    sim = Simulation(cfg, log=None)
    sim._setup_formation()
    gen = birth.birth_steps(sim.acc, sim.bulk, sim.star, sim.t_acc)
    b = next(gen)                                         # l'embryon, à la dispersion du disque
    assert b.t == birth.T_DISK and b.crust and b.p_c() == 0.0 and b.p_w() == 0.0
    asr, _ = b.absorbed(b.t)
    assert abs(b.T_s - (asr / SIGMA_SB) ** 0.25) < 0.5
    assert 200.0 < b.T_s < 290.0                          # à 1 UA autour du Soleil jeune : bien en dessous de 0 °C
    T0 = b.T_s
    b = next(gen)                                         # jusqu'au premier impact (rien ne change entre deux)
    while not b.last_impact:
        pre = b.T_s
        b = next(gen)
    if sim.star.state(b.t).luminosity < sim.star.state(birth.T_DISK).luminosity:
        assert pre < T0
    assert b.degassed and b.p_c() > 0.0                   # l'impact fond la surface : le carbone dégaze

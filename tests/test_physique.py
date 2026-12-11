"""Tests des modules physiques (grille, étoile, intérieur, climat, océan, atmosphère)."""

import numpy as np
import pytest

from simulateur.climate import Climate
from simulateur.constants import EARTH_OCEAN_VOLUME, M_EARTH, R_EARTH
from simulateur.grid import SphericalGrid
from simulateur.interior import Interior
from simulateur.ocean import OceanCirculation, solve_sea_level
from simulateur.star import Star


def test_grille_aire_totale():
    g = SphericalGrid(24, 48)
    assert g.area_unit.sum() == pytest.approx(4 * np.pi, rel=1e-10)
    assert g.weights.sum() == pytest.approx(1.0)


def test_laplacien_constant_nul():
    g = SphericalGrid(16, 32)
    assert np.abs(g.laplacian(np.full(g.shape, 3.0))).max() < 1e-9


def test_composantes_connexes_periodiques():
    g = SphericalGrid(8, 16)
    m = np.zeros(g.shape, dtype=bool)
    m[3, 0] = m[3, 15] = True          # voisines par la périodicité en longitude
    labels, sizes = g.label_components(m)
    assert len(sizes) == 1 and sizes[0] == 2


def test_soleil():
    s = Star(1.0)
    now = s.state(4570.0)
    assert now.luminosity == pytest.approx(1.0, rel=0.1)
    assert s.state(50.0).luminosity < 0.8          # Soleil jeune pâle
    assert s.t_ms < s.t_rgb_tip < s.t_wd
    assert s.state(s.t_rgb_tip - 1).radius > 50     # géante rouge
    assert s.state(s.t_wd + 100).phase == 5        # naine blanche


def test_etoile_massive_supernova():
    s = Star(15.0)
    assert s.massive
    assert s.state(s.t_end + 1).phase == 6


def test_interieur_terrestre():
    it = Interior(M_EARTH, R_EARTH, 0.32, 2600.0, 5200.0, 5e20)
    t = 0.0
    st = None
    while t < 4500.0:
        st = it.step(10.0, t, 288.0, True, 1.0)
        t += 10.0
    assert 1450 < st.T_mantle < 1800
    assert 0.03 < st.q_surface < 0.2
    assert st.regime == "mobile"


def test_climat_terre_et_emballement():
    g = SphericalGrid(24, 48)
    lat = np.degrees(g.LAT)
    ocean = ~((np.abs(lat) < 60) & (np.degrees(g.LON) % 120 < 40))
    elev = np.where(ocean, -4000.0, 500.0)
    cl = Climate(g, R_EARTH, 9.81)
    kw = dict(obliquity=23.4, ecc=0.017, rotation_period_h=24.0, elevation=elev, sea_level=0.0, ocean=ocean,
              vegetation=np.zeros(g.shape), p_ch4=1.8e-6, p_total=1.0, p_w_max=270.0, water_factor=1.0,
              max_iter=300)
    st = cl.solve(S=1361.0, p_co2=280e-6, **kw)
    assert 270.0 < st.T_mean < 305.0
    assert not st.runaway
    # plus de CO2 -> plus chaud
    st2 = Climate(g, R_EARTH, 9.81).solve(S=1361.0, p_co2=2800e-6, **kw)
    assert st2.T_mean > st.T_mean
    # une étoile beaucoup plus brillante fait bouillir les océans
    st3 = Climate(g, R_EARTH, 9.81).solve(S=2.2 * 1361.0, p_co2=280e-6, **kw)
    assert st3.runaway and st3.T_mean > 400.0


def test_saisons_resolues_restent_sur_l_equilibre_annuel():
    """Suivi mois par mois depuis l'équilibre annuel : la moyenne annuelle reste proche de cet équilibre, glace
    comprise (glace et neige suivent la moyenne de l'année écoulée, comme leur paramétrisation le suppose)."""
    from simulateur.constants import YEAR
    g = SphericalGrid(24, 48)
    ocean = np.ones(g.shape, bool)                             # planète océan, froide (beaucoup de glace)
    elev = np.full(g.shape, -4000.0)
    cl = Climate(g, R_EARTH, 9.81)
    kw = dict(S=1361.0 * 0.80, obliquity=23.4, ecc=0.017, rotation_period_h=24.0, elevation=elev, sea_level=0.0,
              ocean=ocean, vegetation=np.zeros(g.shape), p_co2=0.02, p_ch4=1e-6, p_total=1.0, p_w_max=270.0,
              water_factor=1.0)
    eq = cl.solve(max_iter=600, **kw)
    assert 0.1 < eq.ice_fraction < 0.6
    Ts, ice = [], []
    for k in range(12 * 5):
        st = cl.solve(max_iter=120, transient_dt_s=YEAR / 12, season=((k / 12) % 1.0, 1 / 12), **kw)
        Ts.append(st.T_mean)
        ice.append(st.ice_fraction)
    last = slice(48, 60)
    assert abs(np.mean(Ts[last]) - eq.T_mean) < 2.0, (np.mean(Ts[last]) - eq.T_mean)
    assert abs(np.mean(ice[last]) - eq.ice_fraction) < 0.05


def test_niveau_marin_conserve_le_volume():
    g = SphericalGrid(16, 32)
    rng = np.random.default_rng(0)
    elev = rng.normal(-2000, 2500, g.shape)
    area = g.area(R_EARTH)
    s = solve_sea_level(elev, area, EARTH_OCEAN_VOLUME)
    vol = (area * np.clip(s - elev, 0, None)).sum()
    assert vol == pytest.approx(EARTH_OCEAN_VOLUME, rel=1e-6)


def test_gyres_oceaniques():
    g = SphericalGrid(32, 64)
    lon = np.degrees(g.LON)
    land = ((lon > 60) & (lon < 100)) & (np.abs(g.LAT) < np.radians(70))
    oc = OceanCirculation(g, R_EARTH, 24.0)
    st = oc.solve(~land, 30.0, 1.0, iters=1500)
    assert np.isfinite(st.psi).all()
    assert 1.0 < st.gyre_sv < 500.0
    # intensification à l'ouest du bassin (courant de bord ouest), à 30°N
    j = g.cell_of_latlon(30, 0)[0]
    v = st.v[j]
    east_of_land = np.flatnonzero((lon[j] > 100) & (lon[j] < 140))
    west_of_land = np.flatnonzero((lon[j] > 20) & (lon[j] < 60))
    assert np.abs(v[east_of_land]).max() > np.abs(v[west_of_land]).max()

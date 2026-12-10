"""Tests des plaques mues par les forces, de la convection du manteau et du chauffage de marée."""

import numpy as np

from simulateur import mantle
from simulateur.constants import AU, M_EARTH, M_SUN, R_EARTH
from simulateur.grid import SphericalGrid


def _two_plates(g):
    """Deux plaques séparées par le méridien 0/180 : est (pid 1) et ouest (pid 0)."""
    lon = g.LON.ravel()
    return np.where(np.sin(lon) > 0, 1, 0).astype(np.int32)


def test_la_traction_des_panneaux_tire_la_plaque_vers_la_fosse():
    g = SphericalGrid(24, 48)
    pid = _two_plates(g)
    cont = np.zeros(g.size, dtype=bool)
    birth = np.zeros(g.size)                          # croûte de même âge : pas de poussée des dorsales
    # une fosse le long du méridien 90° E, du côté de la plaque 1 : la plaque 1 y plonge
    lon = np.degrees(g.LON.ravel())
    trench = np.flatnonzero((np.abs(lon - 180.0) < 4.0) & (np.abs(np.degrees(g.LAT.ravel())) < 50))
    trenches = [(1, int(c), 80.0) for c in trench]
    om = mantle.plate_rotations(g, R_EARTH, pid, [0, 1], cont, birth, 100.0, trenches, [], np.zeros((g.size, 3)))
    r = g.xyz_flat
    m1 = pid == 1
    v = np.cross(om[1], r[m1]) * R_EARTH
    # la plaque 1 se dirige vers la fosse (vers 180° de longitude, soit vers l'ouest dans sa moitié est)
    east = mantle.tangent_basis(g)[0][m1]
    near = (np.abs(lon[m1] - 150.0) < 20.0) & (np.abs(np.degrees(g.LAT.ravel()[m1])) < 30)
    assert (v[near] * east[near]).sum(axis=1).mean() > 0
    assert np.linalg.norm(om[0]) < 0.05 * np.linalg.norm(om[1])        # la plaque sans fosse bouge à peine
    # vitesse plausible (quelques cm/an) avant même la normalisation par le flux de chaleur
    v_cm = mantle.rms_speed(g, R_EARTH, pid, om) * 3.15576e7 * 100
    assert 0.5 < v_cm < 50.0


def test_la_poussee_des_dorsales_ecarte_les_plaques():
    g = SphericalGrid(24, 48)
    pid = _two_plates(g)
    cont = np.zeros(g.size, dtype=bool)
    lon = g.LON.ravel()
    # dorsale le long du méridien 0 : la croûte vieillit en s'en éloignant, des deux côtés
    dist = np.degrees(np.abs(np.arctan2(np.sin(lon), np.cos(lon))))
    birth = 100.0 - dist / 180.0 * 100.0
    om = mantle.plate_rotations(g, R_EARTH, pid, [0, 1], cont, birth, 100.0, [], [], np.zeros((g.size, 3)))
    r = g.xyz_flat
    east = mantle.tangent_basis(g)[0]
    at_ridge = (np.degrees(np.abs(np.arctan2(np.sin(lon), np.cos(lon)))) < 20) & (np.abs(g.LAT.ravel()) < 0.5)
    v_e = [(np.cross(om[k], r[(pid == k) & at_ridge]) * east[(pid == k) & at_ridge]).sum(axis=1).mean() for k in (0, 1)]
    assert v_e[1] > 0 > v_e[0]                       # la plaque est part vers l'est, l'ouest vers l'ouest


def test_un_supercontinent_rechauffe_le_manteau_sous_lui():
    g = SphericalGrid(24, 48)
    m = mantle.Mantle(g, R_EARTH)
    cont = (np.degrees(g.LAT.ravel()) > 20)          # un grand continent au nord
    trench = np.flatnonzero(np.abs(np.degrees(g.LAT.ravel()) + 30) < 4)   # des fosses au sud
    for _ in range(75):                              # 150 Ma, la durée de vie typique d'un supercontinent
        m.step(2.0, cont, trench)
    th = m.theta.ravel()
    assert th[cont].mean() > 30.0 > 0.0 > th[trench].mean()
    assert th.max() > mantle.THETA_RIFT              # assez pour fendre le continent
    # le manteau s'écoule du chaud vers le froid, sous la lithosphère
    u = m.flow()
    north = mantle.tangent_basis(g)[1]
    mid = np.abs(np.degrees(g.LAT.ravel())) < 10
    assert (u[mid] * north[mid]).sum(axis=1).mean() < 0


def test_chauffage_de_maree():
    # la Terre : marées solaires négligeables (< 1 GW) ; orbite quasi figée
    P, de = mantle.tidal_heating(M_SUN, AU, 0.0167, 2 * np.pi / 86400, M_EARTH, R_EARTH, 1e21)
    assert P < 1e9 and abs(de) * 3.15e16 < 1e-6
    # planète proche d'une naine rouge, orbite un peu excentrique : chaleur de marée >> chaleur radioactive
    P2, de2 = mantle.tidal_heating(0.2 * M_SUN, 0.03 * AU, 0.05, 2 * np.pi / (4.2 * 86400), M_EARTH, R_EARTH, 1e21)
    assert P2 > 5e13 and de2 < 0
    # un manteau de Maxwell dissipe le plus quand η ω est de l'ordre de μ : pic de Im(k₂)
    rho, gg = 5500.0, 9.8
    etas = 10.0 ** np.arange(14, 24, 0.25)
    k = [mantle.im_k2(1e-5, e, rho, gg, R_EARTH) for e in etas]
    peak = etas[int(np.argmax(k))]
    assert 1e14 < peak < 1e17
    # pas de chauffage d'excentricité sur une orbite circulaire, ni de marée semi-diurne en rotation synchrone
    n = np.sqrt(6.674e-11 * M_SUN / AU ** 3)
    P0, _ = mantle.tidal_heating(M_SUN, AU, 0.0, n, M_EARTH, R_EARTH, 1e19)
    assert P0 == 0.0

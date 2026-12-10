"""Manteau et forces sur les plaques : convection de grande échelle, équilibre des moments, chauffage de marée.

**Convection du manteau de bas degré.** Le manteau supérieur est décrit par un champ d'anomalie de température
θ (K) sous la lithosphère, qui évolue selon trois causes physiques :

* **isolation par les continents** : un grand continent (une croûte épaisse qui ne plonge pas) freine la perte
  de chaleur du manteau sous lui ; θ y monte de ~1 K/Ma, jusqu'à ~100 à 200 K sous un supercontinent
  (Gurnis 1988 ; Lowman et Jarvis 1993 ; Coltice et al. 2007) ;
* **panneaux plongeants** : la lithosphère froide qui s'enfonce aux fosses refroidit le manteau (descentes) ;
* **panaches** : la chaleur du noyau monte en panaches (points chauds) qui réchauffent le manteau sous la
  lithosphère ; leur nombre suit le flux de chaleur du noyau (`tectonics.py`) ;
* **mélange convectif** : diffusion (filtre des petites échelles, il ne reste que les grandes longueurs d'onde)
  et retour à l'équilibre en ~200 Ma (temps de renouvellement du manteau supérieur).

Sous les anomalies chaudes, le manteau remonte et s'étale vers les zones froides : la vitesse à la base de la
lithosphère est u = −K ∇θ (K ≈ 3 × 10⁻⁵ m²/(s K), soit quelques cm/an pour 100 K sur 3000 km).

**Plaques mues par les forces** (Forsyth et Uyeda 1975 ; Conrad et Lithgow-Bertelloni 2002). Pour chaque plaque
rigide, la somme des moments des forces est nulle (les plaques n'ont pas d'inertie à ces échelles) :

* **traction des panneaux** (le moteur principal) : à chaque fosse, la plaque qui plonge est tirée vers la fosse,
  ~10¹³ N par mètre de fosse pour une lithosphère de 80 Ma, ∝ √âge (épaisseur de la lithosphère) ;
* **poussée des dorsales** : la lithosphère océanique qui refroidit en s'éloignant de la dorsale glisse vers le
  large ; force volumique ∝ pente du fond océanique (profondeur 2,6 km + 0,345 √âge), ~3 × 10¹² N/m au total ;
* **frottement à la base** : −η_b (v − u_manteau), plus fort sous les continents (racines épaisses, ×5) ;
  quand le manteau s'écoule plus vite que la plaque, il l'entraîne ;
* **résistance des collisions** : là où deux continents se heurtent, le frottement est multiplié par 20 ;
* **frottement sur les bords** (failles transformantes, fosses) : ×4 sur les cellules de bord, ce qui freine
  surtout les petites plaques.

Les forces motrices ne dépendent pas de la vitesse : le moment total donne directement le vecteur rotation de
chaque plaque (pôle d'Euler et vitesse angulaire), en résolvant un système 3 × 3. La vitesse moyenne de toutes
les plaques est ensuite celle que fixe le flux de chaleur du manteau (couche limite, `interior.py`) : l'équilibre
des forces répartit le mouvement entre les plaques, le bilan d'énergie fixe son ampleur.

**Chauffage de marée** (Peale et al. 1979 ; Segatz et al. 1988 ; Henning et al. 2009). Un manteau de Maxwell
(rigidité μ = 6 × 10¹⁰ Pa, viscosité de `interior.py`) a une réponse dissipative
Im(k₂) = 57 η ω / (4 ρ g R [1 + (1 + 19 μ / (2 ρ g R))² (η ω / μ)²]). L'excentricité de l'orbite dissipe
Ė = (21/2) Im(k₂) (n R)⁵ e² / G et décroît (de/dt = −(21/2) Im(k₂) (M★/M)(R/a)⁵ n e) ; une planète qui ne
tourne pas en synchronisme dissipe aussi la marée semi-diurne, Ė = (3/2) Im(k₂) G M★² R⁵ / a⁶ |Ω − n|. Négligeable
pour une planète comme la Terre (< 1 GW), ce chauffage domine pour une planète proche d'une étoile peu massive.
"""

from __future__ import annotations

import numpy as np

from .constants import G

# --- convection du manteau
H_INSULATION = 1.0           # réchauffement sous un grand continent [K/Ma]
S_SLAB = 2.0                 # refroidissement aux fosses [K/Ma]
TAU_MIX = 200.0              # retour à l'équilibre par mélange convectif [Ma]
H_PLUME = 6.0                # réchauffement sous un panache d'intensité moyenne [K/Ma] (avant lissage)
K_FLOW = 3.0e-5              # vitesse du manteau par gradient de température [m²/(s K)]
THETA_RIFT = 80.0            # anomalie chaude sous une plaque qui la fait se rompre [K]
# --- forces sur les plaques
SLAB_PULL = 1.0e13           # traction d'un panneau de 80 Ma par mètre de fosse [N/m]
RIDGE_PUSH = 8.7e8           # force volumique par unité de pente du fond océanique [N/m³] (~3e12 N/m au total)
ETA_BASAL = 6.0e14           # frottement à la base d'une plaque océanique [N s/m³] (~1 MPa à 5 cm/an)
KEEL = 5.0                   # facteur de frottement sous les continents (racines)
COLLISION = 20.0             # facteur de frottement dans une zone de collision continentale
EDGE = 4.0                   # facteur de frottement sur les bords d'une plaque
# --- marées
RIGIDITY = 6.0e10            # rigidité du manteau [Pa]


def tangent_basis(grid):
    """Vecteurs unitaires est et nord de chaque cellule (C × 3)."""
    lat, lon = grid.LAT.ravel(), grid.LON.ravel()
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=1)
    return east, north


class Mantle:
    """Anomalie de température du manteau supérieur sous la lithosphère, et son écoulement."""

    def __init__(self, grid, radius_m):
        self.grid = grid
        self.R = radius_m
        self.theta = np.zeros(grid.shape)
        self.east, self.north = tangent_basis(grid)

    def step(self, dt, cont, trench_cells, plumes=()):
        """``plumes`` : (cellule, intensité) des panaches qui montent de la limite noyau-manteau."""
        g = self.grid
        cover = g.smooth(cont.reshape(g.shape).astype(float), n=6)        # continent à ~1500 km à la ronde
        insul = np.clip((cover - 0.3) / 0.7, 0.0, 1.0)
        slab = np.zeros(g.size)
        if len(trench_cells):
            slab[np.asarray(trench_cells, dtype=int)] = 1.0
        slab = g.smooth(slab.reshape(g.shape), n=3)
        if slab.max() > 0:
            slab /= slab.max()
        plume = np.zeros(g.size)
        for cell, strength in plumes:
            plume[int(cell)] += strength / 0.2
        plume = g.smooth(plume.reshape(g.shape), n=2)
        th = self.theta + dt * (H_INSULATION * insul - S_SLAB * slab + H_PLUME * plume)
        th *= np.exp(-dt / TAU_MIX)
        th = g.smooth(th, n=int(np.clip(round(0.5 * dt), 1, 10)))        # mélange : grandes échelles seules
        th -= float((th * g.weights).sum() / g.weights.sum())
        self.theta = th

    def flow(self):
        """Vitesse du manteau à la base de la lithosphère [m/s] (C × 3), du chaud vers le froid."""
        gx, gy = self.grid.gradient(self.theta, self.R)
        return -K_FLOW * (gx.ravel()[:, None] * self.east + gy.ravel()[:, None] * self.north)


def plate_rotations(grid, radius_m, plate_id, pids, cont, birth, t, trenches, collision_cells, u_mantle):
    """Vecteur rotation [rad/s] de chaque plaque par l'équilibre des moments (avant normalisation).

    ``trenches`` : liste de (plaque qui plonge, cellule de la fosse, âge de la lithosphère qui plonge)."""
    g = grid
    R = radius_m
    C = g.size
    r = g.xyz_flat
    A = g.area(R).ravel()
    east, north = tangent_basis(g)
    # poussée des dorsales : vers les fonds plus profonds (plus vieux), sur la croûte océanique seulement
    age = np.clip(t - birth, 0.0, 200.0)
    depth = (2600.0 + 345.0 * np.sqrt(age)).reshape(g.shape)
    gx, gy = g.gradient(depth, R)
    f_rp = RIDGE_PUSH * (gx.ravel()[:, None] * east + gy.ravel()[:, None] * north)
    f_rp[cont] = 0.0
    F = f_rp * A[:, None]                                                  # N par cellule
    # frottement à la base
    eta = np.where(cont, ETA_BASAL * KEEL, ETA_BASAL)
    # frottement sur les bords (failles transformantes, zones de fosse) : il pèse d'autant plus que la plaque
    # est petite, ce qui empêche les microplaques de s'emballer
    pid2 = plate_id.reshape(g.shape)
    edge = np.zeros(g.shape, dtype=bool)
    for sh in (g.shift_east, g.shift_west, g.shift_north, g.shift_south):
        edge |= sh(pid2) != pid2
    eta = np.where(edge.ravel(), eta * EDGE, eta)
    if len(collision_cells):
        coll = np.zeros(C, dtype=bool)
        coll[np.asarray(collision_cells, dtype=int)] = True
        coll = g.dilate(coll.reshape(g.shape), 1).ravel()
        eta = np.where(coll, eta * COLLISION, eta)
    drive = R * np.cross(r, F + (eta * A)[:, None] * u_mantle)              # moments par cellule [N m]
    # traction des panneaux : à la fosse, vers l'extérieur de la plaque qui plonge
    slab_torque = {pid: np.zeros(3) for pid in pids}
    if trenches:
        width = R * g.dlat
        by_plate = {}
        for pid, cell, a in trenches:
            if pid in slab_torque:
                by_plate.setdefault(pid, []).append((cell, a))
        for pid, items in by_plate.items():
            m = g.smooth((plate_id == pid).reshape(g.shape).astype(float), n=2)
            mx, my = g.gradient(m, R)
            cells = np.array([c for c, _ in items], dtype=int)
            ages = np.array([a for _, a in items])
            out = -(mx.ravel()[cells, None] * east[cells] + my.ravel()[cells, None] * north[cells])
            norm = np.linalg.norm(out, axis=1)
            ok = norm > 0
            out[ok] /= norm[ok, None]
            mag = SLAB_PULL * np.minimum(np.sqrt(np.clip(ages, 0.0, None) / 80.0), 1.5) * width
            slab_torque[pid] = R * np.cross(r[cells], out * mag[:, None]).sum(axis=0)
    omegas = {}
    for pid in pids:
        m = plate_id == pid
        if not m.any():
            continue
        w = eta[m] * A[m]
        rr = r[m]
        M = R * R * (w.sum() * np.eye(3) - (rr * w[:, None]).T @ rr)
        b = drive[m].sum(axis=0) + slab_torque[pid]
        try:
            omegas[pid] = np.linalg.solve(M, b)
        except np.linalg.LinAlgError:
            omegas[pid] = np.zeros(3)
    return omegas


def rms_speed(grid, radius_m, plate_id, omegas):
    """Vitesse moyenne quadratique des plaques en surface [m/s]."""
    r = grid.xyz_flat
    A = grid.area(radius_m).ravel()
    v2 = np.zeros(grid.size)
    for pid, w in omegas.items():
        m = plate_id == pid
        v = np.cross(np.broadcast_to(w, (int(m.sum()), 3)), r[m]) * radius_m
        v2[m] = (v * v).sum(axis=1)
    return float(np.sqrt((v2 * A).sum() / A.sum()))


# ------------------------------------------------------------------------------------------ marées
def im_k2(freq, eta, rho, g, R, mu=RIGIDITY):
    """Partie imaginaire du nombre de Love k₂ d'un corps de Maxwell homogène à la fréquence ``freq`` [rad/s]."""
    if freq <= 0 or eta <= 0:
        return 0.0
    beta = rho * g * R
    x = eta * freq / mu
    return 57.0 * eta * freq / (4.0 * beta * (1.0 + (1.0 + 19.0 * mu / (2.0 * beta)) ** 2 * x * x))


def tidal_heating(M_star_kg, a_m, ecc, spin_rad_s, M_kg, R_m, eta):
    """Puissance dissipée par les marées de l'étoile dans le manteau [W], et de/dt [1/s]."""
    n = np.sqrt(G * M_star_kg / a_m ** 3)
    rho = M_kg / (4.0 / 3.0 * np.pi * R_m ** 3)
    g = G * M_kg / R_m ** 2
    k_ecc = im_k2(n, eta, rho, g, R_m)
    P_ecc = 10.5 * k_ecc * (n * R_m) ** 5 * ecc ** 2 / G
    de_dt = -10.5 * k_ecc * (M_star_kg / M_kg) * (R_m / a_m) ** 5 * n * ecc
    dw = abs(spin_rad_s - n)
    P_spin = 1.5 * im_k2(2.0 * dw, eta, rho, g, R_m) * G * M_star_kg ** 2 * R_m ** 5 / a_m ** 6 * dw
    return float(P_ecc + P_spin), float(de_dt)

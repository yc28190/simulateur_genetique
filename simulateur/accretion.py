"""Phase 1 : accrétion de la planète par collisions d'embryons planétaires (N-corps).

Intégrateur « kick-drift-kick » (saute-mouton, symplectique) en unités
UA / an / M☉ (G = 4π²), étoile fixe au centre, gravité mutuelle adoucie.
Les collisions sont des fusions parfaites conservant la quantité de mouvement.

Pour rendre le calcul faisable en quelques secondes, les rayons des corps sont
artificiellement grossis d'un facteur ``f`` (technique classique dite du
« radius enhancement ») : les collisions sont beaucoup plus fréquentes. Le temps
physique équivalent est estimé par ``t_phys ≈ C · f² · t_sim`` (le taux de
collision géométrique croît comme f² ; C est calé pour que l'étape des impacts
géants dure ~10^8 ans, comme dans le Système solaire).

On part de la phase « oligarchique » : quelques dizaines d'embryons de la taille
de Mars, tels qu'ils existent après la croissance rapide des planétésimaux.

Chaque embryon porte une composition (fraction de fer, fraction d'eau) qui
dépend de sa distance d'origine : quelques embryons riches en eau venus de
l'au-delà de la ligne des glaces (orbites excentriques, comme diffusés par une
planète géante) peuvent apporter des océans... ou pas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import AU, M_EARTH, M_SUN, G as G_SI

G_AU = 4.0 * np.pi ** 2          # UA^3 / (M☉ an^2)
# t_phys = C · f² · t_sim ; C calé pour que l'étape des impacts géants dure ~10^8 ans
TIME_CALIBRATION = 4.5


@dataclass
class Collision:
    t_sim: float
    m_target: float      # masses terrestres
    m_impactor: float
    v_impact: float      # km/s
    v_esc: float         # km/s
    a: float             # UA (position radiale)
    energy: float        # J (énergie cinétique relative)
    participants: tuple = ()


@dataclass
class AccretionResult:
    mass_earth: float
    core_mass_fraction: float
    water_mass_fraction: float
    a_au: float
    eccentricity: float
    inclination: float
    duration_myr: float
    spin_period_h: float
    obliquity_deg: float
    moon_mass_ratio: float           # 0 si pas de lune
    giant_impacts: list = field(default_factory=list)   # collisions subies par la planète (impacteur > 5 %)
    collisions: list = field(default_factory=list)      # toutes les collisions subies par la planète
    time_scale_myr: float = 0.0                         # Ma physiques par année simulée (t_phys = C f² t_sim)
    n_collisions_total: int = 0
    siblings: list = field(default_factory=list)       # autres corps survivants (masse, a, e)
    snapshots: list = field(default_factory=list)      # (t, x, y, masse) pour visualisation
    initial_disk_mass: float = 0.0
    n_wet_embryos: int = 0
    accreted_wet: int = 0
    mantle_stripping: float = 0.0


def _embryo_radius_au(m_msun, rho=4000.0):
    m = m_msun * M_SUN
    r = (3.0 * m / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    return r / AU


def _kepler_state(a, e, inc, rng, M_star):
    """Positions/vitesses cartésiennes pour des orbites képlériennes aléatoires."""
    n = len(a)
    Om = rng.uniform(0, 2 * np.pi, n)
    w = rng.uniform(0, 2 * np.pi, n)
    Mmean = rng.uniform(0, 2 * np.pi, n)
    E = Mmean.copy()
    for _ in range(30):
        E = E - (E - e * np.sin(E) - Mmean) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    mu = G_AU * M_star
    p = a * (1 - e ** 2)
    # dans le plan orbital
    xo = r * np.cos(nu)
    yo = r * np.sin(nu)
    vxo = -np.sqrt(mu / p) * np.sin(nu)
    vyo = np.sqrt(mu / p) * (e + np.cos(nu))
    cO, sO, cw, sw, ci, si = np.cos(Om), np.sin(Om), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
    R11 = cO * cw - sO * sw * ci
    R12 = -cO * sw - sO * cw * ci
    R21 = sO * cw + cO * sw * ci
    R22 = -sO * sw + cO * cw * ci
    R31 = sw * si
    R32 = cw * si
    x = np.stack([R11 * xo + R12 * yo, R21 * xo + R22 * yo, R31 * xo + R32 * yo], axis=1)
    v = np.stack([R11 * vxo + R12 * vyo, R21 * vxo + R22 * vyo, R31 * vxo + R32 * vyo], axis=1)
    return x, v


def _orbital_elements(x, v, M_star):
    mu = G_AU * M_star
    r = np.linalg.norm(x, axis=1)
    v2 = (v ** 2).sum(axis=1)
    energy = 0.5 * v2 - mu / r
    a = -mu / (2 * energy)
    h = np.cross(x, v)
    hn = np.linalg.norm(h, axis=1)
    e = np.sqrt(np.maximum(0.0, 1 + 2 * energy * hn ** 2 / mu ** 2))
    inc = np.arccos(np.clip(h[:, 2] / np.maximum(hn, 1e-30), -1, 1))
    return a, e, inc


def run_accretion(cfg, star_mass: float, star_lum_zams: float, rng: np.random.Generator,
                  log=None) -> AccretionResult:
    a0 = cfg.orbit_au
    f_infl = cfg.accretion_inflation
    N = int(cfg.n_embryos)
    M_star = star_mass

    # Masse solide du disque interne (masses terrestres)
    if cfg.disk_mass_earth is not None:
        disk_mass = float(cfg.disk_mass_earth)
    else:
        disk_mass = float(np.clip(rng.lognormal(np.log(2.4), 0.35), 1.0, 6.0)) * star_mass ** 0.8

    # Embryons secs du disque interne : Σ ∝ r^-1.5 -> dm ∝ r^-0.5 dr
    r_in, r_out = 0.45 * a0, 1.75 * a0
    u = rng.uniform(0, 1, N)
    a = (u * (np.sqrt(r_out) - np.sqrt(r_in)) + np.sqrt(r_in)) ** 2
    mass_e = rng.lognormal(0.0, 0.35, N)
    mass_e *= disk_mass / mass_e.sum()
    # orbites déjà excitées (après dissipation du gaz) et disque mince
    e = np.clip(rng.rayleigh(0.06, N), 0.0, 0.3)
    inc = np.abs(rng.rayleigh(0.0015, N))
    water = 10 ** rng.uniform(-4.2, -3.2, N)
    cmf = np.clip(rng.normal(0.32, 0.025, N) + 0.06 * (a0 - a) / a0, 0.15, 0.6)

    # Embryons riches en eau, diffusés depuis l'au-delà de la ligne des glaces
    snow_line = 2.7 * np.sqrt(star_lum_zams)
    n_wet = int(rng.poisson(2.5))
    if n_wet > 0:
        a_w = rng.uniform(max(1.8 * a0, snow_line * 0.8), max(3.2 * a0, snow_line * 1.4), n_wet)
        q_target = rng.uniform(0.5 * a0, 1.3 * a0, n_wet)            # périhélie visé
        e_w = np.clip(1 - q_target / a_w, 0.05, 0.85)
        m_w = rng.uniform(0.005, 0.03, n_wet)
        a = np.concatenate([a, a_w])
        e = np.concatenate([e, e_w])
        inc = np.concatenate([inc, np.abs(rng.rayleigh(0.002, n_wet))])
        mass_e = np.concatenate([mass_e, m_w])
        water = np.concatenate([water, rng.uniform(0.01, 0.08, n_wet)])
        cmf = np.concatenate([cmf, rng.uniform(0.15, 0.25, n_wet)])
    Ntot = len(a)
    wet_flag = np.zeros(Ntot, dtype=bool)
    wet_flag[N:] = True

    m = mass_e * M_EARTH / M_SUN               # en M☉
    x, v = _kepler_state(a, e, inc, rng, M_star)
    R_phys = _embryo_radius_au(m)
    ids = np.arange(Ntot)
    histories = {i: [] for i in range(Ntot)}   # indices de collisions subies par chaque corps
    wet_hist = {i: int(wet_flag[i]) for i in range(Ntot)}
    stripping = {i: 0.0 for i in range(Ntot)}
    collisions: list[Collision] = []
    eps2 = (1e-4) ** 2

    def accel(x, m):
        r = np.sqrt((x * x).sum(axis=1))
        acc = -G_AU * M_star * x / (r * r * r)[:, None]
        d = x[None, :, :] - x[:, None, :]
        r2 = (d * d).sum(axis=2) + eps2
        w = m[None, :] / (r2 * np.sqrt(r2))
        np.fill_diagonal(w, 0.0)
        acc += G_AU * (w[:, :, None] * d).sum(axis=1)
        return acc

    t = 0.0
    t_end = cfg.accretion_sim_years
    snap_times = list(np.linspace(0, t_end, 6))
    snapshots = []
    acc = accel(x, m)
    last_collision_t = 0.0
    step = 0
    dt = (r_in ** 1.5) * M_star ** -0.5 / 25.0
    while t < t_end:
        if snap_times and t >= snap_times[0]:
            snapshots.append((t, x[:, 0].copy(), x[:, 1].copy(), m.copy() * M_SUN / M_EARTH))
            snap_times.pop(0)
        v += 0.5 * dt * acc
        x_old = x.copy()
        x += dt * v
        t += dt
        step += 1

        # --- détection de collisions (approche minimale pendant le pas)
        Rc = f_infl * R_phys
        d0 = x_old[None, :, :] - x_old[:, None, :]
        dv = v[None, :, :] - v[:, None, :]
        dv2 = (dv ** 2).sum(axis=2) + 1e-30
        tstar = np.clip(-(d0 * dv).sum(axis=2) / dv2, 0.0, dt)
        dmin = d0 + dv * tstar[..., None]
        dmin2 = (dmin ** 2).sum(axis=2)
        rsum = Rc[:, None] + Rc[None, :]
        hit = dmin2 < rsum ** 2
        np.fill_diagonal(hit, False)
        merged = False
        if hit.any():
            pairs = np.argwhere(np.triu(hit))
            order = np.argsort(dmin2[pairs[:, 0], pairs[:, 1]])
            dead = set()
            for k in order:
                i, j = pairs[k]
                if i in dead or j in dead:
                    continue
                if m[j] > m[i]:
                    i, j = j, i
                mi, mj = m[i], m[j]
                mt = mi + mj
                vrel = np.linalg.norm(v[i] - v[j]) * AU / 3.15576e7 / 1e3      # km/s
                Mi_kg, Mj_kg = mi * M_SUN, mj * M_SUN
                Ri_m = R_phys[i] * AU
                Rj_m = R_phys[j] * AU
                vesc = np.sqrt(2 * G_SI * (Mi_kg + Mj_kg) / (Ri_m + Rj_m)) / 1e3
                vimp = np.sqrt(vrel ** 2 + vesc ** 2)
                mu_red = Mi_kg * Mj_kg / (Mi_kg + Mj_kg)
                energy = 0.5 * mu_red * (vimp * 1e3) ** 2
                rpos = float(np.linalg.norm(x[i]))
                col = Collision(t, mi * M_SUN / M_EARTH, mj * M_SUN / M_EARTH, vimp, vesc, rpos, energy,
                                (int(ids[i]), int(ids[j])))
                collisions.append(col)
                cidx = len(collisions) - 1
                # arrachement du manteau lors des impacts très énergétiques
                strip = 0.0
                if mj / mi > 0.05 and vimp > 1.8 * vesc:
                    strip = min(0.35, 0.15 * (vimp / vesc - 1.8) * (mj / mi) / 0.2)
                water_new = (water[i] * mi + water[j] * mj) / mt
                cmf_new = (cmf[i] * mi + cmf[j] * mj) / mt
                mt_after = mt
                if strip > 0:
                    mantle = mt * (1 - cmf_new - water_new)
                    lost = strip * mantle
                    mt_after = mt - lost
                    cmf_new = cmf_new * mt / mt_after
                    water_new = water_new * mt / mt_after * (1 - strip)
                # l'impact géant chauffe et dégaze une partie de l'eau
                if vimp > 1.2 * vesc:
                    water_new *= 0.85
                x[i] = (mi * x[i] + mj * x[j]) / mt
                v[i] = (mi * v[i] + mj * v[j]) / mt
                m[i] = mt_after
                water[i] = water_new
                cmf[i] = cmf_new
                R_phys[i] = _embryo_radius_au(m[i])
                hi = ids[i]
                histories[hi] = histories[hi] + histories[ids[j]] + [cidx]
                wet_hist[hi] += wet_hist[ids[j]]
                stripping[hi] = max(stripping[hi], strip, stripping[ids[j]])
                dead.add(j)
                merged = True
            keep = np.array([k not in dead for k in range(len(m))])
            x, v, m, water, cmf, R_phys, ids = (x[keep], v[keep], m[keep], water[keep],
                                                 cmf[keep], R_phys[keep], ids[keep])
            last_collision_t = t

        # corps éjectés ou tombés sur l'étoile
        r = np.sqrt((x ** 2).sum(axis=1))
        keep = (r > 0.08 * a0) & (r < 30.0 * a0)
        if not keep.all():
            x, v, m, water, cmf, R_phys, ids = (x[keep], v[keep], m[keep], water[keep],
                                                 cmf[keep], R_phys[keep], ids[keep])
            merged = True

        acc = accel(x, m)
        v += 0.5 * dt * acc
        # arrêt anticipé : peu de corps et plus de collision depuis longtemps
        if len(m) <= 4 and t - last_collision_t > 0.3 * t_end:
            break
        if len(m) <= 1:
            break

    snapshots.append((t, x[:, 0].copy(), x[:, 1].copy(), m.copy() * M_SUN / M_EARTH))

    a_f, e_f, i_f = _orbital_elements(x, v, M_star)
    m_earth = m * M_SUN / M_EARTH
    # la planète « héroïne » : un gros corps proche de l'orbite visée (le plus massif
    # de tous se trouve souvent plus près de l'étoile, où le disque est plus dense)
    score = m_earth * np.exp(-(np.log(np.maximum(a_f, 1e-3) / a0) / 0.35) ** 2)
    k = int(np.argmax(np.where(np.isfinite(score), score, -1.0)))
    hero = ids[k]
    hero_cols = [collisions[c] for c in sorted(histories[hero])]
    giant = [c for c in hero_cols if c.m_impactor / max(c.m_target, 1e-9) > 0.05]

    # rotation et lune : déterminées par le dernier impact géant
    M_kg = m[k] * M_SUN
    R_m = R_phys[k] * AU
    omega_break = np.sqrt(G_SI * M_kg / R_m ** 3)
    if giant:
        last = giant[-1]
        b = np.sqrt(rng.uniform(0.05, 1.0))
        Mi = last.m_impactor * M_EARTH
        Rsum = R_m * (1 + (last.m_impactor / max(m_earth[k], 1e-9)) ** (1 / 3))
        Lspin = Mi * last.v_impact * 1e3 * b * Rsum * 0.3
        omega = min(Lspin / (0.33 * M_kg * R_m ** 2), 0.9 * omega_break)
        ratio = last.m_impactor / last.m_target
        moon = 0.0
        if rng.uniform() < 0.55 and b > 0.4:
            moon = float(np.clip(rng.uniform(0.004, 0.025) * np.sqrt(ratio / 0.1), 0.001, 0.04))
    else:
        omega = rng.uniform(0.1, 0.5) * omega_break
        moon = 0.0
    omega = float(np.clip(omega, 2 * np.pi / (60 * 3600.0), 2 * np.pi / (3.5 * 3600.0)))
    spin_h = 2 * np.pi / omega / 3600.0
    if cfg.obliquity_deg is not None:
        obliquity = float(cfg.obliquity_deg)
    else:
        obliquity = float(np.degrees(np.arccos(rng.uniform(-1, 1))))
        if obliquity > 90:   # rotation rétrograde : on garde l'angle à l'axe orbital
            obliquity = 180.0 - obliquity

    t_last = hero_cols[-1].t_sim if hero_cols else t
    duration_myr = TIME_CALIBRATION * f_infl ** 2 * t_last / 1e6
    siblings = [(float(m_earth[j]), float(a_f[j]), float(e_f[j])) for j in range(len(m)) if j != k]
    siblings.sort(key=lambda s: -s[0])

    wf = water[k] if cfg.water_mass_fraction is None else cfg.water_mass_fraction
    # conditions initiales imposées par l'utilisateur : elles remplacent le résultat de l'accrétion APRÈS les
    # tirages aléatoires, pour que la même graine donne la même planète (masse, composition, impacts)
    if cfg.moon_mass_ratio is not None:
        moon = float(max(cfg.moon_mass_ratio, 0.0))
    if cfg.day_length_h is not None:
        spin_h = float(cfg.day_length_h)
    a_hero = float(a_f[k]) if cfg.final_orbit_au is None else float(cfg.final_orbit_au)
    e_hero = float(min(e_f[k], 0.6)) if cfg.eccentricity is None else float(cfg.eccentricity)
    res = AccretionResult(
        mass_earth=float(m_earth[k]),
        core_mass_fraction=float(cmf[k]),
        water_mass_fraction=float(wf),
        a_au=a_hero,
        eccentricity=e_hero,
        inclination=float(i_f[k]),
        duration_myr=float(duration_myr),
        spin_period_h=float(spin_h),
        obliquity_deg=obliquity,
        moon_mass_ratio=float(moon),
        giant_impacts=giant,
        collisions=list(hero_cols),
        time_scale_myr=float(TIME_CALIBRATION * f_infl ** 2 / 1e6),
        n_collisions_total=len(collisions),
        siblings=siblings,
        snapshots=snapshots,
        initial_disk_mass=disk_mass,
        n_wet_embryos=n_wet,
        accreted_wet=wet_hist[hero],
        mantle_stripping=float(stripping[hero]),
    )
    if log:
        log(f"Accrétion : {len(collisions)} collisions, {len(m)} corps survivants, "
            f"planète de {res.mass_earth:.2f} M⊕ à {res.a_au:.2f} UA")
    return res

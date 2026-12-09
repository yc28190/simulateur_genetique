"""Forme des organismes et physique de leurs organes.

Un organisme a un **plan du corps** :

* un **tronc** ellipsoïdal : longueur / largeur (allongement, de 1 à 20) et hauteur / largeur
  (aplatissement), dont le volume est celui de ses cellules moins celui de ses organes ;
* une liste d'**organes**, chacun décrit par des gènes : son type (œil, appendice, bouche, carapace,
  branchie, lame photosynthétique), sa **position le long du corps** (0 = avant, là où l'animal se dirige,
  1 = arrière), sa **position autour du corps** (dos, flanc, ventre), sa **taille relative** au corps, son
  **développement** (d'une simple tache sensible à un œil à lentille, d'un moignon à un membre articulé,
  d'une ouverture à une mâchoire à dents…), sa **puissance** (part de muscle ou de tissu), sa **symétrie**
  (seul ou en paire) et sa **répétition** le long du corps (organes sériés, comme des segments).

Rien n'est décrété utile : chaque fonction se calcule par la physique, à partir de la forme.

* **Nage.** Puissance musculaire (50 W/kg de muscle) des appendices et de l'ondulation du tronc, contre la
  traînée de l'eau (forme profilée ou non, régime visqueux des petits organismes : les cils l'emportent
  alors sur les rames). Une nageoire compte selon sa taille (un aviron de 1 % de la longueur du corps ne
  pousse presque rien), sa place (une queue à l'arrière, des rames sur les flancs en paire ; un appendice
  seul sur un flanc fait tourner l'animal) et ses muscles.
* **Marche.** Seuls des appendices sous le ventre portent le corps ; leur section doit supporter le poids
  (gravité de la planète) avec un tissu mou (10⁶ Pa) ou minéralisé (10⁸ Pa). La vitesse est limitée par
  la longueur des pattes (nombre de Froude). Sur la terre ferme, un corps mou de plus de quelques dizaines
  de grammes s'affaisse sous son poids sans squelette.
* **Vue.** Diamètre de l'œil, stade de développement (tache, coupe, sténopé, lentille : la résolution
  croît de 10 à 10⁴ diamètres d'œil, comme dans le scénario de Nilsson et Pelger), lumière disponible,
  photorécepteurs. Un œil vers l'avant sert à poursuivre ; des yeux sur les flancs, en paire, à surveiller.
  La portée est bornée par la transparence de l'eau (≈ 30 m) ou de l'air. Sans yeux, l'odorat et la
  perception des remous portent à environ 3 longueurs de corps.
* **Saisir.** Un appendice saisit une proie s'il peut atteindre la bouche : sa longueur doit dépasser la
  distance qui le sépare de la bouche. Un bras d'un centimètre à l'arrière d'un corps de deux mètres ne
  sert à rien pour manger.
* **Mordre.** La bouche fixe la taille maximale des proies (ouverture) ; une mâchoire développée et
  minéralisée (dents) perce les carapaces. Sans bouche, un organisme ne mange que ce que ses cellules
  peuvent englober.
* **Se protéger.** Une carapace couvre une part du corps ; minéralisée, elle résiste aux morsures, mais
  elle pèse.
* **Respirer.** Des branchies multiplient la surface d'échange : la limite de diffusion de l'O2 recule.
* **Capter la lumière.** Un gros corps photosynthétique s'ombrage lui-même : seule une épaisseur de
  quelques dixièmes de millimètre travaille. Des lames (frondes, feuilles) tournées vers la lumière
  augmentent la surface éclairée.

Les organes coûtent : leur tissu, le système nerveux qui les coordonne, la minéralisation. Leurs
protéines sont propres à chaque planète : photorécepteur (pour voir), protéine contractile (pour les
muscles), biominéralisation (pour les dents, les carapaces, les squelettes).
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------------------- gènes d'organes
MOD_TYPE, MOD_POS, MOD_ANGLE, MOD_SIZE, MOD_DEV, MOD_POWER, MOD_FLAGS = range(7)
MOD_FIELDS = 7
MAX_MODULES = 12
EYE, LIMB, MOUTH, ARMOR, GILL, BLADE = range(6)
N_ORGAN_TYPES = 6
ORGAN_NAMES = ["œil", "appendice", "bouche", "carapace", "branchies", "lame photosynthétique"]
QUANT_FIELDS = (MOD_POS, MOD_ANGLE, MOD_SIZE, MOD_DEV, MOD_POWER)

# --------------------------------------------------------------------------------- constantes
RHO_TISSUE = 1000.0         # kg/m³
RHO_MINERAL = 2500.0        # tissu minéralisé (os, dents, coquille)
RHO_WATER, MU_WATER = 1000.0, 1e-3
RHO_AIR, MU_AIR = 1.2, 1.8e-5
MUSCLE_POWER = 50.0         # W par kg de muscle (effort soutenu)
SIGMA_SOFT, SIGMA_MINERAL = 1e6, 1e8     # résistance d'un tissu mou / minéralisé [Pa]
T_PHOTO = 2e-4              # épaisseur de tissu photosynthétique éclairée [m]
VIS_WATER, VIS_AIR = 30.0, 2000.0        # portée maximale de la vue [m]


def gray(x):
    from .genetics import GRAY
    return GRAY[np.asarray(x, dtype=np.uint16)].astype(np.float64)


def decode_modules(mods: np.ndarray, n_mod: np.ndarray) -> dict:
    """Champs des organes, tableaux (S, MAX_MODULES) ; ``mask`` vaut 0 pour les emplacements vides."""
    S = mods.shape[0]
    mask = (np.arange(MAX_MODULES)[None, :] < np.asarray(n_mod)[:, None]).astype(np.float64)
    flags = mods[:, :, MOD_FLAGS].astype(np.int64)
    return {
        "type": mods[:, :, MOD_TYPE].astype(np.int64),
        "pos": gray(mods[:, :, MOD_POS]),
        "angle": gray(mods[:, :, MOD_ANGLE]),
        "size": 10.0 ** (-3.0 + 3.3 * gray(mods[:, :, MOD_SIZE])),
        "size_q": gray(mods[:, :, MOD_SIZE]),
        "dev": gray(mods[:, :, MOD_DEV]),
        "power": gray(mods[:, :, MOD_POWER]),
        "paired": (flags & 1).astype(np.float64),
        "repeat": (1 + ((flags >> 1) & 7)).astype(np.float64),
        "mask": mask,
        "S": S,
    }


def body_functions(ph: dict, prot: dict, g: float = 9.81, light: float = 1.0) -> dict:
    """Géométrie du corps et performances de chaque souche (tableaux de taille S).

    ``ph`` : phénotypes (masse, nombre et taille des cellules, allongement, aplatissement, nerfs, organes) ;
    ``prot`` : activité des protéines photorécepteur, contractile, biominéralisation (tableaux S) ;
    ``g`` : gravité [m/s²] ; ``light`` : lumière moyenne relative à la Terre.
    """
    M = np.asarray(ph["mass"], dtype=np.float64)
    S = M.shape[0]
    n_cells = np.asarray(ph["n_cells"], dtype=np.float64)
    e = 10.0 ** (1.3 * np.asarray(ph["elong"], dtype=np.float64))           # longueur / largeur : 1 à 20
    hw = 1.0 - 0.9 * np.asarray(ph["flat"], dtype=np.float64)               # hauteur / largeur : 0,1 à 1
    nerve = np.asarray(ph["nerve"], dtype=np.float64)
    a_ph = np.asarray(prot["photo"], dtype=np.float64)
    a_ct = np.asarray(prot["contract"], dtype=np.float64)
    a_bm = np.asarray(prot["biomin"], dtype=np.float64)
    md = decode_modules(ph["modules"], ph["n_modules"])
    mask = md["mask"]
    typ = md["type"]
    count = mask * (1.0 + md["paired"]) * md["repeat"]                      # organes réels par emplacement

    V = M / RHO_TISSUE

    def trunk_dims(Vt):
        b = (3.0 * Vt / (4.0 * np.pi * e * hw)) ** (1.0 / 3.0)               # demi-largeur
        return b, e * b, hw * b                                               # demi-largeur, demi-longueur, demi-hauteur

    b, a, c = trunk_dims(V)
    L = 2.0 * a
    # volume des organes (avec la longueur du corps sans organes, puis une correction)
    rel = md["size"]
    dev = md["dev"]
    powr = md["power"]
    is_ = {k: (typ == k) * mask for k in range(N_ORGAN_TYPES)}
    for _ in range(2):
        Lm = L[:, None]
        bm = b[:, None]
        surf = 4.0 * np.pi * ((a * b) ** 1.6 + (a * c) ** 1.6 + (b * c) ** 1.6) ** (1 / 1.6) / 3.0 ** (1 / 1.6)
        D_eye = np.minimum(rel, 0.3) * Lm
        l_limb = np.minimum(rel, 2.0) * Lm
        r_limb = l_limb * (0.03 + 0.07 * powr)
        gape = np.minimum(np.minimum(rel, 1.0) * Lm, 2.5 * bm)
        cover = md["size_q"]                                                  # part du corps couverte
        thick = bm * (0.02 + 0.1 * powr)
        blade_area = (np.minimum(rel, 2.0) * Lm) ** 2
        gill_area = 20.0 * (np.minimum(rel, 0.5) * Lm) ** 2
        vol = (is_[EYE] * np.pi / 6.0 * D_eye ** 3
               + is_[LIMB] * np.pi * r_limb ** 2 * l_limb
               + is_[MOUTH] * 0.2 * gape ** 3 * (0.2 + dev)
               + is_[ARMOR] * cover * surf[:, None] * thick
               + is_[GILL] * gill_area * 2e-4 * Lm
               + is_[BLADE] * blade_area * np.maximum(1e-2 * rel * Lm, 5e-5)) * count
        V_org = vol.sum(axis=1)
        Vt = np.maximum(V - V_org, 0.2 * V)
        b, a, c = trunk_dims(Vt)
        L = 2.0 * a
    org_frac = np.minimum(V_org / V, 1.5)
    # développement réel : un organe ne peut être plus élaboré que ses cellules ne le permettent
    org_cells = n_cells[:, None] * np.clip(vol / np.maximum(V[:, None], 1e-30), 0.0, 1.0)
    d_eff = np.minimum(dev, np.log10(np.maximum(org_cells, 1.0)) / 4.0)
    complex_n = ((d_eff >= 0.3) * mask * ((typ == EYE) | (typ == LIMB) | (typ == MOUTH))).sum(axis=1)
    nu = 0.3 + 0.7 * np.minimum(1.0, nerve / (0.02 + 0.08 * complex_n))     # coordination nerveuse
    # minéralisation : densité et résistance des organes durs
    mineral_vol = ((is_[ARMOR] + is_[LIMB] * dev + is_[MOUTH] * dev) * vol).sum(axis=1) * a_bm
    mass_tot = M + mineral_vol * (RHO_MINERAL - RHO_TISSUE)

    pos = md["pos"]
    ang = md["angle"]
    dors = np.cos(2.0 * np.pi * ang)                                         # 1 dos, −1 ventre
    lat = np.abs(np.sin(2.0 * np.pi * ang))                                   # 1 flanc
    paired = md["paired"]

    # ----------------------------------------------------------------------------- bouche
    mouth_w = is_[MOUTH] * (1.0 - 0.7 * pos) * np.minimum(1.0, d_eff * 3.0 + 0.3)
    k_m = np.argmax(mouth_w, axis=1)
    rows = np.arange(S)
    has_mouth = mouth_w[rows, k_m] > 0
    a_mouth = np.where(has_mouth, pos[rows, k_m], 0.0)
    gape_m = np.where(has_mouth, gape[rows, k_m] * np.minimum(1.0, 0.3 + d_eff[rows, k_m] * 2), 0.0)
    bite = np.where(has_mouth, d_eff[rows, k_m] * (0.1 + 0.9 * a_bm) * (1.0 - 0.7 * a_mouth) * nu, 0.0)
    cell_r = np.asarray(ph["cell_radius"], dtype=np.float64)
    prey_len_max = np.maximum(gape_m, cell_r)                                 # sans bouche : englober
    prey_mass_max = RHO_TISSUE * 0.3 * prey_len_max ** 3

    # --------------------------------------------------------------------- appendices : saisir, nager
    limb = is_[LIMB]
    motor = (0.1 + 0.9 * a_ct)[:, None] * nu[:, None]
    size_f = rel / (rel + 0.15)
    dist_mouth = np.abs(pos - a_mouth[:, None]) * L[:, None]
    reach = np.clip((l_limb - dist_mouth) / np.maximum(l_limb, 1e-12), 0.0, 1.0)
    g_i = limb * has_mouth[:, None] * reach * size_f * motor * (0.4 + 0.6 * d_eff)
    grasp = 1.0 - np.prod((1.0 - np.clip(g_i, 0.0, 0.95)) ** np.maximum(count, 1.0), axis=1)
    m_limb = limb * vol * count * RHO_TISSUE * powr                          # muscle des appendices [kg]
    rear = np.clip((pos - 0.6) / 0.3, 0.0, 1.0)
    sym = np.where(paired > 0, 1.0, 1.0 - 0.5 * lat)                          # un seul appendice latéral : couple
    eta_swim = np.clip(0.3 + 0.5 * lat * (0.6 + 0.4 * paired) + 0.6 * rear, 0.0, 1.0) * sym * size_f
    P_swim_limb = (m_limb * MUSCLE_POWER * eta_swim * motor).sum(axis=1)
    m_trunk = Vt * RHO_TISSUE
    # ondulation du tronc : sa poussée passe par une nageoire à l'arrière (une anguille sans nageoire
    # caudale nage, mais moins bien)
    tail = (limb * rear * size_f * (1.0 - 0.5 * np.clip(-dors, 0.0, 1.0))).max(axis=1)
    P_undul = MUSCLE_POWER * 0.3 * m_trunk * (0.1 + 0.9 * a_ct) * nu * (e - 1.0) / (e + 3.0) * \
        np.clip(np.log10(np.maximum(n_cells, 1.0)) / 6.0, 0.0, 1.0) * (0.3 + 0.7 * tail)
    # traînée : forme profilée (Cd bas si allongé) + frottement visqueux (Stokes)
    Cd = 0.05 + 0.45 / e ** 0.8
    A_front = np.pi * b * c + (is_[LIMB] * count * 2 * r_limb * l_limb * 0.3).sum(axis=1)

    def solve_speed(P, rho, mu):
        k2 = 0.5 * rho * Cd * A_front
        k1 = 3.0 * np.pi * mu * (L + 2 * b) / 2.0
        v = np.minimum((P / np.maximum(k2, 1e-30)) ** (1 / 3), np.sqrt(P / np.maximum(k1, 1e-30)))
        for _ in range(8):
            f = k2 * v ** 3 + k1 * v ** 2 - P
            fp = 3 * k2 * v ** 2 + 2 * k1 * v
            v = np.maximum(v - f / np.maximum(fp, 1e-30), 1e-12)
        return v

    v_cil = np.minimum(8.0 * L, 1e-3)                                         # cils et flagelles
    v_mus = solve_speed(P_swim_limb + P_undul, RHO_WATER, MU_WATER)
    Re = RHO_WATER * v_mus * L / MU_WATER
    v_mus = solve_speed((P_swim_limb + P_undul) * Re / (Re + 20.0), RHO_WATER, MU_WATER)
    # la fréquence des battements limite la vitesse à une dizaine de longueurs de corps par seconde
    v_mus = np.minimum(v_mus, 10.0 * L)
    v_water = np.maximum(v_cil, v_mus)

    # marche sur la terre ferme : pattes sous le ventre, qui portent le poids
    vent = np.clip(-dors, 0.0, 1.0)
    sigma = SIGMA_SOFT + (SIGMA_MINERAL - SIGMA_SOFT) * a_bm[:, None] * d_eff
    leg = limb * vent * (rel > 0.02)
    support = np.minimum(1.0, (leg * count * sigma * np.pi * r_limb ** 2).sum(axis=1) /
                         np.maximum(5.0 * mass_tot * g, 1e-30))
    P_leg = (m_limb * MUSCLE_POWER * leg * motor * (0.5 + 0.5 * paired)).sum(axis=1) * support
    leg_len = (leg * l_limb).max(axis=1)
    v_walk = np.minimum(P_leg / np.maximum(0.3 * mass_tot * g, 1e-30), 3.0 * np.sqrt(g * leg_len))
    v_crawl = np.minimum(0.2 * L, 0.02) * (0.1 + 0.9 * a_ct)
    v_land = np.maximum(v_walk, v_crawl)
    # un corps mou s'affaisse sous son poids hors de l'eau ; un squelette (minéral) le porte
    skel = np.minimum(1.0, mineral_vol / np.maximum(V, 1e-30) * 5.0)
    M_support = 0.05 * (9.81 / max(g, 0.1)) * (1.0 + 2000.0 * skel)
    land_support = 1.0 / (1.0 + mass_tot / M_support)

    # ---------------------------------------------------------------------------------- yeux
    eye = is_[EYE]
    R_eye = D_eye * 10.0 ** (1.0 + 3.0 * d_eff) * np.sqrt(max(light, 1e-3)) * \
        a_ph[:, None] * nu[:, None] * eye
    fwd = (1.0 - pos) * (0.6 + 0.4 * np.clip(dors + 1.0, 0.0, 1.0))           # tourné vers l'avant
    pan = (0.5 + 0.5 * lat) * (0.6 + 0.4 * paired)                            # surveillance
    R_chem = 3.0 * L                                                          # odorat, perception des remous
    R_fwd_w = np.maximum(R_chem, np.minimum((R_eye * fwd).max(axis=1), VIS_WATER))
    R_vig_w = np.maximum(R_chem, np.minimum((R_eye * pan).max(axis=1), VIS_WATER))
    R_fwd_l = np.maximum(2.0 * R_chem, np.minimum((R_eye * fwd).max(axis=1) * 3, VIS_AIR))
    R_vig_l = np.maximum(2.0 * R_chem, np.minimum((R_eye * pan).max(axis=1) * 3, VIS_AIR))

    # ----------------------------------------------------------------------- carapace, branchies, lames
    armor = np.minimum(1.0, (is_[ARMOR] * md["size_q"] * (0.2 + 0.8 * powr)).sum(axis=1)) * (0.2 + 0.8 * a_bm)
    A_body = 4.0 * np.pi * ((a * b) ** 1.6 + (a * c) ** 1.6 + (b * c) ** 1.6) ** (1 / 1.6) / 3.0 ** (1 / 1.6)
    gill_rel = (is_[GILL] * gill_area * count * (0.3 + 0.7 * d_eff)).sum(axis=1) / np.maximum(A_body, 1e-30)
    gills = 1.0 + 5.0 * gill_rel
    lit_w = np.clip(0.6 + 0.4 * dors, 0.2, 1.0)
    A_lit = np.pi * a * b + (is_[BLADE] * blade_area * count * lit_w).sum(axis=1)
    light_capture = np.minimum(1.0, A_lit * T_PHOTO / np.maximum(V, 1e-30))

    # --------------------------------------------------------------------------------- coûts
    cost = (0.3 * np.minimum(org_frac, 1.0) + 0.03 * (eye * d_eff * count).sum(axis=1)
            + 0.15 * nerve + 0.05 * armor)

    return {
        "L": L, "width": 2 * b, "height": 2 * c, "elong": e, "mass_tot": mass_tot,
        "v_water": v_water, "v_land": v_land, "v_cilia": v_cil,
        "R_fwd_w": R_fwd_w, "R_vig_w": R_vig_w, "R_fwd_l": R_fwd_l, "R_vig_l": R_vig_l, "R_chem": R_chem,
        "grasp": grasp, "bite": bite, "gape": gape_m, "has_mouth": has_mouth, "prey_mass_max": prey_mass_max,
        "armor": armor, "gills": gills, "light_capture": light_capture, "land_support": land_support,
        "walk_support": support, "cost": cost, "nerve_f": nu, "d_eff": d_eff, "count": count,
        "organ_frac": org_frac, "eye_range": (R_eye).max(axis=1),
    }


def organ_label(typ, d, pos, ang, rel, paired, has_mouth_pos, bm, ct, L):
    """Nom d'un organe d'après sa forme et sa place (donné après coup, rien n'est présupposé)."""
    dors = np.cos(2 * np.pi * ang)
    lat = abs(np.sin(2 * np.pi * ang))
    if typ == EYE:
        stage = ("tache oculaire" if d < 0.25 else "œil en coupe" if d < 0.5 else
                 "œil à sténopé" if d < 0.75 else "œil à lentille")
        return stage
    if typ == MOUTH:
        if d < 0.3:
            return "bouche"
        return "mâchoire à dents" if (d >= 0.6 and bm > 0.3) else "mâchoire"
    if typ == ARMOR:
        return "coquille minéralisée" if bm > 0.3 else "cuticule épaisse"
    if typ == GILL:
        return "branchies"
    if typ == BLADE:
        return "fronde photosynthétique"
    # appendice : son rôle vient de sa place et de sa taille
    length = rel * L
    if has_mouth_pos is not None and abs(pos - has_mouth_pos) * L < length:
        return "bras préhensile" if d >= 0.4 else "tentacule"
    if rel < 0.02:
        return "cil ou poil" if ct < 0.3 else "petit appendice"
    if pos > 0.75 and lat < 0.5:
        return "queue"
    if dors < -0.5:
        return "patte articulée" if (d >= 0.5 and bm > 0.3) else "patte"
    if lat > 0.6:
        return "nageoire paire" if paired else "nageoire"
    return "nageoire dorsale" if dors > 0.5 else "appendice"


def place_words(pos, ang):
    where = "à l'avant" if pos < 0.25 else "au milieu" if pos < 0.65 else "à l'arrière"
    dors = np.cos(2 * np.pi * ang)
    lat = abs(np.sin(2 * np.pi * ang))
    side = "sur le dos" if dors > 0.6 else "sous le ventre" if dors < -0.6 else "sur les flancs" if lat > 0.6 \
        else ""
    return f"{where} {side}".strip()


def _row_words(row):
    t = int(row[MOD_TYPE])
    pos = float(gray(row[MOD_POS]))
    ang = float(gray(row[MOD_ANGLE]))
    return f"{ORGAN_NAMES[t]} {place_words(pos, ang)}".strip()


def _stage(t, d):
    if t == EYE:
        return ("tache" if d < 0.25 else "coupe" if d < 0.5 else "sténopé" if d < 0.75 else "lentille")
    return None


def describe_module_change(g0, make):
    """Description d'une mutation d'organe : (catégorie, texte, majeure ?)."""
    kind = make[0]
    if kind == "mod_birth":
        return "organe_nouveau", f"naissance d'un organe : {_row_words(make[2])}", True
    if kind == "mod_dup":
        return "organe_dupliqué", f"duplication d'un organe : {_row_words(make[2])}", True
    if kind == "mod_del":
        return "organe_perdu", f"perte d'un organe : {_row_words(g0.modules[make[1]])}", True
    k, row = make[1], make[2]
    old = g0.modules[k]
    t = int(old[MOD_TYPE])
    name = _row_words(old)
    diff = [f for f in range(1, MOD_FIELDS) if old[f] != row[f]]
    f = diff[0] if diff else MOD_DEV
    if f == MOD_FLAGS:
        p0, p1 = int(old[f]) & 1, int(row[f]) & 1
        r0, r1 = 1 + ((int(old[f]) >> 1) & 7), 1 + ((int(row[f]) >> 1) & 7)
        if p0 != p1:
            return "organe", f"{name} : {'devient pair (symétrie gauche-droite)' if p1 else 'devient unique'}", True
        return "organe", f"{name} : répété {r0} → {r1} fois le long du corps", True
    v0, v1 = float(gray(old[f])), float(gray(row[f]))
    if f == MOD_SIZE:
        s0, s1 = 10 ** (-3 + 3.3 * v0), 10 ** (-3 + 3.3 * v1)
        return "organe", f"{name} : taille {100 * s0:.2g} % → {100 * s1:.2g} % du corps", \
            max(s0, s1) > 2 * min(s0, s1)
    if f == MOD_DEV:
        st0, st1 = _stage(t, v0), _stage(t, v1)
        txt = f"{name} : développement {v0:.2f} → {v1:.2f}"
        if st0 and st0 != st1:
            txt += f" ({st0} → {st1})"
        return "organe", txt, (int(v0 * 4) != int(v1 * 4))
    label = {MOD_POS: "place le long du corps", MOD_ANGLE: "place autour du corps",
             MOD_POWER: "puissance (muscle ou épaisseur)"}[f]
    return "organe", f"{name} : {label} {v0:.2f} → {v1:.2f}", abs(v1 - v0) > 0.25


def plural(name: str, n: int) -> str:
    """Accord en nombre d'un nom d'organe : « 2 yeux à lentille », « 4 pattes articulées »."""
    if n <= 1:
        return name
    out, stop = [], False
    for w in name.split():
        if w in ("à", "en", "de", "du", "des"):
            stop = True
        if stop or w == "ou" or w.endswith(("s", "x")):
            out.append(w)
        elif w == "œil":
            out.append("yeux")
        else:
            out.append(w + "s")
    return " ".join(out)

"""Film de la planète, dans le style des vidéos de simulation en pixel art : la planète vue de l'espace qui
tourne au fil des âges, un compteur d'années et les grands moments de son histoire en titres.

La simulation garde une image légère de la planète tous les ``film_every_myr`` Ma (``Simulation._film_frame``) ;
elles sont écrites avec la chronique dans ``film.npz`` à côté du rapport. Le rendu se fait ensuite, sans
refaire la simulation :

    python -m simulateur.film sorties/planete_1                    # film.mp4 dans le même dossier
    python -m simulateur.film sorties/planete_1 --duree 120 --duree-naissance 60

Le rendu est fait sur une petite image (320 × 180 pixels), agrandie sans lissage : c'est ce qui donne l'aspect
« pixel art ». Tout vient des champs simulés : relief et niveau de la mer (côtes, plateaux continentaux,
montagnes), températures (océan de magma, croûte qui refroidit), glace et neige, pluie (nuages), végétation et
biomasse ; le texte vient de la chronique.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import subprocess

import numpy as np

FIELDS = ("elevation", "ocean", "T", "ice", "precip", "vegetation", "biomass")
# grandeurs d'une image entière (valeur par défaut pour les fichiers qui ne les ont pas)
SCALARS = {"steam": 0.0, "flash": 0.0, "teff": 5772.0, "s_rel": 1.0, "melt": -1.0}
RHEO_MELT = 0.4              # sous ~40 % de liquide, la surface du magma se couvre de croûte (transition rhéologique)


# ===================================================================== sauvegarde des images de la simulation
def frames_from_snapshots(snaps) -> list:
    """Images du film tirées des instantanés du rapport (pour les simulations faites sans ``film_every_myr``)."""
    out = []
    for s in snaps:
        u8 = lambda x: np.clip(np.rint(np.asarray(x, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
        pr = np.asarray(s.precip, dtype=np.float64)
        bm = s.biomass if s.biomass is not None else np.zeros_like(pr)
        out.append({"t": float(s.time), "sea": float(s.sea_level), "elevation": np.asarray(s.elevation, np.float16),
                    "ocean": np.asarray(s.ocean, bool), "T": np.asarray(s.T, np.float16),
                    "ice": u8(np.clip(s.ice, 0, 1)), "precip": u8(pr / max(float(pr.max()), 1e-9)),
                    "vegetation": u8(s.vegetation) if s.vegetation is not None else np.zeros(pr.shape, np.uint8),
                    "biomass": u8((np.log10(np.maximum(bm, 1e-6)) + 6.0) / 6.0) if s.biomass is not None
                    else np.zeros(pr.shape, np.uint8)})
    return out


def save_film(res, out_dir) -> str | None:
    """Écrit ``film.npz`` : images légères de la planète et chronique (pour ``python -m simulateur.film``)."""
    frames = getattr(res, "film", None) or []
    if len(frames) < 2:
        frames = frames_from_snapshots(getattr(res, "snapshots", []) or [])
    if len(frames) < 2:
        return None
    path = os.path.join(out_dir, "film.npz")
    events = [dict(time=e.time, category=e.category, message=e.message, importance=e.importance)
              for e in res.chronicle.events]
    data = frames_to_arrays(frames)
    birth = getattr(res, "birth_end", None)
    meta = {"planet": res.planet_name, "star": res.star_description, "fate": res.fate,
            "transitions": {k: float(v) for k, v in (res.transitions or {}).items()},    # Ma
            "birth_end": float(birth) if birth is not None else None}
    np.savez_compressed(path, events=json.dumps(events, ensure_ascii=False), meta=json.dumps(meta, ensure_ascii=False),
                        **data)
    return path


# ============================================================================================== rendu
LOW_W, LOW_H = 320, 180                  # image de travail (pixels « art »)
RADIUS = 74                              # rayon de la planète sur l'image de travail
TILT = np.radians(22.0)                  # inclinaison apparente de l'axe
LIGHT = np.array([-0.55, 0.42, 0.72])    # lumière de l'étoile, en haut à gauche
BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


PAL = {k: _rgb(v) for k, v in {
    # océans, du rivage au large
    "shore": "#86dcd2", "shallow": "#55bcd2", "shelf": "#3c95cc", "ocean": "#2f74b5", "abyss": "#265b9a",
    # terres, du rivage aux sommets
    "beach": "#ead59c", "low": "#c69b6b", "mid": "#a98159", "high": "#8f7092", "peak": "#7c68a8",
    "summit": "#e9e6f3", "veg_lo": "#93b65a", "veg_hi": "#4f8a3c",
    "snow": "#f3f6fa", "ice_sh": "#cdd7e4",
    # magma
    "lava_hot": "#ffe680", "lava": "#ffa53f", "lava_red": "#e5562c", "crust": "#6b4a4f", "crust2": "#8a7a86",
    "rock_hot": "#a8583a", "cloud": "#f6f8fb", "life_sea": "#3aa58c",
    "space": "#0b0d1a", "glow": "#8fcaff", "glow_hot": "#ffb259", "text": "#f5d76e", "box": "#161a2b",
    "steam": "#e9dfcf",
}.items()}


def _value_noise(shape, rng, octaves=5):
    """Bruit fractal lisse sur une grille latitude × longitude (périodique en longitude), dans [-1, 1]."""
    ny, nx = shape
    out = np.zeros(shape)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cy, cx = 3 * 2 ** o, 6 * 2 ** o
        base = rng.uniform(-1, 1, size=(cy + 1, cx))
        yi = np.linspace(0, cy, ny)
        xi = np.linspace(0, cx, nx, endpoint=False)
        y0 = np.floor(yi).astype(int).clip(0, cy - 1)
        x0 = np.floor(xi).astype(int)
        fy = (yi - y0)[:, None]
        fx = (xi - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        x1 = (x0 + 1) % cx
        a = base[y0][:, x0] * (1 - fx) + base[y0][:, x1] * fx
        b = base[y0 + 1][:, x0] * (1 - fx) + base[y0 + 1][:, x1] * fx
        out += amp * (a * (1 - fy) + b * fy)
        total += amp
        amp *= 0.55
    return out / total


class Globe:
    """Géométrie fixe du disque de la planète sur l'image de travail, et textures de détail."""

    def __init__(self, seed=0):
        yy, xx = np.mgrid[0:LOW_H, 0:LOW_W]
        self.cx, self.cy = LOW_W / 2.0, LOW_H / 2.0 + 2
        dx = (xx + 0.5 - self.cx) / RADIUS
        dy = -(yy + 0.5 - self.cy) / RADIUS
        r2 = dx * dx + dy * dy
        self.disk = r2 <= 1.0
        self.rim = (r2 > 1.0) & (r2 <= (1.0 + 3.0 / RADIUS) ** 2)
        self.rim_d = np.sqrt(r2[self.rim]) - 1.0
        x, y = dx[self.disk], dy[self.disk]
        z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
        self.normal = np.stack([x, y, z], axis=1)
        L = LIGHT / np.linalg.norm(LIGHT)
        self.lambert = np.clip(self.normal @ L, 0.0, 1.0)
        self.limb = (1.0 - z) ** 2.5
        self.bayer = np.tile(BAYER4, (LOW_H // 4 + 1, LOW_W // 4 + 1))[:LOW_H, :LOW_W][self.disk]
        # inclinaison de l'axe : rotation autour de l'axe x de l'image
        ct, st = np.cos(TILT), np.sin(TILT)
        v = self.normal
        self.v1 = np.stack([v[:, 0], ct * v[:, 1] - st * v[:, 2], st * v[:, 1] + ct * v[:, 2]], axis=1)
        self.lat = np.arcsin(np.clip(self.v1[:, 1], -1, 1))
        self.lon0 = np.arctan2(self.v1[:, 0], self.v1[:, 2])
        rng = np.random.default_rng(seed)
        self.noise_relief = _value_noise((180, 360), rng, 6)
        self.noise_lava = _value_noise((180, 360), rng, 5)
        self.noise_cloud = _value_noise((90, 180), rng, 4)
        # étoiles
        n_st = 260
        self.stars = (rng.integers(0, LOW_W, n_st), rng.integers(0, LOW_H, n_st), rng.uniform(0.25, 1.0, n_st),
                      rng.uniform(0, 2 * np.pi, n_st))


def _sample(field, lat, lon):
    """Échantillonnage bilinéaire d'un champ (nlat, nlon) aux points (lat, lon) en radians."""
    ny, nx = field.shape
    fi = (lat + np.pi / 2) / np.pi * ny - 0.5
    fj = (lon % (2 * np.pi)) / (2 * np.pi) * nx - 0.5
    i0 = np.floor(fi).astype(int)
    j0 = np.floor(fj).astype(int)
    di, dj = fi - i0, fj - j0
    i1 = np.clip(i0 + 1, 0, ny - 1)
    i0 = np.clip(i0, 0, ny - 1)
    j1 = (j0 + 1) % nx
    j0 = j0 % nx
    f = field
    return ((f[i0, j0] * (1 - dj) + f[i0, j1] * dj) * (1 - di) + (f[i1, j0] * (1 - dj) + f[i1, j1] * dj) * di)


def _sample_nearest(field, lat, lon):
    """Valeur de la cellule (nlat, nlon) qui contient chaque point (pour un champ de catégories)."""
    ny, nx = field.shape
    i = np.clip(((lat + np.pi / 2) / np.pi * ny).astype(int), 0, ny - 1)
    j = ((lon % (2 * np.pi)) / (2 * np.pi) * nx).astype(int) % nx
    return np.asarray(field)[i, j]


def _mix(a, b, w):
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == 1:
        w = w[:, None]
    return a * (1 - w) + b * w


def frames_to_arrays(frames) -> dict:
    """Liste d'images (dictionnaires de ``Simulation._frame_dict``) → tableaux empilés, comme dans film.npz.
    Le vivant (``life`` : espèces dominantes ; ``life_map`` : rang de l'espèce dominante par cellule) est
    gardé tel quel, sans interpolation."""
    data = {"t": np.array([f["t"] for f in frames], dtype=np.float64),
            "sea": np.array([f["sea"] for f in frames], dtype=np.float64)}
    for k in SCALARS:
        data[k] = np.array([float(f.get(k, SCALARS[k])) for f in frames])
    for k in FIELDS:
        data[k] = np.stack([f[k] for f in frames])
    shape = np.shape(frames[0]["elevation"])
    data["life_map"] = np.stack([np.asarray(f["life_map"], np.uint8) if f.get("life_map") is not None
                                 else np.zeros(shape, np.uint8) for f in frames])
    data["life"] = json.dumps([f.get("life") for f in frames], ensure_ascii=False, default=_json_default)
    data["chem"] = json.dumps([f.get("chem") for f in frames], ensure_ascii=False, default=_json_default)
    return data


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


class FilmData:
    def __init__(self, path=None, arrays=None, events=None, meta=None):
        """Images d'un film : depuis ``film.npz`` (``path``) ou depuis des tableaux (``arrays``, voir
        ``frames_to_arrays``)."""
        z = np.load(path, allow_pickle=False) if path is not None else arrays
        files = z.files if path is not None else list(z)
        self.t = np.asarray(z["t"], dtype=np.float64)
        self.sea = np.asarray(z["sea"], dtype=np.float64)
        self.f = {k: z[k] for k in FIELDS}
        self.events = json.loads(str(z["events"])) if path is not None else list(events or [])
        self.meta = json.loads(str(z["meta"])) if path is not None else dict(meta or {})
        self.s = {k: (np.asarray(z[k]) if k in files else np.full(len(self.t), v)) for k, v in SCALARS.items()}
        # le vivant, si le film l'a enregistré (simulations faites après l'ajout de « la vie visible »)
        self.life = None
        if "life" in files:
            raw = z["life"]
            self.life = json.loads(str(raw)) if not isinstance(raw, list) else raw
        self.life_map = np.asarray(z["life_map"]) if "life_map" in files else None
        self.chem = None                       # la chimie prébiotique (vues rapprochées), si enregistrée
        if "chem" in files:
            raw = z["chem"]
            self.chem = json.loads(str(raw)) if not isinstance(raw, list) else raw

    def nearest(self, t_myr):
        k, _ = self.bracket(t_myr)
        if k + 1 < len(self.t) and abs(self.t[k + 1] - t_myr) < abs(t_myr - self.t[k]):
            k += 1
        return k

    def chem_at(self, t_myr):
        """État de la chimie prébiotique de l'image la plus proche (ou None)."""
        return None if self.chem is None else self.chem[self.nearest(t_myr)]

    def life_at(self, t_myr):
        """(espèces dominantes, carte de leurs territoires) de l'image la plus proche de ``t_myr`` ;
        (None, None) sans vie ou si le film ne l'a pas enregistré."""
        if self.life is None:
            return None, None
        k, _ = self.bracket(t_myr)
        if k + 1 < len(self.t) and abs(self.t[k + 1] - t_myr) < abs(t_myr - self.t[k]):
            k += 1
        summ = self.life[k]
        return summ, (self.life_map[k] if summ is not None and self.life_map is not None else None)

    def bracket(self, t_myr):
        """Indice de l'image juste avant ``t_myr`` et écart [Ma] avec la suivante (résolution locale) ; l'écart
        vaut 0 quand les deux images sont identiques (rien ne change entre elles : aucune image ne manque)."""
        k = int(np.clip(np.searchsorted(self.t, t_myr, side="right") - 1, 0, len(self.t) - 2))
        same = (self.sea[k] == self.sea[k + 1] and all(self.s[n][k] == self.s[n][k + 1] for n in ("melt", "steam"))
                and np.array_equal(self.f["T"][k], self.f["T"][k + 1])
                and np.array_equal(self.f["elevation"][k], self.f["elevation"][k + 1]))
        return k, 0.0 if same else float(self.t[k + 1] - self.t[k])

    def at(self, t_myr):
        """Champs interpolés entre les deux images qui encadrent ``t_myr``."""
        # à temps égal (avant et après un impact), on prend l'image la plus récente
        k = int(np.clip(np.searchsorted(self.t, t_myr, side="right") - 1, 0, len(self.t) - 2))
        a = float(np.clip((t_myr - self.t[k]) / max(self.t[k + 1] - self.t[k], 1e-9), 0, 1))
        out = {}
        for name in FIELDS:
            x0 = self.f[name][k].astype(np.float64)
            x1 = self.f[name][k + 1].astype(np.float64)
            out[name] = x0 * (1 - a) + x1 * a
        out["sea"] = float(self.sea[k] * (1 - a) + self.sea[k + 1] * a)
        for name in SCALARS:
            out[name] = float(self.s[name][k] * (1 - a) + self.s[name][k + 1] * a)
        out["flash"] = 0.0          # l'éclair d'un impact suit le temps à l'écran (voir render)
        return out


def render_globe(gl: Globe, d: dict, spin: float, clock: float) -> np.ndarray:
    """Image de travail (LOW_H, LOW_W, 3) : la planète vue de l'espace."""
    img = np.empty((LOW_H, LOW_W, 3))
    img[:] = PAL["space"]
    sx, sy, sb, sp = gl.stars
    tw = 0.75 + 0.25 * np.sin(sp + clock * 2.3)
    img[sy, sx] = (np.array([200, 210, 255.0]) * (sb * tw)[:, None]).clip(0, 255)

    lat = gl.lat
    lon = gl.lon0 + spin
    elev = _sample(d["elevation"], lat, lon) + 420.0 * _sample(gl.noise_relief, lat, lon)
    sea = d["sea"]
    T = _sample(d["T"], lat, lon)
    ocean_s = _sample(d["ocean"], lat, lon)
    ice = _sample(d["ice"], lat, lon) / 255.0
    veg = _sample(d["vegetation"], lat, lon) / 255.0
    life = _sample(d["biomass"], lat, lon) / 255.0
    rain = _sample(d["precip"], lat, lon) / 255.0
    n = lat.size
    col = np.zeros((n, 3))
    emissive = np.zeros(n)

    h = elev - sea
    water = ((h < 0) & (ocean_s > 0.2)) | (ocean_s > 0.85)
    depth = np.where(water, -h, 0.0)
    # océans : bandes de profondeur
    oc = np.select([depth < 40, depth < 200, depth < 1500, depth < 4000],
                   [0, 1, 2, 3], 4)
    ocean_cols = np.stack([PAL["shore"], PAL["shallow"], PAL["shelf"], PAL["ocean"], PAL["abyss"]])
    col[water] = ocean_cols[oc[water]]
    col[water] = _mix(col[water], PAL["life_sea"], 0.22 * life[water] ** 2)
    # terres : bandes d'altitude, puis végétation
    land = ~water
    hl = np.maximum(h, 0.0)
    lc = np.select([hl < 60, hl < 600, hl < 1600, hl < 3000, hl < 5200], [0, 1, 2, 3, 4], 5)
    land_cols = np.stack([PAL["beach"], PAL["low"], PAL["mid"], PAL["high"], PAL["peak"], PAL["summit"]])
    col[land] = land_cols[lc[land]]
    vg = np.clip(veg * 1.3, 0, 1)
    green = _mix(PAL["veg_lo"], PAL["veg_hi"], vg)
    vmask = land & (lc < 4) & (vg > 0.08 + 0.25 * gl.bayer)
    col[vmask] = _mix(col[vmask], green[vmask], 0.85)
    # roche brûlante sans eau
    hot = np.clip((T - 380.0) / 400.0, 0, 1)
    col = _mix(col, np.broadcast_to(PAL["rock_hot"], col.shape), np.where(land, 0.7 * hot, 0.0))
    # glace et neige, au tramage près
    snow = ice > 0.25 + 0.5 * gl.bayer
    col[snow] = PAL["snow"]
    # magma : un océan de lave qui se couvre de croûte en refroidissant
    molten = np.clip((T - 1300.0) / 500.0, 0, 1)            # lave à nu au-dessus du solidus de surface
    melt = float(d.get("melt", -1.0))
    if melt >= 0.0 and molten.max() > 0:
        # naissance : la part de surface encore liquide suit la part fondue du manteau ; sous la transition
        # rhéologique, des radeaux de croûte couvrent peu à peu l'océan de magma
        molten = np.minimum(molten, np.clip(melt / RHEO_MELT, 0.0, 1.0) * 0.98 + (0.02 if melt > 0 else 0.0))
    if molten.max() > 0:
        v = _sample(gl.noise_lava, lat, lon + 0.15 * clock)
        crust = v < (1.0 - molten) * 1.6 - 0.75
        k_lava = np.select([v > 0.35, v > 0.0], [0, 1], 2)
        k_lava = np.where(crust, np.where(v < -0.55, 3, 4), k_lava)
        lava_col = np.stack([PAL["lava_hot"], PAL["lava"], PAL["lava_red"], PAL["crust"], PAL["crust2"]])[k_lava]
        m = molten > 0.02
        col[m] = _mix(col[m], lava_col[m], np.clip(molten[m] * 3, 0, 1))
        emissive = np.where(m & ~crust, np.clip(molten * 1.5, 0, 1), 0.0)
    # territoires des espèces dominantes (visionneuse, « la vie visible ») : rang de l'espèce dominante par
    # cellule, couleur de l'espèce (``life_lut``), tramé pour laisser voir le terrain
    lut = d.get("life_lut")
    if lut is not None and d.get("life_map") is not None:
        rank = _sample_nearest(d["life_map"], lat, lon).astype(int)
        ok = (rank > 0) & (rank < len(lut)) & ~snow                # pas sur la glace : elle reste lisible
        strong = ok & (rank <= 3) & (gl.bayer < 0.7)               # les trois premières espèces
        weak = ok & (rank > 3) & (gl.bayer < 0.35)                 # les autres, plus discrètes
        lut = np.asarray(lut, dtype=np.float64)
        col[strong] = _mix(col[strong], lut[rank[strong]], 0.55)
        col[weak] = _mix(col[weak], lut[rank[weak]], 0.35)
    # nuages : là où il pleut, avec un bruit qui dérive
    cl = _sample(gl.noise_cloud, lat, lon + 0.35 * clock)
    cloud = (rain * 0.9 + 0.45 * cl) > (0.95 + 0.12 * gl.bayer)
    col[cloud] = _mix(col[cloud], PAL["cloud"], 0.85)
    # croûte encore brûlante : elle rougeoie
    glowing = np.clip((T - 800.0) / 900.0, 0, 1) * (molten <= 0.02)
    col = _mix(col, PAL["lava_red"] * 0.8, 0.6 * glowing)
    emissive = np.maximum(emissive, 0.6 * glowing)
    # atmosphère épaisse de vapeur (naissance) : un voile clair, la lave transparaît
    steam = float(d.get("steam", 0.0))
    if steam > 1.0:
        haze = min(0.65, 0.22 * np.log10(steam))
        col = _mix(col, PAL["steam"], haze * (1.0 - 0.6 * emissive))
    # lumière : bandes et tramage, couleur et intensité de l'étoile, l'atmosphère éclaire le bord
    lam = gl.lambert + (gl.bayer - 0.5) * 0.10
    shade = np.select([lam < 0.06, lam < 0.25, lam < 0.5], [0.30, 0.52, 0.78], 1.0)
    light = star_tint(d.get("teff", 5772.0)) * float(np.clip(d.get("s_rel", 1.0) ** 0.25, 0.75, 1.15))
    col = col * (shade[:, None] * light[None, :]) + col * (emissive[:, None] * (1.0 - shade[:, None]))
    glow = PAL["glow_hot"] if molten.mean() > 0.3 else PAL["glow"]
    col = _mix(col, glow, 0.35 * gl.limb * (0.4 + 0.6 * gl.lambert))
    img[gl.disk] = col
    # halo de l'atmosphère
    a = np.clip(1.0 - gl.rim_d * RADIUS / 3.0, 0, 1) * 0.6
    img[gl.rim] = img[gl.rim] * (1 - a[:, None]) + glow * a[:, None]
    # éclair d'un impact géant : la planète et l'espace autour s'illuminent
    fl = float(d.get("flash", 0.0))
    if fl > 0.02:
        img = img * (1 - 0.7 * fl) + np.array([255.0, 236.0, 200.0]) * 0.7 * fl
    return img


def star_tint(teff):
    """Couleur de la lumière d'une étoile (corps noir approché), relative à celle du Soleil."""
    def rgb(T):
        t = T / 100.0
        r = 255.0 if t <= 66 else 329.7 * (t - 60) ** -0.1332
        g = 99.47 * np.log(t) - 161.12 if t <= 66 else 288.1 * (t - 60) ** -0.0755
        b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5 * np.log(t - 10) - 305.0)
        return np.clip(np.array([r, g, b]), 1.0, 255.0)
    return np.clip(rgb(float(teff)) / rgb(5772.0), 0.4, 1.3)


# ======================================================================================= texte et titres
def _font(size, mono=False):
    from PIL import ImageFont
    try:
        import matplotlib.font_manager as fm
        name = "DejaVu Sans Mono:bold" if mono else "DejaVu Sans:bold"
        return ImageFont.truetype(fm.findfont(name), size)
    except Exception:
        return ImageFont.load_default()


def year_label(t_myr: float) -> str:
    if t_myr < 100.0:            # naissance : tout va vite, on compte les années
        return f"AN {t_myr * 1e6:,.0f}".replace(",", " ")
    if t_myr < 999.5:
        return f"AN {t_myr:.0f} MILLIONS"
    return f"AN {t_myr / 1000:.2f} MILLIARDS".replace(".", ",")


TITLES = [  # (motif au début du message, titre court) ; le premier qui correspond l'emporte
    ("APPARITION DE LA VIE", "LA VIE APPARAÎT"),
    ("Fin de l'accrétion", "LA PLANÈTE EST FORMÉE"),
    ("L'océan de magma se solidifie", "LA CROÛTE SE FORME"),
    ("La surface se fige", "LA CROÛTE SE FORME"),
    ("L'étoile atteint la séquence principale", "L'ÉTOILE S'ALLUME"),
    ("Océan de magma", "UN OCÉAN DE MAGMA"),
    ("Premiers océans", "LES PREMIERS OCÉANS"),
    ("Fin de la glaciation globale", "LE DÉGEL"),
    ("Glaciation globale", "BOULE DE NEIGE"),
    ("Le supercontinent", "LE SUPERCONTINENT SE DISLOQUE"),
    ("Formation du supercontinent", "UN SUPERCONTINENT"),
    ("Les premiers continents", "LES PREMIERS CONTINENTS"),
    ("Premiers êtres vivants sur les terres", "LA VIE CONQUIERT LES TERRES"),
    ("Plantes terrestres", "LES PLANTES TERRESTRES"),
    ("Multicellularité", "LES PREMIERS ÊTRES PLURICELLULAIRES"),
    ("Prédation", "LES PREMIERS PRÉDATEURS"),
    ("Premiers yeux", "LES PREMIERS YEUX"),
    ("Yeux à lentille", "DES YEUX À LENTILLE"),
    ("Mâchoires", "LES MÂCHOIRES"),
    ("Dents", "LES DENTS"),
    ("Nage musculaire", "LA NAGE MUSCULAIRE"),
    ("Carapaces", "LES CARAPACES"),
    ("Marche sur la terre ferme", "LA MARCHE SUR LA TERRE FERME"),
    ("Organismes visibles", "DES ORGANISMES VISIBLES À L'ŒIL NU"),
    ("Grands animaux", "LES GRANDS ANIMAUX"),
    ("Animaux", "LES ANIMAUX"),
    ("Grandes cellules", "DE GRANDES CELLULES"),
    ("Fixation du carbone", "LA FIXATION DU CARBONE"),
    ("Nouveau métabolisme — photosynthèse oxygénique", "LA PHOTOSYNTHÈSE À OXYGÈNE"),
    ("Nouveau métabolisme", "NOUVEAU MÉTABOLISME"),
    ("Extinction de masse", "EXTINCTION DE MASSE"),
    ("Impact géant", "IMPACT GÉANT"),
    ("L'impact fait bouillir", "LES OCÉANS BOUILLENT"),
    ("Des microbes réfugiés", "LA VIE REVIENT DES PROFONDEURS"),
    ("Régime géodynamique", "LA TECTONIQUE CHANGE"),
    ("La convection du noyau", "UN CHAMP MAGNÉTIQUE NAÎT"),
    ("Un astéroïde", "UN GRAND IMPACT"),
    ("Une comète", "UN GRAND IMPACT"),
    ("Oxygénation", "L'OXYGÈNE ENVAHIT L'AIR"),
    ("Grande Oxydation", "L'OXYGÈNE ENVAHIT L'AIR"),
    ("Plus aucun être vivant", "LA VIE S'ÉTEINT"),
]
# nombre de fois qu'un même titre peut revenir (1 par défaut)
REPEAT = {"LA CROÛTE SE FORME": 2, "BOULE DE NEIGE": 3, "LE DÉGEL": 3, "IMPACT GÉANT": 3, "UN GRAND IMPACT": 2, "EXTINCTION DE MASSE": 4,
          "NOUVEAU MÉTABOLISME": 4}
SKIP = ("Le temps ralentit", "Fin de l'épisode", "Hiver d'impact", "Naissance de l'étoile", "La simulation s'arrête")
SKIP_CATEGORIES = ("horloge", "fin")


def captions(events, t_min, t_max, max_n=24):
    """Titres du film : événements majeurs de la chronique, avec un titre court et un sous-titre."""
    out = []
    for e in events:
        if (e["importance"] > 1 or not (t_min - 1e-6 <= e["time"] <= t_max + 1e-6) or e["category"] in SKIP_CATEGORIES
                or any(s in e["message"] for s in SKIP)):
            continue
        msg = e["message"]
        # pendant un épisode rapide, le message commence par « [épisode 3, an 4, mai] » : on titre sur la suite
        core = re.sub(r"^\[[^\]]*\]\s*", "", msg)
        title = next((tt for key, tt in TITLES if core.lower().startswith(key.lower())), None)
        if title is None:                    # titre par défaut : la première proposition, coupée à un mot
            title = core.split(" :")[0].split(" (")[0].split(". ")[0].upper()
            if len(title) > 36:
                title = title[:36].rsplit(" ", 1)[0] + "…"
        if sum(1 for c in out if c["title"] == title) >= REPEAT.get(title, 1):
            continue
        sub = core.split(" : ", 1)[1] if " : " in core else core
        sub = sub.split(" ; ")[0].split(". ")[0]
        if len(sub) > 78:
            sub = sub[:76].rsplit(" ", 1)[0] + "…"
        if out and out[-1]["title"] == title and e["time"] - out[-1]["t"] < 30:
            continue
        out.append({"t": e["time"], "title": title, "sub": sub, "msg": msg})
    return out[:max_n]


# ================================================================================================ montage
def timeline(data: FilmData, fps: int, caps, birth_s=45.0, main_s=100.0, hold_s=0.7, cap_s=3.4,
             max_delay_s=5.0):
    """Montage : liste des (temps simulé, titre affiché ou None, avancement du titre) pour chaque image.

    * **Naissance** (impacts, océan de magma, croûte, pluie) : ``birth_s`` secondes, réparties également entre
      les étapes que la simulation a enregistrées. Elle les enregistre à chaque changement net et à intervalles
      réguliers (en échelle logarithmique) dans chaque phase : une phase lente qui dure longtemps reçoit
      autant de temps d'écran qu'elle compte d'étapes.
    * **Vie de la planète** : ``main_s`` secondes ; le temps simulé avance plus lentement au début (les
      premières centaines de Ma sont les plus agitées).
    * **Titres** : le temps continue d'avancer pendant qu'un titre est affiché (``cap_s`` secondes) ; il ne
      s'arrête que ``hold_s`` secondes au moment de l'événement. Les titres proches s'enchaînent ; un titre
      qui attendrait plus de ``max_delay_s`` secondes est abandonné."""
    t = data.t
    t0, t1 = float(t[0]), float(t[-1])
    tb = data.meta.get("birth_end")
    knots_t, knots_s = [], []
    if tb is not None and t0 < tb <= t1:
        tk = list(t[t <= tb + 1e-9])
        if len(tk) >= 2:
            knots_t = tk
            knots_s = list(np.linspace(0.0, birth_s, len(tk)))
    start = knots_t[-1] if knots_t else t0
    s0 = knots_s[-1] if knots_s else 0.0
    if t1 > start:
        grid = np.linspace(start, t1, 4000)
        w = 1.0 + 3.0 * np.exp(-(grid - start) / 400.0)
        cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(grid))])
        cum = s0 + main_s * cum / cum[-1]
        knots_t = knots_t[:-1] + list(grid)
        knots_s = knots_s[:-1] + list(cum)
    knots_t, knots_s = np.array(knots_t), np.array(knots_s)
    total = float(knots_s[-1])
    n = int(total * fps)
    times = [float(np.interp(k / fps, knots_s, knots_t)) for k in range(n + 1)]
    # arrêts sur les événements, puis titres qui s'enchaînent
    pending = sorted(caps, key=lambda c: c["t"])
    out = []
    shows = []                      # (début, fin, titre) en indices d'images de sortie
    busy_until = -1
    n_hold, n_cap, n_delay = int(hold_s * fps), int(cap_s * fps), int(max_delay_s * fps)
    for tt in times:
        while pending and pending[0]["t"] <= tt:
            c = pending.pop(0)
            here = len(out)
            start_i = max(here, busy_until)
            if start_i - here > n_delay:
                continue
            if start_i == here:     # l'événement est montré à son instant : le temps s'arrête un peu
                out.extend([c["t"]] * n_hold)
            elif start_i - here > fps:          # titre en retard sur l'image : on rappelle sa date
                from .events import format_time
                c = dict(c, sub=f"({format_time(c['t'])}) {c['sub']}")
            shows.append((start_i, start_i + n_cap, c))
            busy_until = start_i + n_cap
        out.append(tt)
    frames = []
    si = 0
    for i, tt in enumerate(out):
        while si < len(shows) and shows[si][1] <= i:
            si += 1
        cap, ph = None, 0.0
        if si < len(shows) and shows[si][0] <= i < shows[si][1]:
            b0, b1, c = shows[si]
            cap, ph = c, (i - b0) / max(b1 - b0, 1)
        frames.append((tt, cap, ph))
    return frames


def compose(gl, data, t, spin, clock, cap, cap_phase, intro=None, scale=4, flash=0.0):
    from PIL import Image, ImageDraw
    d = data.at(t)
    d["flash"] = flash
    low = render_globe(gl, d, spin, clock)
    if intro is not None and intro[1] > 0:          # la planète laisse la place au panneau, puis revient au centre
        low = np.roll(low, -int(round(58 * intro[1])), axis=1)
    im = Image.fromarray(low.clip(0, 255).astype(np.uint8)).resize((LOW_W * 2, LOW_H * 2), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    dr.fontmode = "1"
    f_big, f_mid, f_small = _font(17, mono=True), _font(13, mono=True), _font(11)
    # compteur d'années
    lab = year_label(t)
    bb = dr.textbbox((0, 0), lab, font=f_big)
    dr.rectangle([8, 8, 8 + bb[2] + 14, 8 + bb[3] + 10], fill=tuple(PAL["box"].astype(int)))
    dr.text((15, 12), lab, font=f_big, fill=tuple(PAL["text"].astype(int)))
    if intro is not None:
        rows, alpha = intro
        name_w = max(dr.textbbox((0, 0), nm, font=f_small)[2] for nm, _ in rows)
        w = name_w + 96
        x0, y0 = LOW_W * 2 - w - 22, 70
        if alpha > 0.02:
            dr.rectangle([x0, y0, x0 + w, y0 + 28 + 19 * len(rows)], fill=(20, 24, 40), outline=(214, 182, 92))
            dr.text((x0 + 10, y0 + 7), "RÈGLES DU MONDE", font=f_mid, fill=(120, 220, 200))
            for i, (name, on) in enumerate(rows):
                y = y0 + 30 + 19 * i
                dr.text((x0 + 10, y), name, font=f_small, fill=(235, 235, 240))
                dr.text((x0 + name_w + 20, y), "OUI" if on else "NON", font=f_small,
                        fill=(110, 200, 90) if on else (230, 90, 70))
                bx = x0 + name_w + 52
                dr.rectangle([bx, y + 1, bx + 34, y + 13], fill=(100, 190, 80) if on else (220, 80, 60))
                dr.rectangle([bx + (20 if on else 2), y + 3, bx + (32 if on else 14), y + 11], fill=(245, 245, 245))
    if cap is not None:
        a = min(1.0, cap_phase * 6, (1 - cap_phase) * 6)
        title, sub = cap["title"], cap["sub"]
        tb = dr.textbbox((0, 0), title, font=f_big)
        x = (LOW_W * 2 - tb[2]) // 2
        y = LOW_H * 2 - 58
        bg = np.array(im)
        col = tuple(int(255 * a + 12 * (1 - a)) for _ in range(3))
        dr.text((x + 1, y + 1), title, font=f_big, fill=(0, 0, 0))
        dr.text((x, y), title, font=f_big, fill=col)
        sb = dr.textbbox((0, 0), sub, font=f_small)
        xs = (LOW_W * 2 - sb[2]) // 2
        dr.text((xs, y + 26), sub, font=f_small, fill=tuple(int(c * a) for c in (200, 205, 220)))
    return im.resize((LOW_W * scale, LOW_H * scale), Image.NEAREST)


def render(npz_path, out_path=None, main_s=100.0, fps=30, birth_s=45.0, intro_s=4.0, end_s=4.0, scale=4,
           max_frames=None):
    data = FilmData(npz_path)
    gl = Globe(seed=7)
    caps = captions(data.events, float(data.t[0]), float(data.t[-1]))
    frames = timeline(data, fps, caps, birth_s=birth_s, main_s=main_s)
    intro_rows = [("VOLCANS", True), ("DÉRIVE DES CONTINENTS", True), ("GLACIATIONS", True),
                  ("ASTÉROÏDES", True), ("MUTATIONS", True), ("AIDE DE MA PART", False)]
    n_in = int(intro_s * fps)
    ease = lambda u: 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))
    seq = [(float(data.t[0]), None, 0.0, (intro_rows, 1.0 - ease((k - 0.75 * n_in) / (0.25 * n_in))))
           for k in range(n_in)]
    seq += [(t, c, ph, None) for t, c, ph in frames]
    fate = data.meta.get("fate") or ""
    end_cap = {"title": data.meta.get("planet", "").upper(), "sub": (fate.split(". ")[0][:78] if fate else
                                                                       "fin de la simulation")}
    seq += [(float(data.t[-1]), end_cap, k / (end_s * fps), None) for k in range(int(end_s * fps))]
    if max_frames:
        seq = seq[:max_frames]
    out_path = out_path or os.path.join(os.path.dirname(os.path.abspath(npz_path)), "film.mp4")
    W, H = LOW_W * scale, LOW_H * scale
    ff = shutil.which("ffmpeg")
    proc = None
    gif_frames = []
    if ff and out_path.endswith(".mp4"):
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                 "-crf", "18", "-preset", "medium", out_path], stdin=subprocess.PIPE)
    elif out_path.endswith(".mp4"):
        out_path = out_path[:-4] + ".gif"
    flash_at = list(data.t[data.s["flash"] > 0.5])            # instants des impacts géants
    flash_clock = -1e9
    for k, (t, cap, ph, intro) in enumerate(seq):
        clock = k / fps
        spin = clock * 2 * np.pi / 24.0
        while flash_at and t >= flash_at[0]:                   # l'impact vient d'avoir lieu à l'écran
            flash_at.pop(0)
            flash_clock = clock
        flash = float(np.exp(-(clock - flash_clock) / 0.18)) if clock - flash_clock < 1.0 else 0.0
        im = compose(gl, data, t, spin, clock, cap, ph, intro=intro, scale=scale, flash=flash)
        if proc is not None:
            proc.stdin.write(im.tobytes())
        elif k % 3 == 0:
            gif_frames.append(im.resize((W // 2, H // 2)))
    if proc is not None:
        proc.stdin.close()
        proc.wait()
    else:
        gif_frames[0].save(out_path, save_all=True, append_images=gif_frames[1:], duration=int(3000 / fps), loop=0)
    return out_path, len(seq)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dossier", help="dossier de sortie d'une simulation (qui contient film.npz), ou le fichier lui-même")
    p.add_argument("--sortie", default=None, help="fichier vidéo (défaut : film.mp4 dans le dossier)")
    p.add_argument("--duree", type=float, default=100.0,
                   help="durée de la vie de la planète, après sa naissance (s ; titres de début et de fin en plus)")
    p.add_argument("--duree-naissance", type=float, default=45.0,
                   help="durée de la naissance : impacts géants, océan de magma, croûte, pluie (s)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--image", type=float, default=None, metavar="MA",
                   help="n'écrit qu'une image (PNG) de la planète à cet âge, pour un aperçu")
    a = p.parse_args()
    npz = a.dossier if a.dossier.endswith(".npz") else os.path.join(a.dossier, "film.npz")
    if a.image is not None:
        data = FilmData(npz)
        im = compose(Globe(seed=7), data, a.image, 0.0, 0.0, None, 0.0)
        out = a.sortie or os.path.join(os.path.dirname(os.path.abspath(npz)), f"planete_{a.image:.0f}Ma.png")
        im.save(out)
        print(out)
        return
    out, n = render(npz, a.sortie, main_s=a.duree, fps=a.fps, birth_s=a.duree_naissance)
    print(f"{out} ({n} images)")


if __name__ == "__main__":
    main()

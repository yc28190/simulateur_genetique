"""Vues rapprochées de la visionneuse : du globe au site, aux molécules, à la première cellule, aux cellules.

Chaque scène est dessinée en pixel art (320 × 180, comme le globe) d'après l'état simulé à l'instant regardé :

* **Site** (``chem`` : ``PrebioticWorld.summary``) : le réacteur le plus avancé de la planète, une source
  hydrothermale (cheminées dont les fissures rougeoient selon la température de l'eau, fumées), une mare
  volcanique ou un rivage. Les bulles sont les vésicules formées (au-delà de la concentration critique des
  molécules grasses) ; sous ce seuil, de fines gouttelettes. Après l'apparition de la vie, des cellules y vivent.
* **Molécules** : le contenu d'un pore du réacteur. Les polymères sont tirés selon leur abondance et dessinés
  maillon par maillon (A ambre, B cyan) ; les catalyseurs du réseau autocatalytique brillent ; la nourriture
  (monomères à trimères) forme de petits points ; les molécules grasses, des têtards (tête polaire, queue
  grasse), d'autant plus nombreux qu'elles sont abondantes ; les vésicules, des anneaux de ces molécules.
* **Première cellule** : la vésicule qui a enfermé le premier réseau capable de se reproduire, avec ses
  catalyseurs et ses polymères (``Simulation.first_cell``).
* **Cellules** (``life`` : ``Biosphere.life_summary``) : une goutte d'eau peuplée des espèces dominantes, en
  proportion de leur biomasse, dessinées d'après leur corps (``portraits``), à l'échelle réelle (barre
  d'échelle) : elles nagent si elles nagent, certaines se divisent, les prédatrices englobent leurs proies.

Les positions et les mouvements sont un décor tiré au hasard (graine fixe), animé par l'horloge de l'écran ;
les quantités, les tailles, les formes et les molécules viennent de la simulation.
"""
from __future__ import annotations

import io
import zlib

import numpy as np

from .film import LOW_H, LOW_W, _value_noise
from .portraits import _cell, _flagellum, _rgb, _shade, metabolism_color

W, H = LOW_W, LOW_H
SITE_TITLES = {"vent": "LA SOURCE HYDROTHERMALE", "pool": "LA MARE VOLCANIQUE", "shore": "LE RIVAGE"}
COL_A, COL_B = _rgb("#f2b94a"), _rgb("#5ac8f0")


def _rng(*keys):
    return np.random.default_rng(zlib.crc32("|".join(str(k) for k in keys).encode()))


def _gradient(top, bottom, left=None, right=None):
    """Fond dégradé vertical (et horizontal si ``left``/``right``), tramé pour le pixel art."""
    y = np.linspace(0, 1, H)[:, None, None]
    img = np.asarray(top, float)[None, None, :] * (1 - y) + np.asarray(bottom, float)[None, None, :] * y
    img = np.broadcast_to(img, (H, W, 3)).copy()
    if left is not None:
        x = np.linspace(0, 1, W)[None, :, None]
        img = img * 0.5 + (np.asarray(left, float) * (1 - x) + np.asarray(right, float) * x) * 0.5
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0 - 0.5
    img += np.tile(bayer, (H // 4 + 1, W // 4 + 1))[:H, :W, None] * 6.0
    return np.clip(img, 0, 255).astype(np.uint8)


def _streaks(d, rng, n, col, clock, speed=6.0):
    """Rais de lumière obliques qui dérivent lentement."""
    for k in range(n):
        x0 = (rng.uniform(0, W * 1.5) + clock * speed) % (W * 1.5) - W * 0.25
        ln = rng.uniform(30, 70)
        d.line([(x0, -5), (x0 - ln * 0.5, ln)], fill=col, width=int(rng.integers(2, 5)))


def _image(arr):
    from PIL import Image
    return Image.fromarray(arr, "RGB")


def _png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _main_reactor(chem):
    if not chem or not chem.get("reacteurs"):
        return None
    return chem["reacteurs"][chem.get("principal", 0)]


# ============================================================================================ site
def _chimney(d, rng, cx, base, h, w, glow, clock):
    """Cheminée hydrothermale : profil bosselé, roche tachetée, fissures rougeoyantes, fumée noire."""
    prof = []
    for k in range(int(h)):
        y = base - k
        ww = w * (0.75 + 0.25 * np.sin(k / 6.0 + cx) + 0.12 * np.sin(k / 2.3)) * (1 - 0.35 * k / h)
        prof.append((y, ww))
    rock, dark = _rgb("#5d4f63"), _rgb("#3a3040")
    for y, ww in prof:
        d.line([(cx - ww, y), (cx + ww, y)], fill=rock)
    for _ in range(int(h * w / 9)):                          # taches sombres
        y, ww = prof[int(rng.integers(0, len(prof)))]
        x = cx + rng.uniform(-ww, ww)
        d.point([(int(x), int(y))], fill=dark)
    hot = tuple(int(v) for v in np.clip(np.array(_rgb("#e0893a")) * (0.45 + 0.55 * glow), 0, 255))
    for _ in range(4):                                       # fissures : elles serpentent
        k = int(rng.integers(3, max(int(h) - 8, 4)))
        x = rng.uniform(-0.5, 0.5)
        pts = []
        for j in range(int(rng.integers(12, 34))):
            if k + j >= len(prof):
                break
            y, ww = prof[k + j]
            x = float(np.clip(x + rng.normal(0, 0.12), -0.85, 0.85))
            pts.append((cx + x * ww, y))
        if len(pts) > 1 and glow > 0.05:
            d.line(pts, fill=_shade(hot, 0.6), width=2)
            d.line(pts, fill=hot, width=1)
    top_y, top_w = prof[-1]
    d.rectangle([cx - top_w - 1, top_y - 2, cx + top_w + 1, top_y], fill=_rgb("#b5937e"))
    for j in range(14):                                      # fumée noire qui monte
        u = (clock * 0.35 + j / 14.0) % 1.0
        y = top_y - 4 - u * 70
        x = cx + np.sin(u * 6 + j) * (2 + 10 * u)
        r = 2 + 5 * u
        g = int(18 + 25 * u)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(g, g, g + 6))


def _bubble(d, x, y, r):
    d.ellipse([x - r, y - r, x + r, y + r], outline=(225, 235, 250))
    if r >= 4:
        d.point([(int(x - r * 0.4), int(y - r * 0.4))], fill=(255, 255, 255))


def render_site(chem, life, seed, clock):
    from PIL import ImageDraw
    r = _main_reactor(chem)
    fc = (life or {}).get("premiere_cellule") if life else None
    kind = (r or {}).get("site") or (fc or {}).get("site") or "vent"
    rng = _rng(seed, "site", kind)
    if kind == "vent":
        img = _image(_gradient(_rgb("#13203f"), _rgb("#060a14")))
    elif kind == "pool":
        img = _image(_gradient(_rgb("#3b4a5c"), _rgb("#2a2630")))
    else:
        img = _image(_gradient(_rgb("#7fb3d5"), _rgb("#d8c58f")))
    d = ImageDraw.Draw(img)
    T = float((r or fc or {}).get("T", 330.0))
    glow = float(np.clip((T - 290.0) / 90.0, 0.0, 1.0))
    if kind == "vent":
        _streaks(d, rng, 7, (24, 36, 66), clock, 3.0)
        n = 5
        for k in range(n):
            cx = 30 + k * (W - 60) / (n - 1) + rng.uniform(-10, 10)
            h = rng.uniform(70, 150) if k % 2 else rng.uniform(55, 110)
            _chimney(d, rng, cx, H - 4, h, rng.uniform(10, 17), glow, clock + k)
        d.rectangle([0, H - 6, W, H], fill=_rgb("#2c2430"))
    elif kind == "pool":
        d.ellipse([40, 95, W - 40, H + 30], fill=_rgb("#1f6f8f"), outline=_rgb("#4a3e46"), width=4)
        for k in range(30):                                  # pluie
            x = (rng.uniform(0, W) + clock * 40) % W
            y = (rng.uniform(0, H) + clock * 90) % H
            d.line([(x, y), (x - 3, y + 7)], fill=(150, 170, 200))
    else:
        for k in range(5):                                   # vagues
            y = 70 + k * 14 + 3 * np.sin(clock + k)
            d.line([(0, y), (W, y + 4)], fill=(235, 245, 250), width=2)
    # molécules grasses : gouttelettes sous le seuil, vésicules au-delà
    nv = int((r or {}).get("vesicules", 0))
    amph = float((r or {}).get("amphiphiles", 0)) / max(float((r or {}).get("seuil_vesicules", 900)), 1.0)
    n_drop = int(np.clip(amph * 40, 0, 60)) if r else 0
    for j in range(n_drop):
        u = (clock * 0.05 + rng.uniform()) % 1.0
        x, y = rng.uniform(10, W - 10) + 3 * np.sin(clock + j), H - 10 - u * (H - 20)
        d.point([(int(x), int(y))], fill=(200, 215, 235))
    for j in range(min(nv, 25)):
        u = (clock * 0.06 + rng.uniform()) % 1.0
        x = rng.uniform(15, W - 15) + 4 * np.sin(clock * 0.8 + j)
        y = H - 12 - u * (H - 30)
        _bubble(d, x, y, rng.uniform(3, 8))
    # après l'apparition de la vie : des cellules autour des sources
    if life and life.get("especes"):
        _swarm(d, life, rng, clock, n=60, small=True)
    return img


# ============================================================================================ molécules
def _pore_background(rng, clock):
    from PIL import ImageDraw
    img = _image(_gradient(_rgb("#2b1838"), _rgb("#141c3c"), left=_rgb("#6a2a30"), right=_rgb("#101a40")))
    d = ImageDraw.Draw(img)
    _streaks(d, rng, 6, (92, 50, 70), clock, 2.0)
    # bord du pore : roche tachetée hors d'une ellipse bosselée
    noise = _value_noise((H, W), rng, 4)
    yy, xx = np.mgrid[0:H, 0:W]
    e = ((xx - W / 2) / (W * 0.47)) ** 2 + ((yy - H / 2) / (H * 0.44)) ** 2
    rock = e + 0.25 * noise > 1.0
    arr = np.asarray(img).copy()
    speck = rng.uniform(size=(H, W)) < 0.18
    arr[rock] = _rgb("#5a4c5c")
    arr[rock & speck] = _rgb("#3c3242")
    edge = rock & ~np.roll(rock, 1, axis=0) | rock & ~np.roll(rock, -1, axis=1)
    arr[edge] = _rgb("#2a2230")
    return _image(arr), ~rock


def _chain(d, seq, x, y, ang, rng, bright=False, active=False, bead=2, dark=False):
    """Un polymère, maillon par maillon (A ambre, B cyan), en marche au hasard persistante ; ``dark`` : teintes
    foncées, pour se détacher sur le cytoplasme clair de la première cellule."""
    pts = []
    for ch in seq:
        pts.append((x, y, ch))
        ang += rng.normal(0, 0.45)
        x += np.cos(ang) * (bead + 1)
        y += np.sin(ang) * (bead + 1)
    if bright:                                               # catalyseur du réseau : halo
        for px, py, _ in pts:
            d.ellipse([px - bead - 1, py - bead - 1, px + bead + 1, py + bead + 1], fill=(255, 250, 220))
    for px, py, ch in pts:
        col = COL_A if ch == "A" else COL_B
        if dark:
            col = _rgb("#a5600f") if ch == "A" else _rgb("#1f6f9f")
        if active and not bright:
            col = _shade(col, 1.25)
        d.rectangle([px - bead / 2, py - bead / 2, px + bead / 2, py + bead / 2], fill=col)


def _amphiphile(d, x, y, ang, phase):
    tail = [(x - np.cos(ang) * k * 1.6 + np.sin(ang) * np.sin(k + phase) * 0.9,
             y - np.sin(ang) * k * 1.6 - np.cos(ang) * np.sin(k + phase) * 0.9) for k in range(1, 5)]
    d.line([(x, y)] + tail, fill=(240, 205, 90))
    d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(110, 185, 255))


def _vesicle(d, cx, cy, R, fill=None):
    if fill is not None:
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=fill)
    n = max(int(2 * np.pi * R / 2.6), 8)
    for k in range(n):
        a = 2 * np.pi * k / n
        d.rectangle([cx + np.cos(a) * R - 1, cy + np.sin(a) * R - 1, cx + np.cos(a) * R + 1, cy + np.sin(a) * R + 1],
                    fill=(110, 185, 255))


def _inside(mask, x, y):
    xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
    return bool(mask[yi, xi])


def render_molecules(chem, seed, clock):
    from PIL import ImageDraw
    r = _main_reactor(chem)
    rng = _rng(seed, "pore")
    img, water = _pore_background(rng, clock)
    d = ImageDraw.Draw(img)
    if r is None:
        return img
    mols = r.get("molecules") or []
    food = [(q, n) for q, n, *_ in mols if len(q) <= 3]
    poly = [(q, n, cat, act) for q, n, cat, act in mols if len(q) >= 4]
    rd = _rng(seed, "pore", "dérive")
    # nourriture : petits points qui s'agitent
    n_food = 90
    for j in range(n_food):
        x = rd.uniform(20, W - 20) + 4 * np.sin(clock * 2.1 + j)
        y = rd.uniform(15, H - 15) + 4 * np.cos(clock * 1.7 + j * 1.3)
        if _inside(water, x, y):
            q = food[int(rd.integers(0, len(food)))][0] if food else "A"
            d.point([(int(x), int(y))], fill=_shade(COL_A if q[0] == "A" else COL_B, 0.85))
    # polymères tirés selon leur abondance ; les catalyseurs du réseau toujours présents
    if poly:
        w = np.array([n for _, n, _, _ in poly], float)
        idx = list(rd.choice(len(poly), size=min(46, 4 * len(poly)), p=w / w.sum()))
        idx += [k for k, (_, _, cat, _) in enumerate(poly) if cat]
        for j, k in enumerate(idx):
            q, _, cat, act = poly[k]
            x = rd.uniform(30, W - 30) + 3 * np.sin(clock * 0.9 + j)
            y = rd.uniform(25, H - 25) + 3 * np.cos(clock * 0.7 + j)
            if _inside(water, x, y):
                _chain(d, q, x, y, rd.uniform(0, 2 * np.pi) + 0.2 * np.sin(clock + j), _rng(seed, q, j),
                       bright=cat, active=act)
    # molécules grasses (têtards) et vésicules
    ratio = float(r.get("amphiphiles", 0)) / max(float(r.get("seuil_vesicules", 900)), 1.0)
    for j in range(int(np.clip(ratio * 35, 0, 60))):
        x = rd.uniform(25, W - 25) + 5 * np.sin(clock * 1.3 + j * 0.7)
        y = rd.uniform(20, H - 20) + 5 * np.cos(clock * 1.1 + j)
        if _inside(water, x, y):
            _amphiphile(d, x, y, rd.uniform(0, 2 * np.pi), clock * 3 + j)
    for j in range(min(int(r.get("vesicules", 0)), 4)):
        x = rd.uniform(60, W - 60) + 6 * np.sin(clock * 0.4 + j)
        y = rd.uniform(45, H - 45) + 6 * np.cos(clock * 0.3 + j)
        _vesicle(d, x, y, rd.uniform(9, 14), fill=(40, 46, 80))
    return img


# ============================================================================================ première cellule
def render_first_cell(life, seed, clock):
    from PIL import ImageDraw
    fc = (life or {}).get("premiere_cellule")
    rng = _rng(seed, "premiere")
    img, water = _pore_background(rng, clock)
    d = ImageDraw.Draw(img)
    rd = _rng(seed, "premiere", "dérive")
    for j in range(40):                                      # molécules grasses libres
        x = rd.uniform(25, W - 25) + 5 * np.sin(clock * 1.3 + j * 0.7)
        y = rd.uniform(20, H - 20) + 5 * np.cos(clock * 1.1 + j)
        if _inside(water, x, y) and (x - W / 2) ** 2 + (y - H / 2) ** 2 > 60 ** 2:
            _amphiphile(d, x, y, rd.uniform(0, 2 * np.pi), clock * 3 + j)
    if not fc:
        return img
    R = 46 + 1.5 * np.sin(clock * 1.2)                       # la cellule « respire »
    cx, cy = W / 2, H / 2
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=_rgb("#e8cf6a"))
    arr = np.asarray(img).copy()                             # cytoplasme granuleux
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 < (R - 2) ** 2
    grain = rng.uniform(size=(H, W)) < 0.12
    arr[inside & grain] = _rgb("#d4b95a")
    img = _image(arr)
    d = ImageDraw.Draw(img)
    _vesicle(d, cx, cy, R)
    mols = fc.get("molecules") or []
    for j, (q, cat) in enumerate(mols[:14]):
        a = 2 * np.pi * j / max(len(mols[:14]), 1) + 0.15 * np.sin(clock * 0.5)
        rr = 14 + 18 * ((j * 7) % 5) / 4
        x, y = cx + np.cos(a) * rr - 6, cy + np.sin(a) * rr * 0.8
        _chain(d, q, x, y, a + np.pi / 2, _rng(seed, "fc", q), bright=cat, active=cat, bead=3, dark=True)
    return img


# ============================================================================================ cellules
def _scene_scale(species):
    """Pixels par mètre de la scène (échelle linéaire, celle de la barre d'échelle)."""
    sizes = []
    for e in species:
        if e.get("cellules", 1) >= 1000 or e.get("organisation") in ("multicellulaire", "animal", "grand animal",
                                                                     "algue ou plante"):
            sizes.append(max(e.get("L", 1e-6), 1e-7))
        elif e.get("cellules", 1) >= 16:
            n = min(e.get("cellules", 16), 19)
            sizes.append(2 * e.get("rayon_cellule", 1e-6) * np.sqrt(n) * 1.8)
        else:
            sizes.append(2 * e.get("rayon_cellule", 1e-6) * np.sqrt(max(e.get("allongement", 1.0), 1.0)))
    if not sizes:
        return 12.0 / 1e-6
    # une cellule typique fait ~12 px, le plus grand organisme 80 px au plus (échelle linéaire)
    return float(min(12.0 / float(np.median(sizes)), 80.0 / max(sizes)))


def _draw_individual(d, e, x, y, k_px, rng, clock, dividing=False):
    col = metabolism_color(e.get("metabolisme", ""))
    n = e.get("cellules", 1)
    org = e.get("organisation", "")
    r = max(e.get("rayon_cellule", 1e-6) * k_px, 1.5)
    if n >= 1000 or org in ("multicellulaire", "animal", "grand animal", "algue ou plante"):
        from .portraits import _multicell
        a = max(e.get("L", 1e-6) * k_px / 2, 6)
        _multicell(d, e, col, rng, cx=x, cy=y, a=a)
        return
    if n >= 16 or org == "colonie":
        m = int(min(max(n, 2), 19))
        pts, ring = [(0.0, 0.0)], 1
        while len(pts) < m:
            for j in range(6 * ring):
                t = 2 * np.pi * j / (6 * ring)
                pts.append((np.cos(t) * ring * r * 1.8, np.sin(t) * ring * r * 1.7))
            ring += 1
        for px, py in sorted(pts[:m], key=lambda p: p[1]):
            _cell(d, x + px, y + py, r, r, col, rng, granules=0)
        return
    el = float(np.clip(e.get("allongement", 1.0), 1.0, 6.0))
    rx, ry = r * np.sqrt(el), max(r / np.sqrt(el), 1.5)
    if e.get("nage", 0) > 0 and rx >= 3:
        _flagellum(d, x - rx + 1, y, min(3 * rx, 18), col, phase=clock * 6)
    if dividing:
        off = rx * (0.6 + 0.3 * np.sin(clock * 2))
        _cell(d, x - off, y, rx, ry, col, rng, nucleus=e.get("rayon_cellule", 0) >= 5e-6, granules=2)
        _cell(d, x + off, y, rx, ry, col, rng, nucleus=e.get("rayon_cellule", 0) >= 5e-6, granules=2)
    else:
        _cell(d, x, y, rx, ry, col, rng, nucleus=e.get("rayon_cellule", 0) >= 5e-6, granules=3)


def _swarm(d, life, rng, clock, n=36, small=False, k_px=None):
    """Individus des espèces dominantes, en proportion de leur biomasse, qui se déplacent."""
    sp = life.get("especes") or []
    if not sp:
        return
    k_px = k_px if k_px is not None else _scene_scale(sp)
    counts = [max(1, int(round(e.get("part", 0) * n))) for e in sp]
    j = 0
    for e, c in zip(sp, counts):
        for i in range(c):
            ri = _rng("indiv", e["id"], i)
            x0, y0 = ri.uniform(15, W - 15), ri.uniform(15, H - 15)
            v = float(np.clip(np.log10(max(e.get("nage", 0.0), 1e-9) / 1e-7), 0, 3))   # nageurs : plus de chemin
            amp = 4 + 14 * v
            x = (x0 + amp * np.sin(clock * 0.3 * (1 + v) + ri.uniform(0, 6))) % W
            y = (y0 + amp * 0.6 * np.cos(clock * 0.25 * (1 + v) + ri.uniform(0, 6))) % H
            if small:
                col = metabolism_color(e.get("metabolisme", ""))
                d.rectangle([x, y, x + 1, y + 1], fill=col)
            else:
                _draw_individual(d, e, x, y, k_px, ri, clock, dividing=(ri.uniform() < 0.12))
            j += 1


def render_cells(life, seed, clock):
    from PIL import ImageDraw
    rng = _rng(seed, "cellules")
    img = _image(_gradient(_rgb("#3a9aa8"), _rgb("#1f6680")))
    d = ImageDraw.Draw(img)
    _streaks(d, rng, 6, (80, 170, 180), clock, 4.0)
    for _ in range(120):                                     # particules en suspension
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        d.point([(int(x + 3 * np.sin(clock + x)), int(y))], fill=(120, 200, 205))
    sp = (life or {}).get("especes") or []
    if not sp:
        return img
    k_px = _scene_scale(sp)
    # prédation : une prédatrice englobe une proie
    pred = next((e for e in sp if e.get("phago", 0) > 0.3), None)
    _swarm(d, life, rng, clock, n=34, k_px=k_px)
    if pred is not None:
        prey = next((e for e in sp if e is not pred), pred)
        x, y = W * 0.62 + 6 * np.sin(clock * 0.4), H * 0.55
        _draw_individual(d, prey, x + 8, y, k_px, _rng("proie"), clock)
        _draw_individual(d, pred, x, y, k_px, _rng("prédatrice"), clock)
    # barre d'échelle
    bar_m = _nice_length(40.0 / k_px)
    px = bar_m * k_px
    d.rectangle([10, H - 12, 10 + px, H - 10], fill=(240, 240, 240))
    return img, bar_m


def _nice_length(m):
    exp = np.floor(np.log10(m))
    for f in (1, 2, 5, 10):
        if f * 10 ** exp >= m * 0.8:
            return float(f * 10 ** exp)
    return float(10 ** (exp + 1))


def length_words(m):
    if m < 1e-3:
        return f"{m * 1e6:.3g} µm"
    if m < 1e-2:
        return f"{m * 1e3:.3g} mm"
    if m < 1.0:
        return f"{m * 1e2:.3g} cm"
    return f"{m:.3g} m"


# ============================================================================================ ce qui est disponible
def describe(chem, life, t):
    """Les vues rapprochées disponibles à l'instant ``t``, avec leur titre et leur légende."""
    from .film import year_label
    out = {"site": None, "molecules": None, "cellule": None, "cellules": None}
    r = _main_reactor(chem)
    fc = (life or {}).get("premiere_cellule") if life else None
    if r is not None:
        T = r["T"] - 273.15
        reseau = (f"un réseau autocatalytique de {r['reseau']} réactions" if r["reseau"] >= 2
                  else "pas encore de réseau autocatalytique")
        if r["vesicules"] > 0:
            ves = f"{r['vesicules']} vésicule{'s' if r['vesicules'] > 1 else ''} (bulles de molécules grasses)"
        else:
            ves = (f"pas de vésicule : {r['amphiphiles']} molécules grasses, il en faut {r['seuil_vesicules']} "
                   f"pour qu'elles s'assemblent")
        out["site"] = {"titre": SITE_TITLES.get(r["site"], "LE SITE"),
                       "texte": f"eau à {T:.0f} °C ; {ves} ; {reseau}."}
        out["molecules"] = {"titre": "DANS UN PORE DU RÉACTEUR",
                            "texte": f"{r['n_molecules']:,} molécules".replace(",", " ")
                                     + f", la plus longue de {r['plus_long']} maillons (A ambre, B cyan) ; {reseau}"
                                     f"{' (ses catalyseurs brillent)' if r['reseau'] >= 2 else ''} ; "
                                     f"têtards : molécules grasses."}
    elif fc is not None:
        out["site"] = {"titre": SITE_TITLES.get(fc["site"], "LE SITE"),
                       "texte": "là où la vie est apparue ; points de couleur : les cellules qui y vivent."}
    if fc is not None:
        out["cellule"] = {"titre": "LA PREMIÈRE CELLULE",
                          "texte": f"{fc['espece']}, {year_label(fc['t']).lower()} : une vésicule enferme un réseau "
                                   f"de {fc['reseau']} réactions qui s'entretiennent (catalyseurs brillants) ; elle "
                                   f"grandit et se divise."}
    if life and life.get("especes"):
        k_px = _scene_scale(life["especes"])
        bar = _nice_length(40.0 / k_px)
        out["cellules"] = {"titre": "LES ÊTRES VIVANTS",
                           "texte": f"une goutte d'eau, à l'échelle (barre : {length_words(bar)}) ; les "
                                    f"{len(life['especes'])} espèces dominantes en proportion de leur biomasse."}
    return out


def render(view, chem, life, t, clock, seed=0):
    """PNG de la vue rapprochée ``view`` (site, molecules, cellule, cellules)."""
    if view == "site":
        img = render_site(chem, life, seed, clock)
    elif view == "molecules":
        img = render_molecules(chem, seed, clock)
    elif view == "cellule":
        img = render_first_cell(life, seed, clock)
    else:
        res = render_cells(life, seed, clock)
        img = res[0] if isinstance(res, tuple) else res
    return _png(img)

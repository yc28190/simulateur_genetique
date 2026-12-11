"""Portraits en pixel art des espèces vivantes, dessinés d'après leur corps simulé (``Biosphere.life_summary``).

Rien n'est dessiné « à la main » : la forme vient des grandeurs du phénotype.

* **Cellule seule** : taille (échelle logarithmique du rayon), allongement, aplatissement. Un noyau pour une
  grande cellule (≥ 5 µm), des pseudopodes pour une cellule prédatrice, un flagelle si elle nage. La couleur
  du cytoplasme suit le métabolisme (pourpre pour la photosynthèse sans oxygène, vert pour la photosynthèse
  oxygénique, brun pour la méthanogenèse…).
* **Colonie** : jusqu'à 19 cellules, en amas, ou en filament si la souche est allongée.
* **Pluricellulaire** : corps de profil, l'avant à droite et le dos en haut, aux proportions longueur ×
  hauteur. Ses organes sont placés et dimensionnés d'après leurs gènes, comme dans le bestiaire du rapport
  (``viz._draw_organism``) : yeux, bouche, appendices, carapace, branchies, lames photosynthétiques.
"""
from __future__ import annotations

import io
import zlib

import numpy as np

W, H = 96, 64                     # image de travail (pixels « art »)
SCALE = 2                         # agrandissement sans lissage


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


METABOLISM_COLORS = [             # (mot-clé, couleur du cytoplasme) ; le premier qui correspond l'emporte
    ("oxygénique", "#4f9a3c"),
    ("pompe à protons", "#c06aa0"),
    ("photosynthèse", "#9b5fb5"),
    ("méthanogenèse", "#a8743f"),
    ("oxydation du méthane", "#3f9a8c"),
    ("sulf", "#c9a83a"),
    ("fer", "#b5562e"),
    ("respiration", "#d08a5a"),
    ("fermentation", "#c9b48a"),
    ("matière organique", "#c9b48a"),
]


def metabolism_color(name: str):
    low = (name or "").lower()
    for key, col in METABOLISM_COLORS:
        if key in low:
            return _rgb(col)
    return _rgb("#8aa0b0")


def _shade(c, f):
    return tuple(int(np.clip(v * f, 0, 255)) for v in c)


def _rng(e):
    return np.random.default_rng(zlib.crc32(str(e.get("id", 0)).encode()))


def _cell(d, cx, cy, rx, ry, col, rng, nucleus=False, granules=3):
    """Une cellule : membrane, cytoplasme, reflet, granules (et noyau)."""
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col, outline=_shade(col, 0.45))
    if rx >= 4 and ry >= 3:
        d.point([(int(cx - rx * 0.45), int(cy - ry * 0.5))], fill=_shade(col, 1.45))
        d.point([(int(cx - rx * 0.45) + 1, int(cy - ry * 0.5))], fill=_shade(col, 1.3))
    for _ in range(granules if rx >= 5 else 0):
        x = cx + rng.uniform(-0.5, 0.5) * rx
        y = cy + rng.uniform(-0.4, 0.4) * ry
        d.point([(int(x), int(y))], fill=_shade(col, 0.7))
    if nucleus:
        r = max(2, int(min(rx, ry) * 0.35))
        d.ellipse([cx - r + 1, cy - r, cx + r + 1, cy + r], fill=_shade(col, 0.6), outline=_shade(col, 0.4))


def _flagellum(d, x0, y0, length, col, phase=0.0):
    pts = [(x0 - k, y0 + 2.2 * np.sin(k / 3.0 + phase)) for k in range(0, int(length))]
    d.line(pts, fill=_shade(col, 0.55), width=1)


def _unicell(d, e, col, rng):
    r = float(np.clip(9 + 4.5 * np.log10(max(e["rayon_cellule"], 1e-7) / 5e-7), 7, 21))
    el = float(np.clip(e.get("allongement", 1.0), 1.0, 6.0))
    rx, ry = r * np.sqrt(el), r / np.sqrt(el)
    if e.get("plat", 1.0) < 0.4:
        ry *= 0.7
    rx, ry = min(rx, 34), max(ry, 4)
    cx, cy = W / 2 + 6, H / 2
    if e.get("nage", 0.0) > 0:
        _flagellum(d, cx - rx + 1, cy, min(28, 10 + rx), col, phase=rng.uniform(0, 6))
    if e.get("organisation") == "cellule prédatrice" or e.get("phago", 0) > 0.3:
        for a in rng.uniform(0, 2 * np.pi, 4):            # pseudopodes
            px, py = cx + np.cos(a) * rx * 0.95, cy + np.sin(a) * ry * 0.95
            pr = max(2.5, 0.3 * min(rx, ry))
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col, outline=_shade(col, 0.45))
    _cell(d, cx, cy, rx, ry, col, rng, nucleus=e["rayon_cellule"] >= 5e-6, granules=4)


def _colony(d, e, col, rng):
    n = int(min(max(e.get("cellules", 16), 2), 19))
    el = float(e.get("allongement", 1.0))
    r = 5
    if el > 2.0:                                           # filament
        for k in range(n):
            x = W / 2 - (n - 1) * (r * 1.7) / 2 + k * r * 1.7
            if x < 4 or x > W - 4:
                continue
            y = H / 2 + 3 * np.sin(k / 2.5)
            _cell(d, x, y, r, r * 0.8, col, rng, granules=1)
        return
    pts = [(0.0, 0.0)]                                     # amas : couronnes hexagonales
    ring = 1
    while len(pts) < n:
        for k in range(6 * ring):
            a = 2 * np.pi * k / (6 * ring)
            pts.append((np.cos(a) * ring * r * 1.8, np.sin(a) * ring * r * 1.7))
        ring += 1
    for x, y in sorted(pts[:n], key=lambda p: p[1]):
        _cell(d, W / 2 + x, H / 2 + y, r, r, col, rng, granules=1)


def _multicell(d, e, col, rng, cx=None, cy=None, a=26.0):
    L = max(e.get("L", 1.0), 1e-12)
    hb = float(np.clip(e.get("hauteur", L * 0.4) / L, 0.15, 0.9))
    # a : demi-longueur du corps (26 px dans un portrait ; à l'échelle dans une scène)
    b = float(np.clip(a * hb, min(6, a * 0.25), max(22, a * 0.9)))
    cx = W / 2 - 4 if cx is None else cx
    cy = H / 2 + 2 if cy is None else cy
    plant = e.get("organisation") == "algue ou plante"
    body = _shade(col, 1.1) if not plant else _rgb("#4f9a3c")
    organs = e.get("organes") or []

    def anchor(o):
        x = 0.5 - o["pos"]                                 # avant (pos 0) à droite
        dors = np.cos(2 * np.pi * o["angle"])
        rx = np.sqrt(max(1.0 - (2 * x) ** 2, 0.0))
        return cx + 2 * a * x, cy - dors * b * rx, dors

    behind = []
    front = []
    for o in organs:
        (behind if o["type"] in (1, 5) else front).append(o)
    for o in behind:                                       # appendices et lames, derrière le corps
        x, y, dors = anchor(o)
        l = min(o["size"], 2.0) * 2 * a
        for j in range(min(o.get("repeat", 1), 5)):
            xx = x + (j - (min(o.get("repeat", 1), 5) - 1) / 2) * 5
            if o["type"] == 5:
                dd = -1 if dors >= 0 else 1
                d.polygon([(xx, y), (xx - 0.25 * l, y + dd * 0.5 * l), (xx, y + dd * l), (xx + 0.25 * l, y + dd * 0.5 * l)],
                          fill=_rgb("#5fb04a"), outline=_rgb("#2f6a2a"))
                continue
            name = o.get("name", "")
            if "bras" in name or "tentacule" in name:
                dx, dy = 0.55 * l, 0.45 * l * (1 if dors <= 0 else -1)
            elif o["pos"] > 0.75 and abs(np.sin(2 * np.pi * o["angle"])) < 0.5 and dors > -0.5:
                dx, dy = -l, 0.0                           # queue
            elif dors < -0.5:
                dx, dy = -0.15 * l, l                      # patte
            elif dors > 0.5:
                dx, dy = -0.3 * l, -0.8 * l                # appendice dorsal
            else:
                dx, dy = -0.6 * l, 0.5 * l
            wdt = 1 + int(round(2.5 * o.get("power", 0.3)))
            d.line([(xx, y), (xx + dx, y + dy)], fill=_shade(col, 0.6), width=wdt)
    d.ellipse([cx - a, cy - b, cx + a, cy + b], fill=body, outline=_shade(body, 0.45))
    d.line([(cx - a * 0.6, cy - b * 0.55), (cx + a * 0.3, cy - b * 0.75)], fill=_shade(body, 1.3))   # reflet
    for o in front:
        x, y, dors = anchor(o)
        rel = o["size"]
        if o["type"] == 0:                                 # œil
            r = int(np.clip(min(rel, 0.3) * a, 1.5, 4))
            yy = cy - (cy - y) * 0.8
            d.ellipse([x - r, yy - r, x + r, yy + r], fill=(245, 245, 245), outline=(25, 25, 25))
            if o["dev"] >= 0.25:
                d.point([(int(x + 1), int(yy))], fill=(20, 20, 20))
        elif o["type"] == 2:                               # bouche : ouverte vers l'avant, creusée dans le corps
            g = float(np.clip(min(rel, 1.0) * a, 2, 8))
            yy = cy - (cy - y) * 0.3
            x0 = min(x, cx + a - 1)
            d.polygon([(x0 - g, yy), (x0, yy - g * 0.45), (x0, yy + g * 0.45)], fill=(40, 22, 22))
            if "dents" in o.get("name", ""):
                for k in range(3):
                    d.point([(int(x0 - 1), int(yy - g * 0.3 + k * g * 0.3))], fill=(240, 240, 240))
        elif o["type"] == 3:                               # carapace
            c = max(o["dev"] if o["dev"] > 0 else 0.3, 0.2)
            d.arc([cx - a - 1, cy - b - 2, cx + a + 1, cy + b + 2], start=270 - 90 * c, end=270 + 90 * c,
                  fill=_rgb("#7a5a2a"), width=3)
        elif o["type"] == 4:                               # branchies
            yy = cy - (cy - y) * 0.5
            for k in range(3):
                d.line([(x - 2 * k, yy - 2), (x - 2 * k, yy + 2)], fill=_rgb("#eb6263"))


def draw(e: dict, swatch=None) -> bytes:
    """PNG (``W·SCALE`` × ``H·SCALE``) du portrait d'une espèce décrite par ``life_summary``."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col = metabolism_color(e.get("metabolisme", ""))
    rng = _rng(e)
    n = e.get("cellules", 1.0)
    org = e.get("organisation", "")
    if n >= 1000 or org in ("multicellulaire", "animal", "grand animal", "algue ou plante"):
        _multicell(d, e, col, rng)
    elif n >= 16 or org == "colonie":
        _colony(d, e, col, rng)
    else:
        _unicell(d, e, col, rng)
    if swatch is not None:                                 # pastille de la couleur de ses territoires
        d.rectangle([2, 2, 7, 7], fill=_rgb(swatch), outline=(20, 20, 20))
    img = img.resize((W * SCALE, H * SCALE), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

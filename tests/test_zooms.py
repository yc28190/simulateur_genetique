"""Vues rapprochées : résumé de la chimie prébiotique, première cellule, scènes dessinées, serveur."""

import io

import numpy as np

from simulateur import zooms
from simulateur.grid import SphericalGrid
from simulateur.prebiotic import PrebioticWorld


def _chimie():
    g = SphericalGrid(8, 16)
    vents = np.zeros(g.shape)
    vents[4, 3] = vents[3, 9] = 1.0
    kw = dict(vents=vents, ocean=np.ones(g.shape, bool), land=np.zeros(g.shape, bool), T=np.full(g.shape, 300.0),
              precip=np.full(g.shape, 0.5), volcano_cells_subaerial=[], coast=np.zeros(g.shape, bool),
              reductant=1.0, f_o2=0.0, uv=0.1, liquid_water=True)
    w = PrebioticWorld(g, np.random.default_rng(1), 2, 6)
    for k in range(8):
        w.step(10.0 + k, 1.0, **kw)
    return w


def test_resume_de_la_chimie_sans_effet_sur_la_simulation():
    w = _chimie()
    etat = np.random.default_rng(0).bit_generator.state
    rng_avant = w.rng.bit_generator.state
    s = w.summary()
    assert w.rng.bit_generator.state == rng_avant           # aucun tirage : la simulation n'est pas modifiée
    assert s["reacteurs"] and 0 <= s["principal"] < len(s["reacteurs"])
    r = s["reacteurs"][s["principal"]]
    assert {"site", "T", "amphiphiles", "seuil_vesicules", "vesicules", "reseau", "molecules"} <= set(r)
    assert r["molecules"] and all(len(m) == 4 for m in r["molecules"])
    assert r["vesicules"] == max(0, min((r["amphiphiles"] - r["seuil_vesicules"]) // 60, 25))
    assert etat == np.random.default_rng(0).bit_generator.state


def test_vues_disponibles_et_scenes():
    from PIL import Image
    chem = _chimie().summary()
    life = {"especes": [dict(id=1, nom="a", metabolisme="méthanogenèse", organisation="unicellulaire", part=0.7,
                             cellules=1, rayon_cellule=1e-6, allongement=2, nage=1e-5, phago=0.0),
                        dict(id=2, nom="b", metabolisme="fermentation", organisation="cellule prédatrice", part=0.3,
                             cellules=1, rayon_cellule=6e-6, allongement=1, nage=2e-5, phago=0.8)],
            "premiere_cellule": dict(t=50.0, site="vent", T=330.0, reseau=5, expression=0.1, vesicules=3, espece="a",
                                     lat=0.0, lon=0.0, molecules=[["ABBABBAAB", True], ["ABAB", False]])}
    avant = zooms.describe(chem, None, 20.0)
    assert avant["site"] and avant["molecules"] and not avant["cellule"] and not avant["cellules"]
    apres = zooms.describe(None, life, 60.0)
    assert apres["cellule"] and apres["cellules"] and not apres["molecules"]
    assert "µm" in apres["cellules"]["texte"]                 # la goutte d'eau est à l'échelle
    images = {}
    for vue, c, l in (("site", chem, None), ("molecules", chem, None), ("cellule", None, life), ("cellules", None, life)):
        im = Image.open(io.BytesIO(zooms.render(vue, c, l, 1.0, 0.5)))
        assert im.size == (320, 180)
        images[vue] = np.asarray(im)
    assert len({images[v].tobytes() for v in images}) == 4     # quatre scènes différentes
    a, b = (np.asarray(Image.open(io.BytesIO(zooms.render("cellules", None, life, 1.0, c)))) for c in (0.0, 2.0))
    assert not np.array_equal(a, b)                             # elles bougent avec l'horloge


def test_echelle_lineaire():
    sp = [dict(cellules=1, rayon_cellule=0.5e-6, allongement=1), dict(cellules=1, rayon_cellule=5e-6, allongement=1)]
    k = zooms._scene_scale(sp)
    assert 2 * 5e-6 * k <= 80.0 + 1e-9                          # la plus grande cellule tient dans la scène
    assert abs((2 * 5e-6 * k) / (2 * 0.5e-6 * k) - 10.0) < 1e-9  # et les tailles restent proportionnelles

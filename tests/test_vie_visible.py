"""La vie visible : résumé des espèces dominantes, territoires, enregistrement dans le film, portraits, couleurs."""

import io
import json

import numpy as np

from simulateur import genetics as gen
from simulateur.biosphere import Biosphere
from simulateur.film import FilmData, frames_to_arrays
from simulateur.grid import SphericalGrid
from simulateur.names import NameGenerator
from simulateur.portraits import draw
from simulateur.visionneuse import LIFE_COLORS, ColorBook, life_lut, life_payload
from tests.test_vie import _area


def _biosphere():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(3), NameGenerator(np.random.default_rng(4)))
    bio.set_cell_area(_area(g))
    bc = bio.biochem
    traits = np.zeros(gen.N_TRAITS, dtype=np.uint16)
    traits[gen.T_WIDTH] = gen.gray_encode(0.2)
    traits[gen.T_OPT] = gen.gray_encode((300.0 - 240.0) / 160.0)
    for k, react in enumerate(("fermentation", "méthanogenèse")):
        if react not in bc.idx:
            continue
        b = np.zeros(g.size, dtype=np.float32)
        b[k * 100:(k + 1) * 100] = 0.05 * (k + 1)          # deux territoires, le second plus riche
        bio._add_strain(gen.Genome(traits.copy(), bc.motifs[[bc.idx[react]]].copy()), b, 10.0 + k, None)
    bio.alive = True
    return bio, g


def test_resume_du_vivant_et_territoires():
    bio, g = _biosphere()
    summ, m = bio.life_summary()
    assert summ is not None and m.shape == g.shape
    esp = summ["especes"]
    assert len(esp) == len({e["id"] for e in esp}) >= 1
    assert abs(sum(e["part"] for e in esp) - 1.0) < 1e-6 and esp[0]["part"] >= esp[-1]["part"]
    assert {"nom", "metabolisme", "organisation", "taille", "organes"} <= set(esp[0])
    # la carte donne l'espèce dominante de chaque cellule (rang 1 à n), 0 sans vie
    flat = m.ravel()
    assert flat[150] == 0 and flat[10] >= 1
    if len(esp) == 2:
        assert flat[10] != flat[110]
    json.dumps(summ)                                         # sérialisable tel quel


def test_le_film_garde_le_vivant():
    bio, g = _biosphere()
    summ, m = bio.life_summary()
    z = np.zeros(g.shape, np.float16)
    u8 = np.zeros(g.shape, np.uint8)
    base = dict(sea=0.0, elevation=z, ocean=np.ones(g.shape, bool), T=z + 290, ice=u8, precip=u8, vegetation=u8,
                biomass=u8)
    frames = [dict(base, t=1.0, life=None, life_map=None), dict(base, t=2.0, life=summ, life_map=m)]
    fd = FilmData(arrays=frames_to_arrays(frames))
    s0, m0 = fd.life_at(1.1)
    s1, m1 = fd.life_at(1.9)
    assert s0 is None and m0 is None
    assert s1["especes"][0]["id"] == summ["especes"][0]["id"] and np.array_equal(m1, m)


def test_portraits():
    from PIL import Image
    cas = [dict(id=1, metabolisme="photosynthèse à l'hydrogène", organisation="unicellulaire", cellules=1,
                rayon_cellule=5e-7, allongement=1, plat=1, nage=8e-6),
           dict(id=2, metabolisme="assimilation de matière organique", organisation="cellule prédatrice", cellules=1,
                rayon_cellule=8e-6, allongement=1.2, plat=1, nage=2e-5, phago=0.8),
           dict(id=3, metabolisme="photosynthèse oxygénique", organisation="colonie", cellules=147,
                rayon_cellule=2e-6, allongement=1, plat=1),
           dict(id=4, metabolisme="fermentation", organisation="animal", cellules=1e6, L=0.01, hauteur=0.003,
                organes=[dict(type=0, pos=0.1, angle=0.1, size=0.08, dev=0.9, count=2, repeat=1, paired=True,
                              power=0, name="œil"),
                         dict(type=1, pos=0.5, angle=0.5, size=0.4, dev=0.8, count=6, repeat=3, paired=True,
                              power=0.6, name="patte")])]
    images = []
    for e in cas:
        im = Image.open(io.BytesIO(draw(e, swatch="#e76624")))
        a = np.asarray(im)
        assert im.size == (192, 128) and (a[..., 3] > 0).sum() > 200     # quelque chose est dessiné
        images.append(a)
    assert not np.array_equal(images[0], images[2])          # une cellule n'est pas une colonie


def test_couleurs_des_especes():
    book = ColorBook()
    c1 = book.colors([10, 20, 30, 40])
    assert sorted(c for c in c1.values() if c) == sorted(LIFE_COLORS) and c1[40] is None
    c2 = book.colors([20, 50, 10])                          # l'ordre change : chaque espèce garde sa couleur
    assert c2[20] == c1[20] and c2[10] == c1[10] and c2[50] == c1[30]
    summ = dict(especes=[dict(id=20, nom="a", organes=[]), dict(id=50, nom="b", organes=[])], n_especes=7,
                transitions={"photosynthèse": 5.0, "prédation": 99.0})
    p = life_payload(summ, book, 10.0, "x")
    assert p["vie"] and [x["nom"] for x in p["transitions"]] == ["photosynthèse"]
    assert all(x["portrait"].startswith("/api/portrait?") for x in p["especes"])
    assert len(life_lut(summ, book)) == 3

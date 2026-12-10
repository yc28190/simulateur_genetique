"""Tests du film de la planète (simulateur/film.py) : sauvegarde des images, titres, rendu d'une image."""

import types

import numpy as np

from simulateur import film
from simulateur.events import Chronicle


def _fake_result(n_frames=4, shape=(8, 16)):
    rng = np.random.default_rng(0)
    frames = []
    for k in range(n_frames):
        elev = rng.normal(-1500, 2500, shape)
        frames.append({"t": 20.0 + 100.0 * k, "sea": 0.0, "elevation": elev.astype(np.float16),
                       "ocean": elev < 0, "T": np.full(shape, 290.0 - 10 * k, np.float16),
                       "ice": np.zeros(shape, np.uint8), "precip": rng.integers(0, 255, shape).astype(np.uint8),
                       "vegetation": np.full(shape, 40 * k, np.uint8), "biomass": np.full(shape, 60, np.uint8)})
    ch = Chronicle()
    ch.add(0.0, "étoile", "Naissance de l'étoile. Étoile de 1.00 M☉ : séquence principale puis géante rouge.", 1)
    ch.add(8.0, "formation", "Océan de magma global (T ≈ 4000 K) sous une atmosphère de vapeur.", 1)
    ch.add(14.0, "formation", "L'océan de magma se solidifie : une première croûte basaltique se forme.", 1)
    ch.add(20.0, "océan", "Premiers océans : la vapeur d'eau se condense ; la mer couvre 90 % de la surface.", 1)
    ch.add(150.0, "tectonique", "Formation du supercontinent Xa : 80 % des terres émergées sont réunies.", 1)
    ch.add(170.0, "tectonique", "Formation du supercontinent Xb : 82 % des terres émergées sont réunies.", 1)
    ch.add(200.0, "vie", "APPARITION DE LA VIE dans une source hydrothermale sous-marine.", 1)
    ch.add(210.0, "horloge", "Le temps ralentit (épisode 1, apparition de la vie).", 1)
    return types.SimpleNamespace(film=frames, snapshots=[], chronicle=ch, planet_name="Testia", star_description="",
                                 fate="Testia existe toujours.", transitions={})


def test_sauvegarde_et_interpolation(tmp_path):
    res = _fake_result()
    res.film[0].update(steam=300.0, flash=1.0, teff=4300.0, s_rel=1.2)
    path = film.save_film(res, str(tmp_path))
    d = film.FilmData(path)
    # aucune image n'est inventée : seules celles de la simulation sont gardées
    assert list(d.t) == [20.0, 120.0, 220.0, 320.0]
    mid = d.at(70.0)                                    # interpolation entre deux images
    assert abs(float(mid["vegetation"].mean()) - 20.0) < 1e-6
    assert abs(mid["steam"] - 150.0) < 1e-6 and abs(mid["teff"] - (4300 + 5772) / 2) < 1e-6
    assert mid["flash"] < 0.1                           # l'éclair d'un impact s'éteint vite
    assert abs(d.at(220.0)["s_rel"] - 1.0) < 1e-9       # valeur par défaut des images sans étoile


def test_titres_courts_sans_doublon():
    caps = film.captions(_fake_result().chronicle.to_list(), 0.0, 400.0)
    titles = [c["title"] for c in caps]
    assert "LA CROÛTE SE FORME" in titles and "LES PREMIERS OCÉANS" in titles and "LA VIE APPARAÎT" in titles
    assert titles.count("UN SUPERCONTINENT") == 1        # un même titre ne revient pas
    assert not any("GÉANTE" in t for t in titles)        # la naissance de l'étoile n'est pas un titre
    assert all("RALENTIT" not in t for t in titles)      # ni les épisodes de l'horloge


def test_rendu_d_une_image(tmp_path):
    path = film.save_film(_fake_result(), str(tmp_path))
    d = film.FilmData(path)
    gl = film.Globe(seed=1)
    d.f["T"][0][:] = 2500.0                             # la première image : un océan de magma
    im = film.compose(gl, d, 20.0, 0.3, 0.0, {"title": "UN OCÉAN DE MAGMA", "sub": "test"}, 0.5)
    assert im.size == (film.LOW_W * 4, film.LOW_H * 4)
    a = np.asarray(im).astype(int)
    # au centre de la planète en fusion, du rouge et du jaune dominent
    c = a[film.LOW_H * 2, film.LOW_W * 2]
    assert c[0] > c[2]
    out, n = film.render(path, str(tmp_path / "f.gif"), main_s=2.0, fps=6, birth_s=1.0, intro_s=0.5, end_s=0.5)
    assert n > 5 and (tmp_path / "f.gif").exists()


def test_montage_naissance_et_titres_qui_s_enchainent(tmp_path):
    """La naissance reçoit sa propre durée, répartie entre ses étapes ; les titres n'arrêtent presque pas le
    temps et s'enchaînent quand ils sont proches."""
    res = _fake_result(n_frames=4)
    # dix étapes de naissance très serrées dans le temps, puis la vie de la planète
    shape = res.film[0]["T"].shape
    birth = []
    for k in range(10):
        f = {key: (v.copy() if hasattr(v, "copy") else v) for key, v in res.film[0].items()}
        f["t"] = 6.0 + 0.01 * k
        birth.append(f)
    res.film = birth + res.film
    res.birth_end = 6.09
    d = film.FilmData(film.save_film(res, str(tmp_path)))
    caps = [{"t": 6.0, "title": "A", "sub": ""}, {"t": 6.0, "title": "B", "sub": ""},
            {"t": 200.0, "title": "C", "sub": ""}]
    fr = film.timeline(d, 10, caps, birth_s=9.0, main_s=10.0, hold_s=0.5, cap_s=2.0)
    ts = np.array([f[0] for f in fr])
    # la naissance (0,09 Ma) occupe ~9 s sur ~19 s de film
    n_birth = int((ts <= 6.09 + 1e-9).sum())
    assert 80 <= n_birth <= 110
    # les titres A et B s'enchaînent ; un seul arrêt du temps à 6,0 Ma
    shown = [f[1]["title"] for f in fr if f[1] is not None]
    assert shown.count("A") == 20 and shown.count("B") == 20 and shown.count("C") == 20
    first_b = next(i for i, f in enumerate(fr) if f[1] is not None and f[1]["title"] == "B")
    assert ts[first_b] > 6.0                         # pendant le titre B, le temps a repris
    assert shape == d.f["T"].shape[1:]

"""Visionneuse interactive : arrêt et reprise exacts, recalcul fin de la naissance et de la vie géologique,
serveur local."""

import json
import os
import threading
import time
import urllib.request

import numpy as np
import pytest

from simulateur.affinage import Chronologie, checkpoints, load_config, refine_birth, refine_geology
from simulateur.film import FilmData, save_film
from simulateur.simulation import Simulation, load_state
from tests.test_simulation import _petite


def _run_dir(tmp_path, **over):
    """Une petite simulation terminée, rangée comme une sortie de ``python -m simulateur``."""
    cfg = _petite(5, max_time_myr=over.pop("max_time_myr", 70.0), film_every_myr=2.0, **over)
    cfg.output_dir = str(tmp_path)
    res = Simulation(cfg).run()
    save_film(res, str(tmp_path))
    with open(tmp_path / "resume.json", "w", encoding="utf-8") as f:
        json.dump({"configuration": cfg.to_dict()}, f)
    return cfg, res


def test_suspension_et_reprise_exactes():
    """Une simulation suspendue à mi-chemin puis reprise suit exactement la même histoire."""
    r1 = Simulation(_petite(5, max_time_myr=90.0)).run()
    s = Simulation(_petite(5, max_time_myr=90.0, pause_at_myr=60.0))
    s.run()
    assert s._paused and 60.0 <= s._L["t"] < 70.0
    s.cfg.pause_at_myr = None
    r2 = s.run()
    assert np.array_equal(r1.history["T_mean"], r2.history["T_mean"], equal_nan=True)
    assert [e.message for e in r1.chronicle.events] == [e.message for e in r2.chronicle.events]


def test_arret_avant_un_temps():
    s = Simulation(_petite(5, max_time_myr=90.0, pause_before_myr=61.0))
    s.run()
    assert s._paused and s._L["t"] <= 61.0 + 1e-9
    assert s._L["t"] + 5.0 > 61.0                      # le pas suivant (5 Ma) aurait dépassé 61 Ma


def test_naissance_recalculee_finement(tmp_path):
    cfg, res = _run_dir(tmp_path)
    base = FilmData(str(tmp_path / "film.npz"))
    be = base.meta["birth_end"]
    t0, t1 = float(base.t[0]), float(be)
    frames, events = refine_birth(load_config(str(tmp_path)), t0, t1, frame_myr=(t1 - t0) / 2000)
    ts = np.array([f["t"] for f in frames])
    assert len(frames) > 2 * (base.t <= be).sum()
    # même histoire, calculée plus finement : les événements arrivent aux mêmes dates (à 0,1 % près du temps
    # écoulé) et la température de surface suit la même courbe (écart médian < 2 %)
    ev0 = {e.message.split(" après")[0]: e.time for e in res.chronicle.events if e.time <= be}
    for e in events:
        key = e["message"].split(" après")[0]
        if key in ev0:
            assert abs(e["time"] - ev0[key]) <= 1e-3 * (e["time"] - t0) + 1e-6
    # la courbe de température est la même, à un léger décalage dans le temps près (0,1 % du temps écoulé) :
    # près de la formation de la croûte, la surface se refroidit de centaines de kelvins en quelques siècles
    Tf = np.array([float(f["T"][0, 0]) for f in frames])
    ok = []
    for k in np.flatnonzero((base.t > t0) & (base.t <= be)):
        tk, T0 = float(base.t[k]), float(base.f["T"][k][0, 0])
        near = np.abs(ts - tk) <= 1e-3 * (tk - t0) + 1e-5
        ok.append(bool(near.any() and np.min(np.abs(Tf[near] - T0)) <= 0.02 * T0 + 5.0))
    assert len(ok) > 10 and np.mean(ok) > 0.9


def test_vie_geologique_recalculee_finement(tmp_path):
    cfg, res = _run_dir(tmp_path, checkpoint_every_myr=10.0)
    cps = checkpoints(str(tmp_path))
    assert cps and all(p.endswith(".pkl.gz") for _, p in cps)
    assert load_state(cps[0][1]).cfg.seed == cfg.seed
    t0 = cps[0][0] + 3.0
    frames, events = refine_geology(load_config(str(tmp_path)), str(tmp_path), t0, t0 + 0.02, 0.005)
    ts = np.array([f["t"] for f in frames])
    assert len(frames) == 4
    assert np.allclose(np.diff(ts), 0.005) and abs(ts[0] - (t0 + 0.005)) < 1e-9
    # le passage recalculé prolonge l'histoire : climat proche de l'image enregistrée la plus proche
    base = FilmData(str(tmp_path / "film.npz"))
    k = int(np.argmin(np.abs(base.t - t0)))
    assert abs(float(base.f["T"][k].astype(float).mean()) - float(frames[0]["T"].astype(float).mean())) < 15.0
    # sous 1 000 ans par image : suivi au ralenti (climat transitoire), une image par mois
    frames, events = refine_geology(load_config(str(tmp_path)), str(tmp_path), t0, t0 + 2e-6, 1e-6 / 12.0)
    ts = np.array([f["t"] for f in frames])
    assert 20 <= len(frames) <= 26
    assert np.allclose(np.diff(ts) * 1e6, 1.0 / 12.0, atol=1e-3)
    assert ts[-1] >= t0 + 2e-6 - 1e-9


def test_chronologie_prefere_le_passage_le_plus_fin(tmp_path):
    from simulateur.affinage import save_zoom, zoom_from_frames
    cfg, res = _run_dir(tmp_path)
    ch = Chronologie(str(tmp_path))
    t0 = float(ch.base.t[2])
    t1 = float(ch.base.t[3])
    f2 = res.film[2]
    frames = [dict(f2, t=t, T=(f2["T"].astype(np.float32) + 10 * i).astype(np.float16))
              for i, t in enumerate(np.linspace(t0, t1, 11))]
    z = zoom_from_frames(frames, [], t0, t1, (t1 - t0) / 10, "naissance")
    save_zoom(z, str(tmp_path))
    ch = Chronologie(str(tmp_path))
    assert len(ch.zooms) == 1
    tm = 0.5 * (t0 + t1)
    assert ch.spacing(tm) == pytest.approx((t1 - t0) / 10)
    assert ch.spacing(t1 + 1e-3) == pytest.approx(ch.base.bracket(t1 + 1e-3)[1])


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, dict(r.headers), r.read()


def test_serveur_de_la_visionneuse(tmp_path):
    from http.server import ThreadingHTTPServer
    from simulateur.appli import Appli, make_handler
    _run_dir(tmp_path)
    app = Appli(str(tmp_path.parent))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    d = "d=" + tmp_path.name
    try:
        st, _, body = _get(url + "/voir?" + d)
        assert st == 200 and b"<canvas" in body
        meta = json.loads(_get(url + "/api/meta?" + d)[2])
        assert not meta["direct"]
        assert meta["affinable"] and meta["t_max"] > meta["t_min"] and meta["naissance_fin"]
        st, h, png = _get(url + f"/api/image?t={meta['t_min'] + 0.1}&spin=0.3&clock=1.0&flash=0&" + d)
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and float(h["X-Ecart-Ma"]) >= 0.0
        # recalcul fin du début de la naissance, dans un processus à part
        t0, t1 = meta["t_min"], min(meta["t_min"] + 1.0, meta["naissance_fin"])
        req = urllib.request.Request(url + "/api/affiner?" + d, method="POST",
                                     data=json.dumps({"t0": t0, "t1": t1, "pas": 1e-3}).encode())
        jobs = json.loads(urllib.request.urlopen(req, timeout=30).read())
        assert jobs and jobs[0]["kind"] == "naissance"
        deadline = time.time() + 240
        while time.time() < deadline:
            tr = json.loads(_get(url + "/api/travaux?" + d)[2])
            if tr[0]["etat"] in ("fini", "erreur"):
                break
            time.sleep(0.5)
        assert tr[0]["etat"] == "fini", tr
        meta = json.loads(_get(url + "/api/meta?" + d)[2])
        assert meta["zooms"]
        assert os.listdir(tmp_path / "zooms")
    finally:
        httpd.shutdown()


def test_chimie_prebiotique_independante_du_pas():
    """Des pas de 0,1 Ma font tourner la chimie au même rythme qu'un pas de 1 Ma (pas dix fois plus vite)."""
    from simulateur.grid import SphericalGrid
    from simulateur.prebiotic import PrebioticWorld
    g = SphericalGrid(8, 16)
    vents = np.zeros(g.shape)
    vents[4, 3] = vents[3, 9] = 1.0
    kw = dict(vents=vents, ocean=np.ones(g.shape, bool), land=np.zeros(g.shape, bool), T=np.full(g.shape, 300.0),
              precip=np.full(g.shape, 0.5), volcano_cells_subaerial=[], coast=np.zeros(g.shape, bool),
              reductant=1.0, f_o2=0.0, uv=0.1, liquid_water=True)
    fin = PrebioticWorld(g, np.random.default_rng(1), 2, 4)
    for k in range(9):
        fin.step(10.0 + 0.1 * k, 0.1, **kw)
    assert fin.total_reactor_time == 0
    fin.step(10.9, 0.1, **kw)
    gros = PrebioticWorld(g, np.random.default_rng(1), 2, 4)
    gros.step(11.0, 1.0, **kw)
    assert fin.total_reactor_time == gros.total_reactor_time > 0


def test_chaque_titre_appartient_a_son_evenement():
    """Les événements d'un même pas de calcul ont la même date : un astéroïde tombé au même instant que
    l'allumage de l'étoile ne doit pas reprendre son titre (défaut signalé dans la visionneuse)."""
    from simulateur.visionneuse import format_events
    t = 40.0
    evs = [dict(time=t, category="étoile", importance=1,
                message="L'étoile atteint la séquence principale : la fusion de l'hydrogène s'allume."),
           dict(time=t, category="impact", importance=2,
                message="Un astéroïde de 42 km percute la planète (cratère de 239 km, 2.0e+25 J)."),
           dict(time=t + 1.0, category="vie", importance=1,
                message="[épisode 3, an 4, mai] Nouveau métabolisme — fermentation : une lignée apparaît.")]
    out = format_events(evs, 0.0, 100.0)
    titres = {e["msg"][:12]: e["titre"] for e in out}
    assert titres["L'étoile att"] == "L'ÉTOILE S'ALLUME"
    assert titres["Un astéroïde"] is None
    assert titres["[épisode 3, "] == "NOUVEAU MÉTABOLISME"

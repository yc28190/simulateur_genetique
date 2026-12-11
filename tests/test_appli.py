"""Appli web : simulation en direct au rythme de la lecture (pas de temps, pause, arrêt, reprise) et serveur."""

import json
import os
import queue
import threading
import time
import urllib.request
from types import SimpleNamespace as NS

import numpy as np

from simulateur.direct import AVANCE_S, FPS, run_live
from tests.test_simulation import _petite


def _live(cfg_dict, out, speed, resume=False):
    ctrl = dict(t_view=NS(value=3.0), speed=NS(value=speed), stop=NS(value=0))
    q = queue.Queue()
    th = threading.Thread(target=run_live, args=(cfg_dict, out, ctrl, q, resume), daemon=True)
    th.start()
    return ctrl, q, th


def _drain(q, frames, until=None, timeout=120.0, follow=None):
    """Lit les messages ; ``follow`` fait avancer la lecture ; s'arrête à ``until(frames)`` ou à la fin."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            kind, p = q.get(timeout=0.05)
        except queue.Empty:
            kind = None
        if kind == "images":
            frames.extend(p)
        elif kind in ("fini", "erreur"):
            return kind, p
        if follow is not None and frames:
            follow(frames)
        if until is not None and until(frames):
            return None, None
    raise AssertionError("délai dépassé")


def test_le_pas_suit_la_vitesse_de_lecture(tmp_path):
    cfg = _petite(5, max_time_myr=70.0)
    ctrl, q, th = _live(cfg.to_dict(), str(tmp_path), speed=2e6)
    frames = []

    def follow(fr):                                   # la lecture suit le calcul ; on accélère après 40 Ma
        ctrl["t_view"].value = fr[-1]["t"]
        if fr[-1]["t"] > 40.0:
            ctrl["speed"].value = 2e7

    kind, info = _drain(q, frames, follow=follow)
    assert kind == "fini", info
    ts = np.array([f["t"] for f in frames])
    d = np.diff(ts)
    slow = (ts[1:] > 15) & (ts[1:] < 38)
    fast = ts[1:] > 45
    assert np.median(d[slow]) <= 2e6 * 1e-6 / FPS * 1.6        # ~0,17 Ma (ou plus long si le calcul ne suit pas)
    assert np.median(d[fast]) > 4 * np.median(d[slow])
    assert os.path.exists(tmp_path / "film.npz") and os.path.exists(tmp_path / "resume.json")
    assert not os.path.exists(tmp_path / "etat.pkl")


def test_pause_arret_et_reprise(tmp_path):
    cfg = _petite(5, max_time_myr=200.0)
    ctrl, q, th = _live(cfg.to_dict(), str(tmp_path), speed=1e7)
    frames = []
    _drain(q, frames, until=lambda fr: fr and fr[-1]["t"] > 30.0,
           follow=lambda fr: setattr(ctrl["t_view"], "value", fr[-1]["t"]))
    # pause : la lecture ne bouge plus ; le calcul ne prend pas plus de AVANCE_S secondes d'avance
    t_view = frames[-1]["t"]
    ctrl["t_view"].value = t_view
    time.sleep(2.0)
    while True:
        try:
            kind, p = q.get_nowait()
        except queue.Empty:
            break
        if kind == "images":
            frames.extend(p)
    ahead = frames[-1]["t"] - t_view
    assert ahead <= AVANCE_S * 10.0 + 5.0                   # 2 s à 10 Ma/s, plus un pas naturel au plus
    n = len(frames)
    time.sleep(1.0)
    assert q.qsize() <= 3                                    # plus d'images : il attend
    # arrêt : le dossier est écrit, avec etat.pkl pour reprendre
    ctrl["stop"].value = 1
    kind, info = _drain(q, frames)
    assert kind == "fini" and info["suspendue"]
    assert os.path.exists(tmp_path / "etat.pkl")
    # reprise en direct
    ctrl2, q2, th2 = _live(None, str(tmp_path), speed=1e7, resume=True)
    fr2 = []
    _drain(q2, fr2, until=lambda fr: fr and fr[-1]["t"] > info["t"] + 5.0,
           follow=lambda fr: setattr(ctrl2["t_view"], "value", fr[-1]["t"]))
    assert fr2[0]["t"] < info["t"] < fr2[-1]["t"]            # l'histoire d'avant, puis la suite
    ctrl2["stop"].value = 1
    kind, info2 = _drain(q2, fr2)
    assert kind == "fini" and n > 0


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, dict(r.headers), r.read()


def _post(url, obj):
    req = urllib.request.Request(url, method="POST", data=json.dumps(obj).encode())
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def test_appli_lance_et_suit_une_simulation_en_direct(tmp_path):
    from http.server import ThreadingHTTPServer
    from simulateur.appli import Appli, make_handler
    app = Appli(str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"Simulateur de plan" in _get(url + "/")[2]
        form = json.loads(_get(url + "/api/formulaire")[2])
        assert {c["nom"] for c in form["champs"]} >= {"seed", "preset", "moon_mass_ratio", "day_length_h"}
        assert json.loads(_get(url + "/api/simulations")[2]) == []
        r = _post(url + "/api/lancer", dict(seed=5, preset="rapide", max_time_myr=60, moon_mass_ratio=0.0123,
                                            nom="essai direct"))
        d = "d=" + r["dossier"]
        assert r["dossier"] == "essai_direct"
        assert json.loads(_get(url + "/api/meta?" + d)[2])["direct"]
        deadline, info = time.time() + 300, {}
        while time.time() < deadline:
            info = json.loads(_get(url + "/api/direct?" + d)[2])
            if info["etat"] != "en cours":
                break
            t = info["frontiere"] if info["frontiere"] is not None else 3.0
            _post(url + "/api/direct?" + d, dict(t=t, vitesse=2e7, lecture=True))
            if info["frontiere"] is not None:
                st, h, png = _get(url + f"/api/image?t={t}&spin=0&clock=0&flash=0&" + d)
                assert st == 200 and png[:4] == b"\x89PNG"
            time.sleep(0.2)
        assert info["etat"] == "terminée", info
        sims = json.loads(_get(url + "/api/simulations")[2])
        assert sims[0]["dossier"] == "essai_direct" and sims[0]["film"]
        meta = json.loads(_get(url + "/api/meta?" + d)[2])         # terminée : relecture
        assert not meta["direct"] and meta["t_max"] >= 59.0
    finally:
        httpd.shutdown()


def test_ralentir_pendant_la_naissance_recalcule_l_avance(tmp_path):
    """Pendant la naissance, un net ralentissement jette l'avance grossière et la recalcule au pas fin."""
    cfg = _petite(5, max_time_myr=20.0)
    ctrl, q, th = _live(cfg.to_dict(), str(tmp_path), speed=2e6)
    frames, cuts = [], []
    t_slow = [None]
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            kind, p = q.get(timeout=0.05)
        except queue.Empty:
            kind = None
        if kind == "images":
            frames.extend(p)
        elif kind == "couper":
            cuts.append(p)
            frames[:] = [f for f in frames if f["t"] <= p]
        elif kind in ("fini", "erreur"):
            break
        if frames:
            if t_slow[0] is None:
                # la lecture garde un peu de retard sur le calcul
                ctrl["t_view"].value = frames[-1]["t"] - 0.3 * ctrl["speed"].value * 1e-6
                if frames[-1]["t"] > 3.6:
                    t_slow[0] = ctrl["t_view"].value
                    w_slow = time.time()
                    ctrl["speed"].value = 2e4                 # 100 fois plus lent
            else:
                # comme la page : la lecture repart de l'instant du ralentissement, à la nouvelle vitesse
                ctrl["t_view"].value = max(ctrl["t_view"].value, min(
                    t_slow[0] + 2e4 * 1e-6 * (time.time() - w_slow), frames[-1]["t"]))
            if cuts and sum(1 for f in frames if f["t"] > cuts[0]) > 12:
                break
    ctrl["stop"].value = 1
    assert cuts and abs(cuts[0] - t_slow[0]) < 0.05
    ts = np.array([f["t"] for f in frames])
    after = ts[ts > cuts[0]]
    # (la planète ne change pas avant le prochain impact : la première image suit un saut)
    assert len(after) > 12 and np.median(np.diff(after[1:])) <= 2e4 * 1e-6 / FPS * 1.6     # ~1 700 ans


def test_pas_de_montee_de_temperature_avant_un_impact(tmp_path):
    """Un impact est instantané : la lecture doit avoir l'état juste avant lui, sinon elle interpole depuis une
    image bien plus ancienne et la température monte des millions d'années trop tôt (défaut signalé : après un
    ralentissement pendant que l'embryon attendait son premier impact)."""
    cfg = _petite(5, max_time_myr=20.0)
    ctrl, q, th = _live(cfg.to_dict(), str(tmp_path), speed=5e5)
    frames, slow = [], False
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            kind, p = q.get(timeout=0.05)
        except queue.Empty:
            kind = None
        if kind == "images":
            frames.extend(p)
        elif kind == "couper":
            frames[:] = [f for f in frames if f["t"] <= p]
        if frames and not slow:
            ctrl["t_view"].value = max(3.0, frames[-1]["t"] - 0.3 * 0.5)
            if frames[-1]["t"] > 3.0:                       # le calcul a pris de l'avance : on ralentit à 3,2 Ma
                slow = True
                ctrl["t_view"].value = 3.2
                ctrl["speed"].value = 5e3
        if slow:
            ctrl["t_view"].value += 0.05 * 5e3 * 1e-6
        if any(f.get("flash", 0) > 0.5 for f in frames):
            break
    ctrl["stop"].value = 1
    ts = np.array([f["t"] for f in frames])
    T = np.array([float(f["T"][0, 0]) for f in frames])
    k = int(np.flatnonzero([f.get("flash", 0) > 0.5 for f in frames])[0])     # l'impact
    assert k >= 1 and ts[k] - ts[k - 1] < 1e-6                 # l'image d'avant est juste avant l'impact
    assert T[k - 1] < 400.0 < T[k]                             # froide avant, en fusion après
    assert np.all(np.diff(ts) > 0)

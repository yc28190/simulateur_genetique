"""Relecture interactive d'une simulation terminée, avec recalcul fin des passages vus au ralenti ; elle est
servie par l'appli web (``appli.py``).

    python -m simulateur.visionneuse sorties/planete_7            # ouvre l'appli sur cette simulation
    python -m simulateur.appli                                    # l'appli : simulations, nouvelle simulation

Le dossier est celui d'une simulation terminée (``film.npz`` et ``resume.json``). La vitesse se règle en
années simulées par seconde d'écran. Quand on ralentit au point que les images enregistrées deviennent trop
espacées, la visionneuse recalcule le passage avec un pas plus court (``affinage.py``), dans un processus à
part, et la lecture attend que le calcul la devance. Les passages recalculés sont gardés dans ``zooms/``.
Pour recalculer vite un passage de la vie géologique, lancer la simulation avec ``--points-reprise 50`` : la
visionneuse repart du point de reprise le plus proche au lieu de refaire toute l'histoire.
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import multiprocessing as mp
import os
import threading
import time
import traceback
import urllib.parse

import numpy as np

from .affinage import (MIN_GEOLOGY_STEP_MYR, Chronologie, checkpoints, load_config, refine_birth, refine_geology,
                       save_zoom, zoom_from_frames)
from .film import Globe, captions, render_globe, year_label

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visionneuse.html")
MAX_PARALLEL = 2               # calculs fins menés en même temps (un cœur chacun)


# ============================================================================================ communs
def format_events(evs, t_min, t_max):
    """Événements pour la page : importance ≤ 2, hors horloge, avec titre et sous-titre pour les grands."""
    caps = captions(evs, t_min, t_max, max_n=100_000)
    # un titre appartient à son événement (date et message) : les événements d'un même pas de calcul ont la même
    # date, et une clé par la seule date donnait à un astéroïde le titre d'un autre événement du même instant
    title = {(round(c["t"], 9), c["msg"]): c for c in caps}
    out = []
    for e in evs:
        if e["importance"] > 2 or e["category"] == "horloge":
            continue
        c = title.get((round(e["time"], 9), e["message"]))
        out.append(dict(t=e["time"], cat=e["category"], msg=e["message"], imp=e["importance"],
                        zoom=e.get("zoom", False), titre=c["title"] if c else None,
                        sous_titre=c["sub"] if c else None))
    return out


# couleurs des territoires des trois espèces dominantes sur le globe (orange, turquoise, violet : distinctes deux
# à deux, y compris pour les daltoniens, sur fond sombre ; pas de bleu, celui des océans) ; les autres : gris
LIFE_COLORS = ["#e76624", "#00a888", "#9887ef"]
LIFE_OTHER = "#c8ccd8"


class ColorBook:
    """Couleur de chaque espèce, gardée tant qu'elle reste parmi les trois premières (la couleur suit l'espèce,
    pas son rang)."""

    def __init__(self):
        self.of: dict[int, int] = {}

    def colors(self, ids):
        top = list(ids[:len(LIFE_COLORS)])
        taken, out = set(), {}
        for i in top:                                      # on garde la couleur déjà donnée, si elle est libre
            c = self.of.get(i)
            if c is not None and c not in taken:
                out[i] = c
                taken.add(c)
        for i in top:
            if i not in out:
                c = next(k for k in range(len(LIFE_COLORS)) if k not in taken)
                out[i] = c
                taken.add(c)
                self.of[i] = c
        return {i: LIFE_COLORS[out[i]] if i in out else None for i in ids}


def life_payload(summary, book: ColorBook, t, d_param):
    """Le vivant pour la page : espèces avec couleur, portrait, et grandes étapes déjà passées."""
    import hashlib
    if summary is None:
        return {"vie": False}
    ids = [e["id"] for e in summary["especes"]]
    cols = book.colors(ids)
    out = []
    for e in summary["especes"]:
        key = hashlib.sha1(json.dumps({k: e[k] for k in sorted(e) if k not in ("part", "souches")},
                                      sort_keys=True, default=str).encode()).hexdigest()[:12]
        q = urllib.parse.urlencode({"d": d_param, "t": f"{t:.9g}", "id": e["id"], "h": key})
        out.append(dict({k: v for k, v in e.items() if k != "organes"}, couleur=cols[e["id"]],
                        n_organes=len(e.get("organes") or []), portrait=f"/api/portrait?{q}"))
    trans = sorted(((v, k) for k, v in (summary.get("transitions") or {}).items() if v <= t + 1e-9))
    return {"vie": True, "especes": out, "n_especes": summary.get("n_especes", len(out)),
            "transitions": [dict(t=v, nom=k) for v, k in trans], "autres": LIFE_OTHER}


def life_lut(summary, book: ColorBook):
    """Couleur (RVB) de chaque rang de la carte des territoires : les trois premières espèces en couleur, les
    autres en gris."""
    if summary is None:
        return None
    ids = [e["id"] for e in summary["especes"]]
    cols = book.colors(ids)
    rgb = lambda h: [int(h.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4)]
    return [rgb("#000000")] + [rgb(cols[i] or LIFE_OTHER) for i in ids]


def render_png(globe, d, t, spin, clock, flash, headers):
    """Image de travail (320 × 180) en PNG, et en-têtes décrivant la planète à cet instant."""
    from PIL import Image
    d["flash"] = float(flash)
    img = render_globe(globe, d, spin, clock)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="PNG", compress_level=1)
    T = np.asarray(d["T"], dtype=np.float64)
    info = {"X-T-Moyenne": f"{float(T.mean()) - 273.15:.1f}", "X-Glace": f"{float(np.mean(d['ice'])) / 255:.3f}",
            "X-Date": urllib.parse.quote(year_label(t)), **headers}
    return buf.getvalue(), info


# ============================================================================================ calculs fins
def _worker(job: dict, q, stop):
    """Processus de calcul fin : envoie l'avancement, les images et les événements dans la file ``q``."""
    jid = job["id"]
    try:
        cfg = load_config(job["run_dir"])
        if job["kind"] == "naissance":
            q.put((jid, "calcul", None))
            frames, events = refine_birth(cfg, job["t0"], job["t1"], job["frame_myr"])
            q.put((jid, "frames", frames))
        else:
            def emit(kind, payload):
                q.put((jid, "reprise" if kind == "replay" else "frames", payload))
            frames, events = refine_geology(cfg, job["run_dir"], job["t0"], job["t1"], job["frame_myr"], emit,
                                            stop.is_set, start_path=job.get("start_path"),
                                            end_path=job.get("end_path"))
        q.put((jid, "fini", events))
    except Exception:                                    # noqa: BLE001 — l'erreur est rapportée à la page
        q.put((jid, "erreur", traceback.format_exc()))


class Travail:
    """Un passage à recalculer plus finement."""

    def __init__(self, jid, kind, t0, t1, frame_myr, auto):
        self.id, self.kind, self.t0, self.t1, self.frame_myr, self.auto = jid, kind, t0, t1, frame_myr, auto
        self.state = "attente"          # attente, reprise, calcul, fini, erreur, annulé
        self.t_replay = None            # pendant la reprise de l'histoire jusqu'à t0
        self.frames: list = []
        self.events: list = []
        self.message = ""
        self.proc = None
        self.stop = None
        self.zoom = None
        self.started = None
        self.after = None               # calcul fin précédent, dont celui-ci continue le passage recalculé
        self.suite = None               # état à la fin de la fenêtre (pour le calcul suivant)

    def frontier(self):
        """Temps jusqu'où les images fines sont calculées."""
        if self.state == "fini":
            return self.t1
        return float(self.frames[-1]["t"]) if self.frames else None

    def as_dict(self):
        fr = self.frontier()
        prog = 0.0
        if self.state == "fini":
            prog = 1.0
        elif fr is not None:
            prog = float(np.clip((fr - self.t0) / max(self.t1 - self.t0, 1e-12), 0, 1))
        return dict(id=self.id, kind=self.kind, t0=self.t0, t1=self.t1, pas=self.frame_myr, auto=self.auto,
                    etat=self.state, avancement=prog, frontiere=fr, reprise=self.t_replay, message=self.message,
                    images=len(self.frames), duree=(time.time() - self.started) if self.started else 0.0)


class Visionneuse:
    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.chrono = Chronologie(run_dir)
        self.globe = Globe(seed=7)
        self.lock = threading.RLock()
        self.can_refine = os.path.exists(os.path.join(run_dir, "resume.json"))
        self.ctx = mp.get_context("spawn")
        self.queue = self.ctx.Queue()
        self.jobs: dict[int, Travail] = {}
        self.ids = itertools.count(1)
        self._caps = None
        self.colors = ColorBook()
        threading.Thread(target=self._listen, daemon=True).start()

    # ------------------------------------------------------------------ données
    def meta(self):
        b = self.chrono.base
        evs = format_events(self.chrono.events(), float(b.t[0]), float(b.t[-1]))
        impacts = sorted(set(float(x) for x in b.t[b.s["flash"] > 0.5]) |
                         {float(x) for z in self.chrono.zooms for x in z.data.t[z.data.s["flash"] > 0.5]})
        return dict(direct=False, planete=b.meta.get("planet", ""), etoile=b.meta.get("star", ""),
                    destin=b.meta.get("fate", ""), t_min=float(b.t[0]), t_max=float(b.t[-1]),
                    naissance_fin=self.chrono.birth_end, evenements=evs, impacts=impacts, affinable=self.can_refine,
                    points_reprise=[t for t, _ in checkpoints(self.run_dir)], pas_min_geologie=MIN_GEOLOGY_STEP_MYR,
                    zooms=[dict(t0=z.span[0], t1=z.span[1], pas=z.frame_myr, kind=z.kind)
                           for z in self.chrono.zooms])

    def life_at(self, t):
        with self.lock:
            src, _ = self.chrono.source(t)
            return src.life_at(t)

    def chem_at(self, t):
        with self.lock:
            src, _ = self.chrono.source(t)
            return src.chem_at(t)

    def has_life_data(self):
        return self.chrono.base.life is not None

    def image(self, t, spin, clock, flash, vie=False):
        """Image de travail (320 × 180) en PNG, et l'état de la planète à cet instant."""
        with self.lock:
            src, gap = self.chrono.source(t)
            d = src.at(t)
            zoom = src is not self.chrono.base
            base_gap = self.chrono.base.bracket(t)[1]
            if vie:
                summ, lmap = src.life_at(t)
                d["life_map"], d["life_lut"] = lmap, life_lut(summ, self.colors)
        return render_png(self.globe, d, t, spin, clock, flash,
                          {"X-Ecart-Ma": f"{gap:.6g}", "X-Ecart-Base-Ma": f"{base_gap:.6g}",
                           "X-Zoom": "1" if zoom else "0"})

    # ------------------------------------------------------------------ calculs fins
    def refine(self, t0, t1, frame_myr, auto=False):
        """Demande le recalcul de [t0, t1] avec une image tous les ``frame_myr`` Ma ; renvoie les travaux créés."""
        if not self.can_refine:
            raise ValueError("resume.json absent : la configuration de la simulation est inconnue")
        b = self.chrono.base
        t0, t1 = float(max(t0, b.t[0])), float(min(t1, b.t[-1]))
        if t1 <= t0:
            return []
        be = self.chrono.birth_end or float(b.t[0])
        parts = []
        if t0 < be:
            parts.append(("naissance", t0, min(t1, be)))
        if t1 > be:
            parts.append(("géologie", max(t0, be), t1))
        made = []
        with self.lock:
            for kind, a, c in parts:
                fm = float(frame_myr) if kind == "naissance" else max(float(frame_myr), MIN_GEOLOGY_STEP_MYR)
                # pas de doublon : un calcul en cours, ou un passage déjà recalculé, qui couvre la fenêtre au moins
                # aussi finement suffit
                same = [p for p in self.jobs.values() if p.kind == kind and p.state in ("attente", "reprise", "calcul")
                        and p.t0 <= a + 1e-9 and p.t1 >= c - 1e-9 and p.frame_myr <= 1.5 * fm]
                if same:
                    made.append(same[0])
                    continue
                if any(z.kind == kind and z.span[0] <= a + fm and z.span[1] >= c - fm and z.frame_myr <= 1.5 * fm
                       for z in self.chrono.zooms):
                    continue
                j = Travail(next(self.ids), kind, a, c, fm, auto)
                if kind == "géologie":
                    # une fenêtre qui commence où finit un calcul fin en cours (ou fait) en continue le passage
                    # recalculé, sans refaire l'histoire depuis un point de reprise
                    prev = [p for p in self.jobs.values() if p.kind == "géologie"
                            and p.state not in ("annulé", "erreur") and abs(p.t1 - a) <= max(0.5 * p.frame_myr, 1e-9)]
                    if prev:
                        j.after = prev[-1].id
                        j.t0 = prev[-1].t1
                self.jobs[j.id] = j
                made.append(j)
            self._schedule()
        return [j.as_dict() for j in made]

    def cancel(self, jid):
        with self.lock:
            j = self.jobs.get(jid)
            if j is None or j.state in ("fini", "erreur", "annulé"):
                return
            if j.stop is not None:
                j.stop.set()
            if j.proc is not None and j.proc.is_alive():
                j.proc.terminate()
            j.state = "annulé"
            self._finish_zoom(j, save=bool(j.frames))
            self._schedule()

    def jobs_list(self):
        with self.lock:
            return [j.as_dict() for j in sorted(self.jobs.values(), key=lambda j: j.id)]

    def _schedule(self):
        running = [j for j in self.jobs.values() if j.state in ("reprise", "calcul")]
        for j in sorted(self.jobs.values(), key=lambda j: j.id):
            if len(running) >= MAX_PARALLEL:
                break
            if j.state != "attente":
                continue
            job = dict(id=j.id, kind=j.kind, t0=j.t0, t1=j.t1, frame_myr=j.frame_myr, run_dir=self.run_dir,
                       end_path=os.path.join(self.run_dir, "zooms", f"suite_{os.getpid()}_{j.id}.pkl.gz"))
            if j.after is not None:
                p = self.jobs.get(j.after)
                if p is not None and p.state in ("attente", "reprise", "calcul"):
                    continue                              # on attend la fin de la fenêtre précédente
                if p is not None and p.state == "fini" and p.suite and os.path.exists(p.suite):
                    job["start_path"] = p.suite
            os.makedirs(os.path.join(self.run_dir, "zooms"), exist_ok=True)
            j.suite = job["end_path"]
            j.stop = self.ctx.Event()
            j.proc = self.ctx.Process(target=_worker, args=(job, self.queue, j.stop), daemon=True)
            j.state = "reprise" if j.kind != "naissance" else "calcul"
            j.started = time.time()
            j.proc.start()
            running.append(j)

    def _finish_zoom(self, j, save=True):
        z = zoom_from_frames(j.frames, j.events, j.t0, j.t1, j.frame_myr, j.kind)
        if j.zoom is not None and j.zoom in self.chrono.zooms:
            self.chrono.zooms.remove(j.zoom)
        j.zoom = z
        if z is not None:
            self.chrono.add(z)
            if save:
                save_zoom(z, self.run_dir)

    def _listen(self):
        while True:
            try:
                jid, kind, payload = self.queue.get()
            except (EOFError, OSError):
                return
            with self.lock:
                j = self.jobs.get(jid)
                if j is None or j.state == "annulé":
                    continue
                if kind == "reprise":
                    j.state = "reprise"
                    j.t_replay = payload[0]
                elif kind == "calcul":
                    j.state = "calcul"
                elif kind == "frames":
                    j.state = "calcul"
                    j.frames.extend(payload)
                    self._finish_zoom(j, save=False)          # les images arrivent au fil du calcul
                elif kind == "fini":
                    j.events = payload
                    j.state = "fini"
                    self._finish_zoom(j, save=True)
                    self._schedule()
                elif kind == "erreur":
                    j.state = "erreur"
                    j.message = payload.strip().splitlines()[-1] if payload else "erreur"
                    print(payload)
                    self._schedule()


# ============================================================================================ lancement
def main(argv=None):
    p = argparse.ArgumentParser(prog="simulateur.visionneuse",
                                description="Regarder une planète simulée défiler, à la vitesse choisie, et "
                                            "recalculer finement les passages vus au ralenti (dans l'appli web).")
    p.add_argument("dossier", help="dossier d'une simulation (film.npz, resume.json)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir le navigateur")
    a = p.parse_args(argv)
    if not os.path.exists(os.path.join(a.dossier, "film.npz")):
        p.error(f"{a.dossier}/film.npz introuvable (simulation lancée avec film_every_myr > 0 ?)")
    from .appli import serve
    root = os.path.dirname(os.path.abspath(a.dossier))
    serve(root, a.port, not a.sans_navigateur, page="/voir?d=" + urllib.parse.quote(os.path.basename(
        os.path.abspath(a.dossier))))


if __name__ == "__main__":
    main()

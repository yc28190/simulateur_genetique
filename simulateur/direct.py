"""Simulation en direct : la planète est calculée au rythme où on la regarde (appli web, ``appli.py``).

La simulation tourne dans un processus à part. La page lui transmet en continu l'instant regardé, la vitesse de
lecture (années simulées par seconde d'écran) et la pause. Le moteur :

* **règle le pas de temps sur la vitesse.** Il vise ``FPS`` images par seconde de lecture, soit un pas de
  ``vitesse / FPS``. Si un pas coûte plus de 1/``FPS`` seconde de calcul, le pas s'allonge d'autant pour que la
  lecture garde sa vitesse : pas = vitesse × durée de calcul d'un pas. Le pas reste toujours borné par le pas
  naturel du modèle (``dt_early_myr``, ``dt_myr`` : au-delà, la lecture attend le calcul). La naissance
  (``birth.py``) suit la même règle avec son propre pas plafonné. Pendant la vie de la planète, un pas voulu
  plus court que ``MIN_GEOLOGY_STEP_MYR`` (1 000 ans, le plus court pas où le climat à l'équilibre annuel a un
  sens) fait passer la simulation en **suivi au ralenti** : le moteur des épisodes (``realtime.py``) suit le
  climat en régime transitoire, avec ou sans vie, au pas demandé (d'un jour à 1 000 ans), par tranches de
  géologie gelée que rattrape un pas géologique (voir ``Simulation._start_watch``). Les épisodes rapides
  gardent leur horloge (de quelques jours à dix ans), raccourcie si la lecture le demande ;
* **ne prend que ``AVANCE_S`` secondes de lecture d'avance**, puis il attend. Mettre la lecture en pause met
  donc le calcul en pause ; ralentir rend les pas suivants plus fins. Un net ralentissement fait recalculer
  l'avance déjà prise au pas grossier quand elle durerait plus de ``REWIND_S`` à regarder : pendant la
  naissance (calcul rapide et sans hasard), le moteur la refait jusqu'à l'instant regardé ; pendant la vie de la
  planète, il repart d'un cliché de l'état gardé en mémoire (``Simulation.snapshot``, au plus un toutes les
  ``SNAPSHOT_EVERY_S`` secondes) et rejoint l'instant regardé d'un seul pas ;
* **envoie à la page** chaque image (état de la planète après le pas), les événements de la chronique et son
  état (phase, pas en cours, pas calculés par seconde) ;
* **à la fin, ou quand on arrête**, écrit le dossier de la simulation comme ``python -m simulateur`` : rapport,
  ``film.npz`` (les images vues, éclaircies si elles sont trop nombreuses), ``resume.json``, et ``etat.pkl``
  si on l'arrête en cours de route (on peut alors la reprendre en direct ou avec ``--continuer``).

Une simulation en direct dépend des vitesses choisies pendant qu'on la regarde (le pas en découle) : elle
n'est donc pas reproductible par sa seule graine, contrairement à une simulation lancée en ligne de commande.
"""
from __future__ import annotations

import bisect
import dataclasses
import json
import multiprocessing as mp
import os
import pickle
import threading
import time
import traceback

import numpy as np

from .affinage import MIN_GEOLOGY_STEP_MYR
from .realtime import DT_MAX_POP, MIN_GEOLOGY_STEP_YR
from .birth import T_DISK, birth_steps
from .config import SimConfig
from .film import FIELDS, SCALARS

FPS = 12.0                    # images visées par seconde de lecture
AVANCE_S = 0.5                # avance maximale du calcul sur la lecture [s de lecture]
WATCH_RELEASE = 2.0           # le suivi au ralenti cesse quand le pas voulu dépasse 2 × le plus court pas géologique
WATCH_LAG_MAX = 2.0           # suivi au ralenti tant qu'il tient au moins la moitié de la vitesse de lecture
PIPE = 1.25                   # marge : un pas dure à l'écran 1,25 fois son temps de calcul (calcul du suivant pendant
                              # qu'on regarde celui-ci, sans attente)
SNAPSHOT_EVERY_S = 1.0        # un cliché de l'état en mémoire toutes les secondes de calcul au plus
REWIND_S = 1.0                # on revient en arrière si l'avance déjà calculée durerait plus de 1 s à regarder
BIRTH_MAX_STEP_MYR = 0.5      # pas naturel le plus long de la naissance
MEMOIRE_IMAGES = 150e6        # octets d'images gardées en mémoire (au-delà, les plus anciennes s'éclaircissent)


# ============================================================================================ images
def frame_bytes(f) -> int:
    return sum(np.asarray(f[k]).nbytes for k in FIELDS)


def thin(frames: list, budget_bytes: float, keep_recent: int = 2000) -> list:
    """Éclaircit la liste d'images (une sur deux parmi les plus anciennes) tant qu'elle dépasse le budget."""
    if not frames:
        return frames
    per = max(frame_bytes(frames[0]), 1)
    while len(frames) * per > budget_bytes and len(frames) > keep_recent + 2:
        old, recent = frames[:-keep_recent], frames[-keep_recent:]
        # on garde les images d'impact (éclair) et une sur deux des autres
        old = [f for i, f in enumerate(old) if i % 2 == 0 or f.get("flash", 0.0) > 0.5]
        frames = old + recent
    return frames


def interpolate(f0: dict, f1: dict, a: float) -> dict:
    """Champs interpolés entre deux images (comme ``FilmData.at``)."""
    out = {k: np.asarray(f0[k], dtype=np.float64) * (1 - a) + np.asarray(f1[k], dtype=np.float64) * a
           for k in FIELDS}
    out["sea"] = float(f0["sea"]) * (1 - a) + float(f1["sea"]) * a
    for k, v in SCALARS.items():
        out[k] = float(f0.get(k, v)) * (1 - a) + float(f1.get(k, v)) * a
    out["flash"] = 0.0
    return out


# ============================================================================================ cadence
class Pacer:
    """Accorde le calcul à la lecture : pas de temps, avance limitée, pause, arrêt."""

    def __init__(self, ctrl, q):
        self.ctrl, self.q = ctrl, q
        self.cost = 0.05          # durée de calcul d'un pas [s] (moyenne glissante)
        self.cost_geo = 0.05      # … d'un pas géologique
        self.cost_watch = None    # … d'un pas du suivi au ralenti (inconnue avant le premier)
        self.sent_t = -1e18       # temps de la dernière image envoyée à la page
        self.sent_prev = -1e18    # temps de l'image d'avant : début du dernier pas envoyé
        self.speed_ahead = None   # naissance : vitesse à laquelle l'avance a été calculée (retour en arrière)
        self._t_resume = time.time()
        self._last_state = 0.0

    @property
    def speed_myr(self):
        return max(float(self.ctrl["speed"].value), 1e-3) * 1e-6       # Ma par seconde de lecture

    def view(self):
        """Instant regardé. La page ne l'envoie que toutes les ~0,3 s : pendant la lecture, on le prolonge à la
        vitesse de lecture depuis le dernier envoi (au plus 1 s, et jamais au-delà de la dernière image envoyée),
        pour que l'avance du calcul se mesure sur ce que la page montre vraiment."""
        c = self.ctrl
        t = float(c["t_view"].value)
        playing, upd = c.get("playing"), c.get("t_update")
        if playing is not None and upd is not None and playing.value:
            # la page ne montre rien au-delà de la dernière image envoyée : elle y attend
            ext = t + self.speed_myr * min(max(time.time() - float(upd.value), 0.0), 1.0)
            t = max(t, min(ext, self.sent_t))
        return t

    def step_myr(self, natural_myr, minimum_myr=0.0, cost=None):
        """Pas voulu : vitesse / FPS, ou plus long si le calcul ne suit pas (le pas dure alors à l'écran ``PIPE``
        fois son temps de calcul) ; borné par le pas naturel."""
        c = self.cost if cost is None else cost
        want = self.speed_myr * max(1.0 / FPS, PIPE * c)
        return float(np.clip(want, minimum_myr, natural_myr))

    def measure(self, kind=None):
        """Durée de calcul du pas qui vient de se faire, hors attente (pas, image, cliché) ; ``kind`` : « geo »
        (pas géologique) ou « watch » (pas du suivi au ralenti) pour tenir leurs coûts à part : un pas géologique
        avec la vie coûte des secondes, un pas suivi une fraction de seconde."""
        dt = min(time.time() - self._t_resume, 30.0)

        def ema(old):
            # un pas plus long est pris aussitôt (sinon la lecture attend), un plus court ne compte que peu à peu
            return dt if (old is None or dt > old) else 0.8 * old + 0.2 * dt
        self.cost = ema(self.cost)
        if kind == "geo":
            self.cost_geo = ema(self.cost_geo)
        elif kind == "watch":
            self.cost_watch = ema(self.cost_watch)

    def sent(self, times):
        """Note les instants des images envoyées (dernière et avant-dernière)."""
        ts = sorted(set([self.sent_t, self.sent_prev] + [float(x) for x in times]))
        self.sent_t = ts[-1]
        self.sent_prev = ts[-2] if len(ts) > 1 else -1e18

    def wait(self, t_myr) -> bool:
        """Attend avant de calculer le pas suivant ; vrai = arrêter. On calcule dès que la lecture n'est plus qu'à
        ``AVANCE_S`` secondes de la dernière image envoyée, **ou** dès qu'elle a commencé le dernier pas envoyé :
        le pas suivant se calcule pendant qu'on regarde celui-ci, quelle que soit sa durée à l'écran. (L'avance se
        mesure sur les images envoyées, que la lecture peut toujours atteindre : le calcul ne peut pas attendre
        une lecture qui l'attendrait.)"""
        c = self.ctrl
        while True:
            if c["stop"].value:
                return True
            view = self.view()
            ahead_s = (min(t_myr, self.sent_t) - view) / self.speed_myr
            if ahead_s <= AVANCE_S or view >= self.sent_prev - 1e-12:
                break
            if self.speed_ahead is not None and self.speed_myr < 0.5 * self.speed_ahead:
                break                         # net ralentissement : l'appelant recalcule l'avance plus finement
            time.sleep(0.03)
        self._t_resume = time.time()
        return False

    def state(self, **kw):
        now = time.time()
        if now - self._last_state > 0.25 or kw.get("force"):
            self._last_state = now
            kw.pop("force", None)
            self.q.put(("etat", dict(kw, cout_pas_s=self.cost)))


# ============================================================================================ processus de calcul
def run_live(cfg_dict, out_dir, ctrl, q, resume=False):
    """Processus de la simulation en direct (voir le module)."""
    try:
        _run_live(cfg_dict, out_dir, ctrl, q, resume)
    except Exception:                                    # noqa: BLE001 — rapportée à la page
        q.put(("erreur", traceback.format_exc()))


def _run_live(cfg_dict, out_dir, ctrl, q, resume):
    from .film import save_film
    from .report import write_report
    from .simulation import Simulation, load_state
    os.makedirs(out_dir, exist_ok=True)
    pace = Pacer(ctrl, q)
    kept: list = []                                      # images envoyées, gardées pour film.npz
    n_ev = [0]
    sent_keys: set = set()

    def send_frames(frames):
        if not frames:
            return
        pace.sent([f["t"] for f in frames])
        q.put(("images", frames))
        kept.extend(frames)
        kept[:] = thin(kept, MEMOIRE_IMAGES)

    def send_events(evs):
        new = []
        for e in evs:
            key = (round(float(e["time"]), 9), e["message"])
            if key not in sent_keys:
                sent_keys.add(key)
                new.append(e)
        if new:
            q.put(("evenements", new))

    def chron_events(sim):
        evs = sim.chron.events
        out = [dict(time=e.time, category=e.category, message=e.message, importance=e.importance)
               for e in evs[n_ev[0]:]]
        n_ev[0] = len(evs)
        send_events(out)

    if resume:
        sim = load_state(os.path.join(out_dir, "etat.pkl"))
        sim.log = None
        sim.chron.log = None
        if os.path.exists(os.path.join(out_dir, "film.npz")):
            from .film import FilmData
            fd = FilmData(os.path.join(out_dir, "film.npz"))
            old = [{**{k: fd.f[k][i] for k in FIELDS}, "t": float(fd.t[i]), "sea": float(fd.sea[i]),
                    **{k: float(fd.s[k][i]) for k in SCALARS},
                    "life": fd.life[i] if fd.life is not None else None,
                    "chem": fd.chem[i] if fd.chem is not None else None,
                    "life_map": fd.life_map[i] if fd.life_map is not None else None} for i in range(len(fd.t))]
            send_frames(old)
            send_events(fd.events)
        cfg = sim.cfg
    else:
        cfg = SimConfig(**cfg_dict)
        sim = Simulation(cfg, log=None)
    cfg.output_dir = out_dir
    cfg.verbose = False
    cfg.max_minutes = cfg.max_steps = None
    cfg.pause_at_myr = cfg.pause_before_myr = None
    q.put(("meta", dict(planete=sim.planet_name, t_max=float(cfg.max_time_myr), graine=cfg.seed)))

    if not resume:
        # ----------------------------------------------------------------- formation et naissance, en direct
        pace.state(phase="accrétion", t=0.0, pas_myr=0.0, force=True)
        sim._setup_formation()
        q.put(("meta", dict(etoile=sim.star.describe())))
        chron_events(sim)
        gen = birth_steps(sim.acc, sim.bulk, sim.star, sim.t_acc)
        last_t = -1e9
        n_birth_ev = 0
        stopped = False
        pace.speed_ahead = pace.speed_myr               # vitesse à laquelle l'avance a été calculée
        pace._t_resume = time.time()
        while True:
            t_view = pace.view()
            if pace.speed_myr < 0.5 * pace.speed_ahead and pace.sent_t > t_view + 1e-9 and last_t > t_view:
                # on vient de ralentir nettement : l'avance déjà calculée est trop grossière. La naissance est
                # rapide et sans hasard : on la refait jusqu'à l'instant regardé, puis on continue au pas fin
                q.put(("couper", t_view))
                kept[:] = [f for f in kept if f["t"] <= t_view]
                for key in [k for k in sent_keys if k[0] > t_view]:
                    sent_keys.discard(key)
                pace.sent_t = pace.sent_prev = -1e18
                pace.sent([f["t"] for f in kept[-2:]])
                gen = birth_steps(sim.acc, sim.bulk, sim.star, sim.t_acc)
                b = next(gen)
                try:
                    while b.t < t_view:
                        b = next(gen)
                except StopIteration as stop:
                    birth = stop.value
                    break
                n_birth_ev = sum(1 for e in b.events if e[0] <= t_view)
                # l'état d'où l'on repart : sans cette image, la lecture interpolerait depuis une image bien plus
                # ancienne (avant un impact, la température monterait des millions d'années trop tôt)
                last_t = b.t
                pace.speed_ahead = pace.speed_myr
                if b.t > pace.sent_t + 1e-12:
                    send_frames(sim.birth_frames([b.snapshot(b.t, flash=1.0 if b.last_impact else 0.0)]))
            try:
                b = next(gen)
            except StopIteration as stop:
                birth = stop.value
                break
            cap = pace.step_myr(BIRTH_MAX_STEP_MYR)
            b.dt_cap_myr = cap                          # pas maximal des pas suivants
            # toujours une image juste avant et juste après un impact (changement instantané)
            if b.last_impact or b.pre_impact or b.t - last_t >= 0.999 * cap or b.t <= T_DISK + 1e-12:
                pace.measure()
                last_t = b.t
                pace.speed_ahead = (max(pace.speed_ahead, pace.speed_myr) if pace.sent_t > t_view
                                    else pace.speed_myr)
                send_frames(sim.birth_frames([b.snapshot(b.t, flash=1.0 if b.last_impact else 0.0)]))
                if len(b.events) > n_birth_ev:
                    send_events([dict(time=t_, category=c_, message=m_, importance=i_)
                                 for t_, c_, m_, i_ in b.events[n_birth_ev:]])
                    n_birth_ev = len(b.events)
                pace.state(phase="naissance", t=b.t, pas_myr=cap)
                if pace.wait(b.t):
                    stopped = True
                    break
        if stopped:
            q.put(("fini", dict(raison="arrêtée pendant la naissance (rien n'est enregistré)")))
            return
        pace.speed_ahead = None
        sim._setup_after_birth(birth)
        q.put(("meta", dict(naissance_fin=float(sim.t0))))
        chron_events(sim)
    else:
        q.put(("meta", dict(etoile=sim.star.describe(), naissance_fin=float(getattr(sim, "t0", T_DISK)))))

    # --------------------------------------------------------------------- vie de la planète, en direct
    early, late = float(cfg.dt_early_myr), float(cfg.dt_myr)
    last = [-1e9]
    snaps: list = []                                     # clichés de l'état en mémoire : (temps, octets)
    snap_wall = [0.0]
    last_sig: list = [None]                              # (épisode ou « geo », pas faits) au dernier appel du crochet
    rewind: list = [None]                                # cliché où revenir (net ralentissement)
    pace.speed_ahead = None

    def hook(s, t):
        ep = s.episode
        in_ep = ep is not None
        watching = getattr(s, "watch_yr", None) is not None
        f = s.frame_now()
        spacing = pace.speed_myr / FPS
        # une image par pas géologique ; pendant un épisode, une par écart voulu, et toujours celle d'un grand impact
        if f is not None and f["t"] > last[0] + 1e-12 and (f["t"] - last[0] >= 0.999 * spacing or not in_ep
                                                            or f.get("flash", 0.0) > 0.5):
            last[0] = f["t"]
            send_frames([f])
        chron_events(s)
        # ------------------------------------------------ coût du pas qui vient de se faire, selon son mode
        sig = (id(ep), ep.step_count, ep.watch) if in_ep else ("geo", len(s.clock))
        prev = last_sig[0]
        kind = None
        if prev is not None and prev[0] == sig[0] and sig[1] == prev[1] + 1:
            kind = "geo" if not in_ep else ("watch" if ep.watch else "episode")
        last_sig[0] = sig
        if kind in ("geo", "watch"):
            pace.measure(kind)
        t_view = pace.view()
        gap = max(t_view - t, 0.0)               # derrière la lecture : on la rejoint d'un seul pas
        # ------------------------------------------------ pas géologique, ou suivi au ralenti
        # Sous le plus court pas géologique, le moteur des épisodes suit la planète (realtime.py), tant qu'il tient
        # au moins la moitié de la vitesse de lecture : avec la vie, son pas ne dépasse pas dix ans (régime des
        # populations) ; au-delà, des pas géologiques plus longs tiennent la vitesse demandée.
        v = pace.speed_myr
        cw = pace.cost_watch
        life = s.bio is not None and s.bio.alive
        cap_myr = (DT_MAX_POP if life else MIN_GEOLOGY_STEP_YR) * 1e-6
        rate_watch = cap_myr / cw if cw else float("inf")         # Ma suivis par seconde de calcul, au mieux
        want_watch = max(pace.step_myr(1e9, 0.0, cost=cw or 0.0), gap)
        want_geo = max(pace.step_myr(1e9, 0.0, cost=pace.cost_geo), gap)
        limit = MIN_GEOLOGY_STEP_MYR * (WATCH_RELEASE if watching else 1.0)
        if want_watch < limit and rate_watch >= v / WATCH_LAG_MAX:
            s.watch_yr = want_watch * 1e6
        else:
            s.watch_yr = None
        dt_e = float(np.clip(want_geo, MIN_GEOLOGY_STEP_MYR, early))
        dt_l = float(np.clip(want_geo, MIN_GEOLOGY_STEP_MYR, late))
        s.cfg.dt_early_myr, s.cfg.dt_myr = dt_e, dt_l
        age = t - getattr(s, "t0", t)
        if in_ep:
            phase = "suivi au ralenti" if ep.watch else "épisode rapide"
            pas = ep.dt_yr * 1e-6
        else:
            phase = "vie de la planète"
            pas = dt_e if age < 300.0 else dt_l
        pace.state(phase=phase, t=float(t), pas_myr=pas,
                   episode=(ep.summary.cause if in_ep else None),
                   annee=(float(ep.year0 + ep.year) if in_ep else None))
        # ------------------------------------------------ clichés pour revenir en arrière
        if time.time() - snap_wall[0] >= SNAPSHOT_EVERY_S:
            snaps.append((float(t), s.snapshot()))       # (fait pendant l'attente : ne compte pas dans le coût)
            snap_wall[0] = time.time()
            # on garde le dernier cliché d'avant la lecture et tous ceux d'après
            older = [k for k, (ts, _) in enumerate(snaps) if ts <= t_view]
            if len(older) > 1:
                del snaps[:older[-1]]
        pace.speed_ahead = (max(pace.speed_ahead or 0.0, pace.speed_myr) if pace.sent_t > t_view
                            else pace.speed_myr)
        if pace.wait(t):
            return True
        # ------------------------------------------------ net ralentissement : retour à l'instant regardé
        t_view = pace.view()
        if pace.speed_myr < 0.5 * pace.speed_ahead and pace.sent_t > t_view:
            lead_s = (pace.sent_t - t_view) / pace.speed_myr
            back = [(ts, b) for ts, b in snaps if ts <= t_view + 1e-12]
            if lead_s > REWIND_S and back:
                rewind[0] = (back[-1][0], back[-1][1], t_view)
                return True
            pace.speed_ahead = pace.speed_myr            # avance courte : on la garde
            return pace.wait(t)
        return False

    while True:
        sim.on_step = hook
        pace._t_resume = time.time()
        res = sim.run()
        sim.on_step = None
        if rewind[0] is None:
            break
        # L'avance calculée au pas grossier serait trop longue à regarder à la nouvelle vitesse : on repart du
        # dernier cliché d'avant l'instant regardé, et la suite est recalculée au pas fin (c'est une nouvelle
        # réalisation : les événements tirés au hasard ne retombent pas forcément aux mêmes instants).
        t_snap, blob, t_view = rewind[0]
        rewind[0] = None
        sim = pickle.loads(blob)
        q.put(("couper", t_snap))
        kept[:] = [f for f in kept if f["t"] <= t_snap + 1e-12]
        for key in [k for k in sent_keys if k[0] > t_snap + 1e-12]:
            sent_keys.discard(key)
        n_ev[0] = len(sim.chron.events)
        pace.sent_t = pace.sent_prev = -1e18
        pace.sent([f["t"] for f in kept[-2:]])
        last[0] = pace.sent_t
        del snaps[:]
        snaps.append((t_snap, blob))
        snap_wall[0] = time.time()
        pace.speed_ahead = None
    f = sim.frame_now()
    if f is not None and f["t"] > last[0]:
        send_frames([f])
    chron_events(sim)
    # ------------------------------------------------------------------------- dossier de la simulation
    cfg.dt_early_myr, cfg.dt_myr = early, late          # réglages d'origine dans resume.json et etat.pkl
    q.put(("etat", dict(phase="écriture du rapport", t=float(res.end_time), pas_myr=0.0)))
    res.film = kept
    write_report(res, out_dir, animation=False)
    save_film(res, out_dir)
    p = os.path.join(out_dir, "etat.pkl")
    if sim._paused:
        sim.dump(p)
    elif os.path.exists(p):
        os.remove(p)
    q.put(("fini", dict(raison=res.fate, suspendue=bool(sim._paused), t=float(res.end_time))))


# ============================================================================================ côté serveur
class LiveRun:
    """Une simulation en direct vue par le serveur : processus de calcul, images reçues, commandes de lecture."""

    def __init__(self, out_dir, cfg_dict=None, resume=False, speed=5e5):
        ctx = mp.get_context("spawn")
        self.out_dir = out_dir
        self.ctrl = dict(t_view=ctx.Value("d", T_DISK), speed=ctx.Value("d", float(speed)), stop=ctx.Value("b", 0),
                         playing=ctx.Value("b", 0), t_update=ctx.Value("d", time.time()))
        self.q = ctx.Queue()
        self.frames: list = []
        self.times: list = []
        self.events: list = []
        self.meta: dict = dict(planete=os.path.basename(out_dir), etoile="", t_max=None)
        self.state: dict = dict(phase="démarrage", t=0.0, pas_myr=0.0)
        self.status = "en cours"        # en cours, terminée, suspendue, erreur
        self.message = ""
        self.lock = threading.RLock()
        self.started = time.time()
        self.proc = ctx.Process(target=run_live, args=(cfg_dict, out_dir, self.ctrl, self.q, resume), daemon=True)
        self.proc.start()
        threading.Thread(target=self._listen, daemon=True).start()

    # ------------------------------------------------------------------ messages du calcul
    def _listen(self):
        while True:
            try:
                kind, payload = self.q.get()
            except (EOFError, OSError):
                return
            with self.lock:
                if kind == "images":
                    for f in payload:
                        if self.times and f["t"] <= self.times[-1] + 1e-12:
                            continue
                        self.frames.append(f)
                        self.times.append(float(f["t"]))
                    if len(self.frames) > 50 and len(self.frames) % 200 == 0:
                        self.frames = thin(self.frames, MEMOIRE_IMAGES)
                        self.times = [float(f["t"]) for f in self.frames]
                elif kind == "couper":
                    keep = [i for i, tt in enumerate(self.times) if tt <= payload]
                    self.frames = [self.frames[i] for i in keep]
                    self.times = [self.times[i] for i in keep]
                    self.events = [e for e in self.events if e["time"] <= payload]
                elif kind == "evenements":
                    self.events.extend(payload)
                    self.events.sort(key=lambda e: e["time"])
                elif kind == "meta":
                    self.meta.update(payload)
                elif kind == "etat":
                    self.state = payload
                elif kind == "fini":
                    self.status = "suspendue" if payload.get("suspendue") else "terminée"
                    self.message = payload.get("raison", "")
                    self.state = dict(self.state, phase=self.status)
                    return
                elif kind == "erreur":
                    self.status = "erreur"
                    self.message = payload.strip().splitlines()[-1]
                    print(payload)
                    return

    # ------------------------------------------------------------------ commandes de la page
    def set_view(self, t, speed, playing):
        """La page indique où en est la lecture ; en pause, le calcul s'arrête dès qu'il a pris son avance."""
        self.ctrl["t_view"].value = float(t)
        self.ctrl["speed"].value = float(max(speed, 1e-3))
        self.ctrl["playing"].value = 1 if playing else 0
        self.ctrl["t_update"].value = time.time()

    def stop(self):
        """Arrête la simulation : le processus écrit le dossier (avec etat.pkl pour la reprendre)."""
        self.ctrl["stop"].value = 1

    # ------------------------------------------------------------------ données pour l'affichage
    def bracket(self, t):
        """(image avant, image après, fraction, écart [Ma]) autour de ``t``."""
        with self.lock:
            n = len(self.times)
            if n == 0:
                return None
            if n == 1 or t <= self.times[0]:
                return self.frames[0], self.frames[0], 0.0, 0.0
            k = min(max(bisect.bisect_right(self.times, t) - 1, 0), n - 2)
            t0, t1 = self.times[k], self.times[k + 1]
            a = float(np.clip((t - t0) / max(t1 - t0, 1e-12), 0, 1))
            return self.frames[k], self.frames[k + 1], a, (t1 - t0)

    def chem_at(self, t):
        br = self.bracket(t)
        if br is None:
            return None
        f0, f1, a, _ = br
        return (f1 if a >= 0.5 else f0).get("chem")

    def life_at(self, t):
        """(espèces dominantes, carte de leurs territoires) de l'image la plus proche de ``t``."""
        br = self.bracket(t)
        if br is None:
            return None, None
        f0, f1, a, _ = br
        f = f1 if a >= 0.5 else f0
        return f.get("life"), f.get("life_map")

    def at(self, t):
        br = self.bracket(t)
        if br is None:
            return None, 0.0
        f0, f1, a, gap = br
        return interpolate(f0, f1, a), gap

    def frontier(self):
        with self.lock:
            return self.times[-1] if self.times else None

    def info(self):
        with self.lock:
            return dict(etat=self.status, message=self.message, frontiere=self.times[-1] if self.times else None,
                        t_min=self.times[0] if self.times else T_DISK, images=len(self.frames),
                        evenements=len(self.events), calcul=self.state, duree=time.time() - self.started,
                        vitesse=self.ctrl["speed"].value)

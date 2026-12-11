"""Appli web du simulateur : choisir et régler une simulation, la regarder se calculer en direct, relire les
simulations terminées.

    python -m simulateur.appli                       # http://localhost:8765, simulations du dossier sorties/
    python -m simulateur.appli --dossier mes_essais --port 9000 --sans-navigateur

* **Accueil** : la liste des simulations du dossier (terminées, suspendues, en cours) et le formulaire d'une
  nouvelle simulation (graine, préréglage, étoile, orbite, lune, journée, eau, durée, points de reprise…).
* **En direct** (``direct.py``) : la simulation avance au rythme de la lecture. Son pas de temps suit la vitesse
  choisie, et la pause l'arrête. « Arrêter » écrit le dossier, qu'on peut relire ou reprendre en direct.
* **Relecture** (``visionneuse.py``) : une simulation terminée, à la vitesse voulue, avec recalcul fin des
  passages vus au ralenti.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import threading
import urllib.parse
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import PRESETS, SimConfig, make_config
from .direct import LiveRun
from .film import Globe
from . import zooms
from .portraits import draw as draw_portrait
from .visionneuse import ColorBook, Visionneuse, format_events, life_lut, life_payload, render_png

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = {"/": "accueil.html", "/index.html": "accueil.html", "/voir": "visionneuse.html"}

# champs du formulaire : nom, libellé, type, valeur par défaut (None : laissée au hasard de l'accrétion), aide
FORM = [
    ("seed", "Graine", "int", None, "chaque graine donne une planète différente et reproductible ; vide : au hasard"),
    ("preset", "Préréglage", "preset", "rapide", "résolution et finesse du calcul"),
    ("star_mass", "Masse de l'étoile (M☉)", "float", 1.0, "0,6 à 1,4 pour une vie longue ; au-delà de 8 : supernova"),
    ("orbit_au", "Orbite visée par le disque (UA)", "float", 1.0, "centre du disque d'embryons planétaires"),
    ("final_orbit_au", "Orbite finale (UA)", "float", None, "vide : celle que donne l'accrétion"),
    ("eccentricity", "Excentricité", "float", None, "vide : celle que donne l'accrétion"),
    ("obliquity_deg", "Obliquité (°)", "float", None, "inclinaison de l'axe ; vide : tirée au hasard"),
    ("moon_mass_ratio", "Lune (masse relative)", "float", None, "Terre : 0,0123 ; 0 : pas de lune ; vide : selon le dernier impact géant"),
    ("day_length_h", "Journée initiale (h)", "float", None, "juste après le dernier impact géant ; vide : selon l'impact"),
    ("water_mass_fraction", "Eau (fraction de la masse)", "float", None, "Terre : ~0,0003 à 0,001 ; vide : selon l'accrétion"),
    ("max_time_myr", "Durée maximale (Ma)", "float", 4600.0, "la simulation s'arrête au plus tard à cet âge"),
    ("checkpoint_every_myr", "Points de reprise tous les (Ma)", "float", 100.0, "pour recalculer finement en relecture ; 0 : aucun"),
    ("nom", "Nom du dossier", "str", None, "vide : planete_<graine>"),
]
TERRE = dict(star_mass=1.0, orbit_au=1.0, final_orbit_au=1.0, eccentricity=0.017, obliquity_deg=23.4,
             moon_mass_ratio=0.0123, day_length_h=5.0)


class Appli:
    def __init__(self, root="sorties"):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self.globe = Globe(seed=7)
        self.replays: dict[str, Visionneuse] = {}
        self.lives: dict[str, LiveRun] = {}
        self.lock = threading.RLock()
        self.portraits: dict[str, bytes] = {}

    # ------------------------------------------------------------------ le vivant
    def colors_of(self, r):
        book = getattr(r, "colors", None)
        if book is None:
            book = r.colors = ColorBook()
        return book

    def life(self, r, t, d_param):
        """Espèces dominantes à l'instant ``t`` (avec couleur et portrait) pour le panneau « Êtres vivants »."""
        if isinstance(r, Visionneuse) and not r.has_life_data():
            return {"vie": False, "absent": True}
        summ, _ = r.life_at(t)
        return life_payload(summ, self.colors_of(r), t, d_param)

    # ------------------------------------------------------------------ vues rapprochées
    def zoom_views(self, r, t):
        """Vues rapprochées disponibles à l'instant ``t`` (site, molécules, première cellule, cellules)."""
        life, _ = r.life_at(t)
        return zooms.describe(r.chem_at(t), life, t)

    def zoom_image(self, r, view, t, clock, d_param):
        life, _ = r.life_at(t)
        seed = zlib.crc32(str(d_param).encode())
        return zooms.render(view, r.chem_at(t), life, t, clock, seed=seed)

    def portrait(self, r, t, sid, key):
        if key in self.portraits:
            return self.portraits[key]
        summ, _ = r.life_at(t)
        e = next((e for e in (summ or {}).get("especes", []) if e["id"] == sid), None)
        if e is None:
            return None
        png = self.portraits[key] = draw_portrait(e)
        return png

    # ------------------------------------------------------------------ dossiers
    def path(self, d: str) -> str:
        """Dossier d'une simulation, désigné par son nom dans le dossier racine."""
        name = os.path.basename(os.path.normpath(d or ""))
        if not name or name in (".", ".."):
            raise ValueError("dossier de simulation non précisé")
        return os.path.join(self.root, name)

    def simulations(self):
        out = []
        for name in sorted(os.listdir(self.root)):
            p = os.path.join(self.root, name)
            if not os.path.isdir(p):
                continue
            has_film = os.path.exists(os.path.join(p, "film.npz"))
            live = self.lives.get(name)
            if not (has_film or live or os.path.exists(os.path.join(p, "resume.json"))):
                continue
            info = dict(dossier=name, planete=name, graine=None, fin=None, film=has_film,
                        suspendue=os.path.exists(os.path.join(p, "etat.pkl")), direct=None)
            try:
                with open(os.path.join(p, "resume.json"), encoding="utf-8") as f:
                    r = json.load(f)
                info.update(planete=r["résumé"].get("planète", name), graine=r["configuration"].get("seed"),
                            fin=r["résumé"].get("fin de la simulation"))
            except (OSError, KeyError, ValueError):
                pass
            if live is not None:
                info.update(direct=live.status, planete=live.meta.get("planete", name))
            info["mtime"] = os.path.getmtime(p)
            out.append(info)
        return sorted(out, key=lambda i: -i["mtime"])

    def get(self, d):
        """La simulation à afficher : en direct si un calcul en direct tourne pour ce dossier, sinon relecture."""
        name = os.path.basename(self.path(d))
        with self.lock:
            live = self.lives.get(name)
            if live is not None and live.status == "en cours":
                return live
            v = self.replays.get(name)
            if v is None:
                if not os.path.exists(os.path.join(self.path(d), "film.npz")):
                    if live is not None:
                        return live
                    raise FileNotFoundError(f"{name} : film.npz introuvable")
                v = self.replays[name] = Visionneuse(self.path(d))
            return v

    # ------------------------------------------------------------------ nouvelle simulation
    def launch(self, params: dict) -> str:
        """Crée et lance une simulation en direct ; renvoie le nom de son dossier."""
        vals = {}
        for key, _, kind, default, _ in FORM:
            v = params.get(key, default)
            if v in (None, ""):
                v = default
            if v is None:
                continue
            vals[key] = int(v) if kind == "int" else float(v) if kind == "float" else str(v)
        if "seed" not in vals:
            vals["seed"] = int.from_bytes(os.urandom(2), "little")
        preset = vals.pop("preset", "rapide")
        if preset not in PRESETS:
            raise ValueError(f"préréglage inconnu : {preset}")
        nom = re.sub(r"[^\w.-]+", "_", vals.pop("nom", "") or f"planete_{vals['seed']}").strip("._") or "planete"
        cfg = make_config(preset, verbose=False, **vals)
        name, k = nom, 2
        while os.path.exists(os.path.join(self.root, name)) or name in self.lives:
            name, k = f"{nom}_{k}", k + 1
        out = os.path.join(self.root, name)
        os.makedirs(out)
        cfg.output_dir = out
        with self.lock:
            self.lives[name] = LiveRun(out, cfg.to_dict(), speed=float(params.get("vitesse", 5e5)))
            self.replays.pop(name, None)
        return name

    def resume(self, d) -> str:
        """Reprend en direct une simulation suspendue (etat.pkl)."""
        p = self.path(d)
        if not os.path.exists(os.path.join(p, "etat.pkl")):
            raise ValueError("cette simulation n'est pas suspendue (etat.pkl absent)")
        name = os.path.basename(p)
        with self.lock:
            live = self.lives.get(name)
            if live is not None and live.status == "en cours":
                return name
            self.lives[name] = LiveRun(p, None, resume=True)
            self.replays.pop(name, None)
        return name

    # ------------------------------------------------------------------ données du direct
    def live_meta(self, live: LiveRun):
        with live.lock:
            evs = list(live.events)
            t_max = live.meta.get("t_max") or 4600.0
            impacts = [float(f["t"]) for f in live.frames if f.get("flash", 0.0) > 0.5]
            t_min = live.times[0] if live.times else 3.0
        return dict(direct=True, planete=live.meta.get("planete", ""), etoile=live.meta.get("etoile", ""),
                    destin=live.message, t_min=t_min, t_max=float(t_max),
                    naissance_fin=live.meta.get("naissance_fin"), evenements=format_events(evs, 0.0, float(t_max)),
                    impacts=impacts, affinable=False, points_reprise=[], zooms=[], pas_min_geologie=None)

    def live_image(self, live: LiveRun, t, spin, clock, flash, vie=False):
        d, gap = live.at(t)
        if d is None:
            return None, {}
        if vie:
            summ, lmap = live.life_at(t)
            d["life_map"], d["life_lut"] = lmap, life_lut(summ, self.colors_of(live))
        return render_png(self.globe, d, t, spin, clock, flash,
                          {"X-Ecart-Ma": f"{gap:.6g}", "X-Ecart-Base-Ma": f"{gap:.6g}", "X-Zoom": "0"})


# ============================================================================================ serveur web
def make_handler(app: Appli):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):          # silencieux
            pass

        def _send(self, code, body: bytes, ctype, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in (headers or {}):
                self.send_header("Cache-Control", "no-store")
            for k, val in (headers or {}).items():
                self.send_header(k, val)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v_[0] for k, v_ in urllib.parse.parse_qs(u.query).items()}
            try:
                if u.path in PAGES:
                    with open(os.path.join(HERE, PAGES[u.path]), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                elif u.path == "/api/simulations":
                    self._json(app.simulations())
                elif u.path == "/api/formulaire":
                    self._json(dict(champs=[dict(nom=k, libelle=l, type=t, defaut=d, aide=a) for k, l, t, d, a in FORM],
                                    prereglages=sorted(PRESETS), terre=TERRE))
                elif u.path == "/api/meta":
                    r = app.get(q.get("d"))
                    self._json(app.live_meta(r) if isinstance(r, LiveRun) else r.meta())
                elif u.path == "/api/image":
                    r = app.get(q.get("d"))
                    args = (float(q.get("t", 0)), float(q.get("spin", 0)), float(q.get("clock", 0)),
                            float(q.get("flash", 0)), q.get("vie") == "1")
                    png, info = app.live_image(r, *args) if isinstance(r, LiveRun) else r.image(*args)
                    if png is None:
                        self._send(204, b"", "image/png")
                    else:
                        self._send(200, png, "image/png", info)
                elif u.path == "/api/vie":
                    r = app.get(q.get("d"))
                    self._json(app.life(r, float(q.get("t", 0)), q.get("d")))
                elif u.path == "/api/zooms":
                    r = app.get(q.get("d"))
                    self._json(app.zoom_views(r, float(q.get("t", 0))))
                elif u.path == "/api/zoom":
                    r = app.get(q.get("d"))
                    png = app.zoom_image(r, q.get("vue", "site"), float(q.get("t", 0)), float(q.get("clock", 0)),
                                         q.get("d"))
                    self._send(200, png, "image/png")
                elif u.path == "/api/portrait":
                    r = app.get(q.get("d"))
                    png = app.portrait(r, float(q.get("t", 0)), int(q.get("id", -1)), q.get("h", ""))
                    if png is None:
                        self._send(404, b"introuvable", "text/plain")
                    else:
                        self._send(200, png, "image/png", {"Cache-Control": "max-age=86400"})
                elif u.path == "/api/travaux":
                    r = app.get(q.get("d"))
                    self._json([] if isinstance(r, LiveRun) else r.jobs_list())
                elif u.path == "/api/direct":
                    live = app.lives.get(os.path.basename(app.path(q.get("d"))))
                    self._json(live.info() if live is not None else {"etat": "aucun"})
                else:
                    self._send(404, b"introuvable", "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError as e:
                self._json({"erreur": str(e)}, 404)
            except Exception as e:                       # noqa: BLE001
                self._json({"erreur": str(e)}, 500)

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v_[0] for k, v_ in urllib.parse.parse_qs(u.query).items()}
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                if u.path == "/api/lancer":
                    self._json({"dossier": app.launch(body)})
                elif u.path == "/api/continuer":
                    self._json({"dossier": app.resume(body.get("d") or q.get("d"))})
                elif u.path == "/api/direct":
                    live = app.lives.get(os.path.basename(app.path(q.get("d"))))
                    if live is None:
                        raise ValueError("aucune simulation en direct pour ce dossier")
                    live.set_view(float(body["t"]), float(body["vitesse"]), bool(body.get("lecture", True)))
                    self._json(live.info())
                elif u.path == "/api/direct/arreter":
                    live = app.lives.get(os.path.basename(app.path(q.get("d"))))
                    if live is not None:
                        live.stop()
                    self._json({"ok": True})
                elif u.path == "/api/affiner":
                    r = app.get(q.get("d"))
                    self._json(r.refine(float(body["t0"]), float(body["t1"]), float(body["pas"]),
                                        bool(body.get("auto", False))))
                elif u.path == "/api/annuler":
                    app.get(q.get("d")).cancel(int(body["id"]))
                    self._json({"ok": True})
                else:
                    self._send(404, b"introuvable", "text/plain")
            except Exception as e:                       # noqa: BLE001
                self._json({"erreur": str(e)}, 400)

    return Handler


def serve(root="sorties", port=8765, open_browser=True, host="127.0.0.1", page="/"):
    app = Appli(root)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    url = f"http://{host}:{httpd.server_address[1]}{page}"
    print(f"Simulateur de planète : {url}   (simulations dans {app.root} ; Ctrl+C pour quitter)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        for live in app.lives.values():
            if live.status == "en cours":
                live.stop()
    return app


def main(argv=None):
    p = argparse.ArgumentParser(prog="simulateur.appli",
                                description="Appli web : régler et lancer une simulation, la regarder se calculer "
                                            "en direct, relire les simulations terminées.")
    p.add_argument("--dossier", default="sorties", help="dossier des simulations (défaut : sorties)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir le navigateur")
    a = p.parse_args(argv)
    serve(a.dossier, a.port, not a.sans_navigateur)


if __name__ == "__main__":
    main()

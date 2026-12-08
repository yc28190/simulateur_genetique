"""Interface en ligne de commande.

Exemples ::

    python -m simulateur                         # graine 42, préréglage standard
    python -m simulateur --seed 7 --preset rapide
    python -m simulateur --star-mass 0.9 --orbit 0.95 --max-time 8000
    python -m simulateur --water 0.002 --obliquity 23 --out sorties/ma_planete
    python -m simulateur --seed 1 --preset rapide --annees 5000
    python -m simulateur --seed 1 --preset rapide --annees 100000 --duree-max 10
    python -m simulateur --continuer sorties/planete_1 --annees 10000

Quand la vie apparaît, la simulation géologique s'arrête et la planète est suivie en temps réel,
mois après mois, pendant --annees ans (ou --duree-max minutes de calcul). Ctrl+C arrête proprement la phase temps réel : le rapport
est écrit et l'état est sauvegardé (etat.pkl), ce qui permet de la reprendre avec --continuer.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

from .config import PRESETS, make_config


def build_parser():
    p = argparse.ArgumentParser(
        prog="simulateur",
        description="Simulateur de planète : accrétion, géologie, climat, océans, chimie prébiotique, "
                    "évolution de la vie, jusqu'à la destruction de la planète.")
    p.add_argument("--seed", type=int, default=42, help="graine aléatoire (chaque graine = une planète)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="standard",
                   help="résolution/vitesse : rapide, standard ou fin")
    p.add_argument("--star-mass", type=float, default=None, help="masse de l'étoile (masses solaires)")
    p.add_argument("--orbit", type=float, default=None, help="distance orbitale visée (UA)")
    p.add_argument("--max-time", type=float, default=None, help="durée maximale (millions d'années)")
    p.add_argument("--water", type=float, default=None, help="fraction massique d'eau imposée (ex. 0.0005)")
    p.add_argument("--obliquity", type=float, default=None, help="obliquité imposée (degrés)")
    p.add_argument("--embryos", type=int, default=None, help="nombre d'embryons planétaires")
    p.add_argument("--grid", type=str, default=None, help="résolution de la grille, ex. 48x96")
    p.add_argument("--out", type=str, default=None, help="dossier de sortie (défaut : sorties/planete_<graine>)")
    p.add_argument("--annees", type=float, default=None,
                   help="années simulées en temps réel après l'apparition de la vie (défaut : 100)")
    p.add_argument("--pas-mois", type=float, default=None,
                   help="pas de temps de la phase temps réel, en mois (défaut : 1)")
    p.add_argument("--pas-annees", type=float, default=None,
                   help="pas de temps de la phase temps réel, en années (au plus 5) ; remplace --pas-mois")
    p.add_argument("--duree-max", type=float, default=None, metavar="MINUTES",
                   help="arrête proprement la phase temps réel après ce temps de calcul")
    p.add_argument("--vie-geologique", action="store_true",
                   help="ne pas passer en temps réel : la vie évolue sur les temps géologiques")
    p.add_argument("--continuer", type=str, default=None, metavar="DOSSIER",
                   help="reprendre la phase temps réel sauvegardée dans DOSSIER (avec --annees)")
    p.add_argument("--no-animation", action="store_true", help="ne pas produire le GIF animé")
    p.add_argument("--quiet", action="store_true", help="n'affiche que le résumé")
    return p


def _step_years(args):
    if args.pas_annees:
        return args.pas_annees
    if args.pas_mois:
        return args.pas_mois / 12.0
    return None


def _save_state(sim, out):
    if sim.realtime is None:
        return None
    p = os.path.join(out, "etat.pkl")
    log = sim.log
    sim.log = None
    sim.chron.log = None
    try:
        with open(p, "wb") as f:
            pickle.dump(sim, f, protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        sim.log = log
        if hasattr(sim.chron, "log"):
            sim.chron.log = log
    return p


def _print_summary(res, page, t0, state):
    print("\n" + "=" * 72)
    print(f"Planète {res.planet_name} — {res.fate}")
    for k, v in res.summary.items():
        if k in ("destin", "étoile"):
            continue
        print(f"  {k:42s} {v}")
    print(f"\nRapport : {os.path.abspath(page)}   ({time.time()-t0:.0f} s au total)")
    if state:
        print(f"État sauvegardé : {os.path.abspath(state)}  (reprise : --continuer {os.path.dirname(state)})")


def main(argv=None):
    args = build_parser().parse_args(argv)
    from .report import write_report

    t0 = time.time()
    if args.continuer:
        p = os.path.join(args.continuer, "etat.pkl")
        if not os.path.exists(p):
            print(f"Aucun état sauvegardé dans {args.continuer} (fichier etat.pkl absent).", file=sys.stderr)
            return 2
        with open(p, "rb") as f:
            sim = pickle.load(f)
        if not args.quiet:
            sim.log = print
            if hasattr(sim.chron, "log"):
                sim.chron.log = print
        step = _step_years(args)
        if step:
            sim.realtime.dt_yr = float(min(max(step, 1.0 / 365.0), 5.0))
        res = sim.continue_realtime(args.annees if args.annees is not None else sim.cfg.realtime_years,
                                    max_minutes=args.duree_max)
        out = args.continuer
        print("\nGénération du rapport…")
        page, images, data = write_report(res, out, animation=not args.no_animation)
        _print_summary(res, page, t0, _save_state(sim, out))
        return 0

    over = dict(seed=args.seed, star_mass=args.star_mass, orbit_au=args.orbit, max_time_myr=args.max_time,
                water_mass_fraction=args.water, obliquity_deg=args.obliquity, n_embryos=args.embryos,
                verbose=not args.quiet, realtime_years=args.annees, realtime_step_years=_step_years(args),
                realtime_max_minutes=args.duree_max)
    if args.vie_geologique:
        over["realtime"] = False
    if args.grid:
        try:
            nlat, nlon = (int(x) for x in args.grid.lower().split("x"))
        except ValueError:
            print("--grid attend la forme NLATxNLON, par exemple 48x96", file=sys.stderr)
            return 2
        over.update(nlat=nlat, nlon=nlon)
    cfg = make_config(args.preset, **over)
    out = args.out or os.path.join("sorties", f"planete_{cfg.seed}")
    cfg.output_dir = out

    from .simulation import Simulation

    sim = Simulation(cfg)
    res = sim.run()
    print("\nGénération du rapport…")
    page, images, data = write_report(res, out, animation=not args.no_animation)
    _print_summary(res, page, t0, _save_state(sim, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

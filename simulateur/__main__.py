"""Interface en ligne de commande.

Exemples ::

    python -m simulateur                         # graine 42, préréglage standard
    python -m simulateur --seed 7 --preset rapide
    python -m simulateur --star-mass 0.9 --orbit 0.95 --max-time 8000
    python -m simulateur --water 0.002 --obliquity 23 --out sorties/ma_planete
"""

from __future__ import annotations

import argparse
import os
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
    p.add_argument("--no-animation", action="store_true", help="ne pas produire le GIF animé")
    p.add_argument("--quiet", action="store_true", help="n'affiche que le résumé")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    over = dict(seed=args.seed, star_mass=args.star_mass, orbit_au=args.orbit, max_time_myr=args.max_time,
                water_mass_fraction=args.water, obliquity_deg=args.obliquity, n_embryos=args.embryos,
                verbose=not args.quiet)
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

    from .report import write_report
    from .simulation import Simulation

    t0 = time.time()
    res = Simulation(cfg).run()
    print("\nGénération du rapport…")
    page, images, data = write_report(res, out, animation=not args.no_animation)
    print("\n" + "=" * 72)
    print(f"Planète {res.planet_name} — {res.fate}")
    for k, v in res.summary.items():
        if k in ("destin", "étoile"):
            continue
        print(f"  {k:42s} {v}")
    print(f"\nRapport : {os.path.abspath(page)}   ({time.time()-t0:.0f} s au total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

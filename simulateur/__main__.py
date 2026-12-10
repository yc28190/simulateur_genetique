"""Interface en ligne de commande.

Exemples ::

    python -m simulateur                         # graine 42, préréglage standard
    python -m simulateur --seed 7 --preset rapide
    python -m simulateur --star-mass 0.9 --orbit 0.95 --max-time 8000
    python -m simulateur --seed 1 --preset rapide --duree-max 10
    python -m simulateur --continuer sorties/planete_1 --duree-max 30

La simulation n'a qu'une horloge, de la formation de la planète à sa destruction : pas de quelques
millions d'années quand tout est stable, de quelques jours à quelques années quand un événement
perturbe la planète et sa vie. Ctrl+C, --duree-max ou --pas-max suspendent la simulation : le rapport
est écrit, l'état est sauvegardé (etat.pkl) et --continuer reprend exactement là où elle s'était arrêtée.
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
                   help="résolution/vitesse : rapide, standard, fin ou complet (24 à 48 h pour une planète entière)")
    p.add_argument("--star-mass", type=float, default=None, help="masse de l'étoile (masses solaires)")
    p.add_argument("--orbit", type=float, default=None, help="distance orbitale visée (UA)")
    p.add_argument("--max-time", type=float, default=None, help="durée maximale (millions d'années)")
    p.add_argument("--water", type=float, default=None, help="fraction massique d'eau imposée (ex. 0.0005)")
    p.add_argument("--obliquity", type=float, default=None, help="obliquité imposée (degrés)")
    p.add_argument("--moon", type=float, default=None,
                   help="lune imposée : masse relative à la planète (Terre : 0.0123 ; 0 = pas de lune)")
    p.add_argument("--day", type=float, default=None,
                   help="durée du jour imposée juste après le dernier impact géant (heures)")
    p.add_argument("--final-orbit", type=float, default=None, help="demi-grand axe final imposé (UA)")
    p.add_argument("--eccentricity", type=float, default=None, help="excentricité orbitale imposée")
    p.add_argument("--embryos", type=int, default=None, help="nombre d'embryons planétaires")
    p.add_argument("--grid", type=str, default=None, help="résolution de la grille, ex. 48x96")
    p.add_argument("--out", type=str, default=None, help="dossier de sortie (défaut : sorties/planete_<graine>)")
    p.add_argument("--duree-max", type=float, default=None, metavar="MINUTES",
                   help="suspend la simulation après ce temps de calcul (reprise avec --continuer)")
    p.add_argument("--pas-max", type=int, default=None, metavar="N",
                   help="suspend la simulation après N pas (reprise avec --continuer)")
    p.add_argument("--continuer", type=str, default=None, metavar="DOSSIER",
                   help="reprend la simulation suspendue sauvegardée dans DOSSIER")
    p.add_argument("--no-animation", action="store_true", help="ne pas produire le GIF animé")
    p.add_argument("--quiet", action="store_true", help="n'affiche que le résumé")
    return p


def _save_state(sim, out):
    """Sauvegarde l'état complet d'une simulation suspendue (reprise avec --continuer)."""
    p = os.path.join(out, "etat.pkl")
    if not sim._paused:
        if os.path.exists(p):
            os.remove(p)
        return None
    log = sim.log
    sim.log = None
    sim.chron.log = None
    try:
        # écriture dans un fichier temporaire puis renommage atomique : un arrêt brutal de la machine pendant
        # l'écriture laisse intact l'état sauvegardé précédent
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(sim, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)
    finally:
        sim.log = log
        sim.chron.log = log
    return p


def _print_summary(res, page, t0, state):
    print("\n" + "=" * 72)
    print(f"Planète {res.planet_name} — {res.fate}")
    for k, v in res.summary.items():
        if k in ("destin", "étoile"):
            continue
        print(f"  {k:48s} {v}")
    print(f"\nRapport : {os.path.abspath(page)}   ({time.time()-t0:.0f} s au total)")
    if state:
        print(f"État sauvegardé : {os.path.abspath(state)}")
        print(f"Pour continuer : python -m simulateur --continuer {os.path.dirname(state)}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    from .report import write_report

    t0 = time.time()
    if args.continuer:
        p = os.path.join(args.continuer, "etat.pkl")
        if not os.path.exists(p):
            print(f"Aucune simulation suspendue dans {args.continuer} (fichier etat.pkl absent).", file=sys.stderr)
            return 2
        with open(p, "rb") as f:
            sim = pickle.load(f)
        if not args.quiet:
            sim.log = print
            sim.chron.log = print
        sim.cfg.max_minutes = args.duree_max
        sim.cfg.max_steps = args.pas_max
        if args.max_time is not None:
            sim.cfg.max_time_myr = args.max_time
        res = sim.run()
        out = args.continuer
    else:
        over = dict(seed=args.seed, star_mass=args.star_mass, orbit_au=args.orbit, max_time_myr=args.max_time,
                    water_mass_fraction=args.water, obliquity_deg=args.obliquity, n_embryos=args.embryos,
                    moon_mass_ratio=args.moon, day_length_h=args.day, final_orbit_au=args.final_orbit,
                    eccentricity=args.eccentricity,
                    verbose=not args.quiet, max_minutes=args.duree_max, max_steps=args.pas_max)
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
    from .film import save_film
    film = save_film(res, out)
    if film:
        print(f"Images du film : {film}  (rendu : python -m simulateur.film {out})")
    _print_summary(res, page, t0, _save_state(sim, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

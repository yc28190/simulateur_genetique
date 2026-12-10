"""Mesure du temps de calcul d'une vraie planète (préréglage ``complet``), à partir de sa chronique horodatée.

Lancer (la chronique est écrite ligne par ligne, chaque ligne précédée de l'heure en secondes) :

    python -m outils.cout_complet lancer --seed 1 --minutes 600 --out sorties/cout_s1
    python -m outils.cout_complet lancer --continuer sorties/cout_s1 --minutes 600      # reprise

Analyser (on peut analyser pendant que le calcul tourne) :

    python -m outils.cout_complet analyser sorties/cout_s1/chronique_horodatee.txt

L'analyse donne le temps de calcul par tranche de temps simulé, sépare le temps passé dans les épisodes
(pas d'un jour à dix ans, après un impact ou une innovation) du reste, et extrapole la durée d'une planète
entière (environ 12 Ga pour une étoile comme le Soleil) à partir du rythme des derniers Ma mesurés.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

LINE = re.compile(r"(\d+(?:\.\d+)?) (?:\[\s*(\d+) Ma\]|\s*…\s+(\d+) Ma)\s*(.*)")


def launch(a):
    out = a.continuer or a.out
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", "simulateur", "--no-animation", "--duree-max", str(a.minutes)]
    cmd += ["--continuer", a.continuer] if a.continuer else ["--seed", str(a.seed), "--preset", "complet", "--out", out]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log = os.path.join(out, "chronique_horodatee.txt")
    with open(log, "a") as f, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                               env=env) as p:
        for line in p.stdout:
            f.write(f"{time.time():.0f} {line}")
            f.flush()
    print(f"chronique : {log}")


def parse(path):
    pts, episodes = [], []
    start = None
    for line in open(path, encoding="utf-8"):
        m = LINE.match(line.rstrip("\n"))
        if not m:
            continue
        ts, ma, msg = float(m[1]), int(m[2] or m[3]), m[4]
        pts.append((ts, ma))
        if "Le temps ralentit" in msg:
            start = (ts, ma)
        elif "Fin de l'épisode" in msg and start:
            episodes.append((start[0], ts, ma))
            start = None
    return pts, episodes


def analyse(a):
    pts, eps = parse(a.chronique)
    if len(pts) < 2:
        print("Pas assez de lignées horodatées.")
        return
    t0 = pts[0][0]
    total = pts[-1][0] - t0
    in_ep = sum(e[1] - e[0] for e in eps)
    print(f"{pts[-1][1]} Ma simulés en {total / 3600:.2f} h de calcul ; {len(eps)} épisodes, "
          f"{in_ep / 3600:.2f} h dans les épisodes")
    step = a.tranche
    lo = pts[0][1] // step * step
    print(f"\n| tranche (Ma) | calcul (s) | s par Ma |\n|---|---|---|")
    while lo < pts[-1][1]:
        hi = lo + step
        seg = [p for p in pts if lo <= p[1] < hi]
        if len(seg) > 1:
            dt = seg[-1][0] - seg[0][0]
            dm = max(seg[-1][1] - seg[0][1], 1)
            print(f"| {lo}–{hi} | {dt:.0f} | {dt / dm:.1f} |")
        lo = hi
    # extrapolation : rythme moyen sur le dernier quart du temps simulé
    ma_end = pts[-1][1]
    tail = [p for p in pts if p[1] >= ma_end - max((ma_end - pts[0][1]) // 4, 1)]
    if len(tail) > 1:
        rate = (tail[-1][0] - tail[0][0]) / max(tail[-1][1] - tail[0][1], 1)
        rest = max(a.duree_vie - ma_end, 0) * rate
        print(f"\nrythme récent : {rate:.1f} s par Ma ; à ce rythme, il resterait {rest / 3600:.1f} h jusqu'à "
              f"{a.duree_vie / 1000:.0f} Ga (le rythme baisse quand les impacts et les épisodes se raréfient)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("lancer")
    l.add_argument("--seed", type=int, default=1)
    l.add_argument("--minutes", type=float, default=120.0)
    l.add_argument("--out", default="sorties/cout")
    l.add_argument("--continuer", default=None, help="dossier d'une simulation suspendue")
    an = sub.add_parser("analyser")
    an.add_argument("chronique")
    an.add_argument("--tranche", type=int, default=50, help="largeur des tranches (Ma)")
    an.add_argument("--duree-vie", type=float, default=12000.0, help="durée totale visée (Ma)")
    a = p.parse_args()
    launch(a) if a.cmd == "lancer" else analyse(a)


if __name__ == "__main__":
    main()

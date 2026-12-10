"""Coût d'un pas stable de la biosphère seule, avec les réglages du préréglage ``complet`` (48 × 96, 300 lignées).

    python -m outils.banc_cout --graine 2 --pas 200

Comparer deux versions du code : extraire l'ancienne dans un autre dossier (``git worktree add ../base
c4bbe01``), puis lancer le banc dans chacun des deux dossiers, en même temps, pour qu'ils subissent la même
charge de la machine :

    (cd ../base && python -m outils.banc_cout --graine 2) & python -m outils.banc_cout --graine 2

(l'ancienne version n'a pas ce dossier ``outils`` : y copier ``outils/`` d'abord). La graine 1 voit ses
fondatrices mourir dans les premiers jours : prendre la graine 2.

Mesure de décembre 2026 (4 calculs simultanés sur 4 cœurs à 2,3 GHz) : médiane des pas 101 à 200, 5,8 s avant
les cols (c4bbe01) et 9,0 s après (edb5d98) ; 1148 s et 2091 s pour 200 pas.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from outils.monde_test import make_world


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graine", type=int, default=2)
    p.add_argument("--pas", type=int, default=200)
    p.add_argument("--json", default=None, help="fichier où écrire la durée de chaque pas")
    a = p.parse_args()
    w = make_world(a.graine, "complet")
    print(f"souches après la phase en temps réel : {w.bio.B.shape[0]}", flush=True)
    dts, ns = [], []
    t = w.t
    for k in range(1, a.pas + 1):
        t0 = time.time()
        w.bio.step_stable(t, w.dt, w.env, w.area)
        t += w.dt
        dts.append(time.time() - t0)
        ns.append(int(w.bio.B.shape[0]))
        if k % 20 == 0:
            print(f"pas {k} : {np.mean(dts[-20:]):.2f} s/pas, {ns[-1]} souches", flush=True)
        if not w.bio.alive:
            print("extinction")
            break
    d = np.array(dts)
    half = d[len(d) // 2:] if len(d) > 1 else d
    print(f"total {d.sum():.0f} s ; médiane de la seconde moitié {np.median(half):.2f} s/pas")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"graine": a.graine, "dt": dts, "souches": ns}, f)


if __name__ == "__main__":
    main()

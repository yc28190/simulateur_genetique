"""Essai de franchissement des cols sur une planète (graine) dans le monde d'essai à environnement fixe.

    python -m outils.essai_cols --graine 5 --mode B --pas 500 --sortie sorties/essais

Écrit ``{mode}{graine}.json`` (transitions, sortes de lignées, cols franchis, suivi périodique) et, avec
``--etat``, ``{mode}{graine}.pkl`` : la biosphère finale, le génome de chaque lignée et les parts de biomasse
de chaque lignée tous les 5 pas (de quoi retracer une lignée avec ``python -m outils.lignee``).

Le suivi, tous les 10 pas, porte sur les souches de plus de 0,5 % de la biomasse : activité maximale de la
photosynthèse oxygénique, de l'adhésine, nombre de cellules, nombre d'organes, souches à organes, et
développement effectif maximal d'un organe.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np

from outils.monde_test import make_world, oxygenate, unhook

OXYGEN_STEP = 150            # mode B : l'oxygène est imposé après 150 pas (300 Ma avec des pas de 2 Ma)


def follow(bio) -> tuple:
    """Mesures de suivi sur les souches de plus de 0,5 % de la biomasse."""
    ph = bio.phenotypes()
    tot = bio.B.sum(1)
    sg = tot > 0.005 * tot.sum()
    nm = ph["n_modules"][sg]
    dmax = 0.0
    if nm.max() > 0:
        mo = bio.morph(ph)
        has = np.arange(ph["modules"].shape[1])[None, :] < ph["n_modules"][:, None]
        dmax = float(np.where(has, mo["d_eff"], 0.0)[sg].max())
    bc = bio.biochem
    return (round(float(ph["react"][sg, bc.oxygenic].max()), 3), round(float(ph["comp"][sg, bc.adhesion].max()), 3),
            int(ph["n_cells"][sg].max()), int(nm.max()), int((nm > 0).sum()), round(dmax, 3))


def run(seed: int, mode: str, steps: int, out_dir: str, size: str = "essai", keep_state: bool = False) -> dict:
    w = make_world(seed, size)
    bio, env, area = w.bio, w.env, w.area
    t, dt = w.t, w.dt
    t0 = time.time()
    log, track, shares = [], [], []
    for k in range(1, steps + 1):
        if mode == "B" and k == OXYGEN_STEP:
            oxygenate(env)
            log.append((round(t / 1e6), "oxygénation imposée"))
        rep = bio.step_stable(t, dt, env, area)
        t += dt
        for c, msg in rep.events:
            if c == "évolution":
                log.append((round(t / 1e6), msg[:200]))
        if not bio.alive:
            log.append((round(t / 1e6), "extinction"))
            break
        if keep_state and k % 5 == 0:
            tot = bio.B.sum(1)
            sh = tot / max(float(tot.sum()), 1e-300)
            shares.append((t, {int(lid): float(s) for lid, s in zip(bio.strain_lineage, sh) if s > 1e-7}))
        if k % 10 == 0:
            track.append((round(t / 1e6),) + follow(bio))
    ph = bio.phenotypes()
    tot = bio.B.sum(1)
    kinds = {}
    for kd in bio.lineages.kind:
        kinds[kd] = kinds.get(kd, 0) + 1
    alive = len(tot) > 0
    best = int(np.argmax(np.where(tot > 0.005 * tot.sum(), ph["mass"], -1))) if alive else 0
    res = {
        "graine": seed, "mode": mode, "taille": size, "pas": steps, "secondes": round(time.time() - t0),
        "transitions_Ma": {k: round(v / 1e6, 1) for k, v in bio.transitions.items()},
        "sortes_de_lignees": kinds,
        "cols_franchis": sum(1 for tx in bio.lineages.text if "col franchi" in tx),
        "lignees": len(bio.lineages),
        "masse_max_kg": float(ph["mass"][best]) if alive else 0.0,
        "cellules_max": float(ph["n_cells"][best]) if alive else 0.0,
        "corps": bio.describe_body(ph, best) if alive else "",
        "genes_silencieux": int(ph["n_silent"].sum()) if alive else 0,
        "suivi_colonnes": ["Ma", "photosynthèse oxygénique", "adhésine", "cellules", "organes par souche",
                           "souches à organes", "développement d'organe"],
        "suivi": track,
        "journal": log,
        "cols_textes": [tx[:200] for tx in bio.lineages.text if "col franchi" in tx][-20:],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{mode}{seed}.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    if keep_state:
        rec = bio._rec
        unhook(bio)
        with open(os.path.join(out_dir, f"{mode}{seed}.pkl"), "wb") as f:
            pickle.dump({"bio": bio, "genomes": rec, "shares": shares, "mode": mode, "seed": seed, "size": size}, f)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graine", type=int, required=True, help="graine de la planète (sa biochimie, son hasard)")
    p.add_argument("--mode", choices=["A", "B"], default="A", help="A : sans oxygène ; B : oxygène imposé")
    p.add_argument("--pas", type=int, default=500, help="pas stables (2 Ma chacun en taille essai)")
    p.add_argument("--taille", choices=["essai", "complet"], default="essai")
    p.add_argument("--sortie", default="sorties/essais", help="dossier des résultats")
    p.add_argument("--etat", action="store_true", help="sauvegarde aussi l'état et les génomes (pour outils.lignee)")
    a = p.parse_args()
    res = run(a.graine, a.mode, a.pas, a.sortie, a.taille, a.etat)
    print(f"fini : {a.mode}{a.graine}, {res['secondes']} s, {res['cols_franchis']} cols franchis, "
          f"{len(res['transitions_Ma'])} transitions")


if __name__ == "__main__":
    main()

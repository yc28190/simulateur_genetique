"""Avantage sélectif des organes pour les lignées d'une planète d'essai (état sauvegardé).

    python -m outils.diag_organes sorties/essais/B5.pkl
    python -m outils.diag_organes sorties/essais/B5.pkl --souche 1 --organe bouche     # carte dév. × taille

Pour les souches pluricellulaires et prédatrices les plus répandues (ou une souche choisie), on calcule
l'avantage s = g_mutant / g_parent − 1 qu'aurait chaque type d'organe ajouté au génome, pour plusieurs
développements, tailles et places, dans les régions où vit la souche (mêmes formules que la simulation).
Cela dit si un organe est un col (il faut plusieurs mutations avant qu'il serve) ou un simple pas avantageux
que seule la rareté de la lignée retarde.

Résultat de décembre 2026 (planètes B4 et B5 à 1 Ga) : pour un prédateur de 23 à 42 cellules, une bouche
d'une demi-longueur de corps est avantageuse même sans développement (s ≈ +3 à +10 %) ; un œil, une
carapace ou une lame coûtent toujours ; pour les unicellulaires dominants, tout organe coûte.
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np

from outils.essai_cols import OXYGEN_STEP
from outils.monde_test import SIZES, make_env, oxygenate
from simulateur import genetics as gen
from simulateur.morphology import (MOD_ANGLE, MOD_DEV, MOD_FIELDS, MOD_FLAGS, MOD_POS, MOD_POWER, MOD_SIZE,
                                   MOD_TYPE)
from simulateur.mutations import GState, Move

ORGANS = ["œil", "appendice", "bouche", "carapace", "branchies", "lame"]


def load_state(path):
    with open(path, "rb") as f:
        st = pickle.load(f)
    if isinstance(st, dict):
        return st["bio"], st.get("mode", "A"), st.get("size", "essai")
    return st, ("B" if "B" in path.split("/")[-1] else "A"), "essai"   # ancien format : la biosphère seule


def context(bio, mode, size, oxic=None):
    p = SIZES[size]
    env = make_env(bio.grid, p["n_land"], p["n_vents"])
    if (mode == "B") if oxic is None else oxic:
        oxygenate(env)
    area = bio.grid.weights.ravel() * 4 * np.pi * 6.371e6 ** 2
    ctx = bio._context(env)
    ph = bio.phenotypes()
    bio._eff = bio._efficiency(ph, ctx)
    hv = bio._equilibrate(ctx, env, n=2)
    gbar = hv["B_next"].astype(np.float64).sum(axis=0) / np.maximum(hv["B_prev"].astype(np.float64).sum(axis=0),
                                                                     1e-300)
    return env, area, ctx, hv, gbar


def organ_moves(g0, st0, t_org, devs, sizes, positions):
    out = []
    for dev in devs:
        for size in sizes:
            for pos in positions:
                row = np.zeros(MOD_FIELDS, dtype=np.uint16)
                row[MOD_TYPE] = t_org
                row[MOD_POS] = gen.gray_encode(pos)
                row[MOD_ANGLE] = gen.gray_encode(0.25)
                row[MOD_SIZE] = gen.gray_encode(size)
                row[MOD_DEV] = gen.gray_encode(dev)
                row[MOD_POWER] = gen.gray_encode(0.3)
                row[MOD_FLAGS] = 0
                mk = ("mod_birth", None, row)
                g1 = gen.apply_mutation(g0, mk)
                out.append(((dev, size, pos), Move(mk, 1.0, ("module", 0), g1.traits, st0.comp, g0.n_expressed,
                                                   g0.n_silent, g1.modules)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etat")
    p.add_argument("--souche", type=int, default=None, help="indice de la souche (défaut : choix automatique)")
    p.add_argument("--organe", choices=ORGANS, default=None, help="avec --souche : carte développement × taille")
    a = p.parse_args()
    bio, mode, size = load_state(a.etat)
    env, area, ctx, hv, gbar = context(bio, mode, size)
    ph = bio.phenotypes()
    N = bio.individuals(area)
    tot = bio.B.sum(1)
    sig = np.flatnonzero(tot > 1e-4 * tot.sum())
    multi_pred = (ph["phago"][sig] > 0.3) & (ph["n_cells"][sig] >= 16)
    print(f"{len(tot)} souches, {sig.size} au-dessus de 10⁻⁴ de la biomasse, dont "
          f"{int((ph['n_cells'][sig] >= 16).sum())} pluricellulaires, {int((ph['phago'][sig] > 0.3).sum())} "
          f"prédatrices, {int(multi_pred.sum())} prédatrices pluricellulaires")
    if a.souche is not None:
        order = [a.souche]
    else:
        score = ph["n_cells"][sig] * (1 + 10 * (ph["phago"][sig] > 0.3))
        order = list(sig[np.argsort(-score)][:4])
    bc = bio.biochem
    for s_i in order:
        g0 = bio.genomes[s_i]
        st0 = GState.of(g0, bc)
        cc = np.array([int(c) for c in np.argsort(-N[s_i])[:3]])
        print(f"\n== souche {s_i} : {ph['n_cells'][s_i]:.0f} cellules, {ph['mass'][s_i]:.1e} kg, "
              f"phagocytose {ph['phago'][s_i]:.2f}, photorécepteur {ph['comp'][s_i, bc.photoreceptor]:.3f}, "
              f"organes {int(ph['n_modules'][s_i])}, part {tot[s_i] / tot.sum():.2e}")
        if a.organe is not None:
            t_org = ORGANS.index(a.organe)
            devs = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
            sizes = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7]
            mv = organ_moves(g0, st0, t_org, devs, sizes, [0.0])
            s = bio._fitness(bio._moves_arrays([m for _, m in mv]), cc, ctx, hv, gbar, s_i)[:, 0]
            print(f"   {a.organe} à l'avant : avantage s (lignes : développement ; colonnes : taille {sizes})")
            for r, dev in enumerate(devs):
                print(f"   dév. {dev:4.2f} : " + " ".join(f"{x: .1e}" for x in s[r * len(sizes):(r + 1) * len(sizes)]))
            continue
        for t_org, name in enumerate(ORGANS):
            mv = organ_moves(g0, st0, t_org, (0.0, 0.3, 0.6, 0.9), (0.1, 0.3, 0.6), (0.0, 0.5))
            s = bio._fitness(bio._moves_arrays([m for _, m in mv]), cc, ctx, hv, gbar, s_i)[:, 0]
            k = int(np.argmax(s))
            dev, size_, pos = mv[k][0]
            print(f"   {name:10s} meilleur s = {s[k]: .2e} (développement {dev}, taille {size_}, place {pos}) ; "
                  f"médiane {np.median(s): .2e}")


if __name__ == "__main__":
    main()

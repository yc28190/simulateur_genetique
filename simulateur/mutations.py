"""Mutations possibles d'un génome, et leurs taux par génération.

Pour évaluer rapidement des milliers de mutants, on garde pour un génome sa table d'activité : l'activité de
chacun de ses gènes (exprimés ou silencieux) pour chaque composant. Les capacités d'un mutant se déduisent
de celles du parent en ne recalculant que le gène touché.

Sortes de mutations (μ_b : taux par bit et par génération ; μ : taux par génome) :

* **traits** : chaque bit fort d'un trait quantitatif (μ_b par bit) ;
* **gènes exprimés** : perte (μ × P_DEL / n) ; duplication (μ × P_DUP / n) ; mise sous silence, par une
  mutation de son promoteur (μ_b × PROMOTER_BITS) ; et, pour chaque composant à portée de son activité
  principale ou secondaire, un bit corrigé vers la cible (μ_b × d, d bits faux) ;
* **gènes silencieux** : perte ; réexpression (μ_b × ACTIVATION_BITS) ; leur séquence dérive librement
  (voir ``Biosphere._silent_drift``) ;
* **nouveaux gènes** : transfert horizontal depuis une voisine ; naissance à partir d'ADN non codant, soit
  une séquence quelconque (presque toujours sans fonction), soit, très rarement, une séquence qui tombe
  dans le rayon d'activité d'une cible (probabilité 10⁻²⁷ à 10⁻²¹) ;
* **organes** : chaque champ, la symétrie, la répétition, perte, duplication, naissance (voir morphology).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import genetics as gen
from .morphology import (MAX_MODULES, MOD_ANGLE, MOD_DEV, MOD_FIELDS, MOD_FLAGS, MOD_POS, MOD_POWER, MOD_SIZE,
                         MOD_TYPE, N_ORGAN_TYPES, QUANT_FIELDS)

P_DUP = 0.05                # part des mutations qui dupliquent un gène
P_DEL = 0.03                # part des mutations qui suppriment un gène
P_HGT = 0.03                # part des mutations qui sont des transferts horizontaux de gènes
P_BIRTH = 0.01              # part des mutations qui créent un gène à partir d'ADN non codant
PROMOTER_BITS = 20          # sites dont la mutation éteint un gène (promoteur, codon de départ)
ACTIVATION_BITS = 2         # sites précis dont la mutation rallume un gène silencieux
TRAIT_LOW_BITS = 4          # bits de poids faible des traits non évalués (effet négligeable)
MODULE_LOW_BITS = 8         # idem pour les champs des organes
ORGAN_DRAFTS = 3            # ébauches d'organe évaluées par type
P_ORGAN_BIRTH = 0.002       # part des mutations qui font naître un organe


@dataclass
class Move:
    make: tuple             # description de la mutation (voir genetics.apply_mutation)
    rate: float             # taux par génération et par individu
    obj: tuple              # élément touché ou créé : ("trait", i), ("gene", i), ("module", k)
    traits: np.ndarray
    comp: np.ndarray
    n_expr: int
    n_sil: int
    mods: np.ndarray


class GState:
    """Génome et table d'activité de ses gènes."""

    def __init__(self, genome: gen.Genome, act: np.ndarray, bc):
        self.genome = genome
        self.act = act                                      # (n, K)
        self.bc = bc
        ex = ~genome.mask()
        self.comp = act[ex].max(axis=0) if ex.any() else np.zeros(bc.n_components, np.float32)

    @classmethod
    def of(cls, genome, bc):
        act = bc.gene_activity(genome.genes) if genome.n_genes else np.zeros((0, bc.n_components), np.float32)
        return cls(genome, act, bc)

    def comp_without(self, i):
        g = self.genome
        keep = ~g.mask()
        keep[i] = False
        return self.act[keep].max(axis=0) if keep.any() else np.zeros(self.bc.n_components, np.float32)

    def child(self, make) -> "GState":
        """État après une mutation, en ne recalculant que le gène touché."""
        g1 = gen.apply_mutation(self.genome, make)
        kind = make[0]
        bc = self.bc
        if kind in ("del",):
            act = np.delete(self.act, make[1], axis=0)
        elif kind == "mod":
            act = self.act.copy()
            act[make[1]] = bc.gene_activity(np.asarray(make[2]).reshape(1, -1))[0]
        elif kind == "add":
            act = np.vstack([self.act, bc.gene_activity(np.asarray(make[1]).reshape(1, -1))])
        elif kind == "dupgene":
            act = np.vstack([self.act, self.act[make[1]][None, :]])
        elif kind == "drift":
            act = bc.gene_activity(g1.genes) if g1.n_genes else self.act
        elif kind == "pair":
            return self.child(make[1]).child(make[2])
        else:                                               # traits, silence, réveil, organes
            act = self.act
        return GState(g1, act, bc)


def enumerate_moves(st: GState, mu_g: float, rng, donors=(), births=True, focus=None, keep=1.0) -> list:
    """Mutations évaluées pour un génome, avec leur taux par génération.

    ``focus`` et ``keep`` servent au franchissement des cols : toutes les mutations de l'élément ``focus``
    sont gardées ; les autres le sont avec la probabilité ``keep``, et leur taux est alors divisé par ``keep``
    (échantillonnage sans biais). Le tirage a lieu avant de construire chaque mutant, ce qui le rend peu coûteux.
    """
    g = st.genome
    bc = st.bc
    n = g.n_genes
    n_expr = g.n_expressed
    n_sil = g.n_silent
    sil = g.mask()
    km = g.n_modules
    total_bits = gen.N_TRAITS * gen.LOCUS_BITS + n * gen.GENE_BITS + km * MOD_FIELDS * gen.LOCUS_BITS
    mu_b = mu_g / total_bits
    comp = st.comp
    mods = g.modules
    out = []
    full = keep >= 1.0

    def want(obj):
        if full or obj == focus:
            return 1.0
        return 1.0 / keep if rng.random() < keep else 0.0

    def add(w, make, rate, obj, traits=None, cmp=None, ne=None, ns=None, md=None):
        if rate > 0 and w > 0:
            out.append(Move(make, rate * w, obj, g.traits if traits is None else traits, comp if cmp is None else cmp,
                            n_expr if ne is None else ne, n_sil if ns is None else ns, mods if md is None else md))

    # traits : (locus, bit) ; en mode échantillonné, on tire directement les mutations gardées
    pairs = [(locus, bit) for locus in range(gen.N_TRAITS) for bit in range(TRAIT_LOW_BITS, gen.LOCUS_BITS)]
    if full:
        chosen = [(lb, 1.0) for lb in pairs]
    else:
        foc = [lb for lb in pairs if ("trait", lb[0]) == focus]
        rest = [lb for lb in pairs if ("trait", lb[0]) != focus]
        m = int(rng.binomial(len(rest), keep)) if rest else 0
        chosen = [(lb, 1.0) for lb in foc] + [(rest[q], 1.0 / keep) for q in rng.choice(len(rest), m, replace=False)]
    if chosen:
        base = np.repeat(g.traits[None, :], len(chosen), axis=0)
        for q, ((locus, bit), _w) in enumerate(chosen):
            base[q, locus] ^= np.uint16(1 << bit)
        for q, ((locus, bit), w) in enumerate(chosen):
            add(w, ("traits", base[q]), mu_b, ("trait", locus), traits=base[q])
    if n:
        D = bc.gene_distances(g.genes)
        r = bc.radius
        reach = (D > 0) & (D <= r[None, :] + _tail_range())
        for i in range(n):
            obj = ("gene", i)
            if sil[i]:
                w = want(obj)
                add(w, ("del", i), mu_g * P_DEL / n, obj, ns=n_sil - 1)
                w = want(obj)
                add(w, ("activate", i), mu_b * ACTIVATION_BITS, obj, cmp=np.maximum(comp, st.act[i]),
                    ne=n_expr + 1, ns=n_sil - 1)
                continue
            loo = None
            for kind_g in ("del", "silence", "dupgene"):
                w = want(obj)
                if not w:
                    continue
                if loo is None:
                    loo = st.comp_without(i)
                if kind_g == "del":
                    add(w, ("del", i), mu_g * P_DEL / n, obj, cmp=loo, ne=n_expr - 1)
                elif kind_g == "silence":
                    add(w, ("silence", i), mu_b * PROMOTER_BITS, obj, cmp=loo, ne=n_expr - 1, ns=n_sil + 1)
                else:
                    add(w, ("dupgene", i), mu_g * P_DUP / n, ("gene", n), ne=n_expr + 1)
            for c in np.flatnonzero(reach[i]):
                w = want(obj)
                if not w:
                    continue
                if loo is None:
                    loo = st.comp_without(i)
                newg = bc.toward(g.genes[i], int(c), 1, rng)
                a_new = bc.gene_activity(newg.reshape(1, -1))[0]
                add(w, ("mod", i, newg, int(c), "climb"), mu_b * float(D[i, c]), obj, cmp=np.maximum(loo, a_new))
    # nouveaux gènes : transfert horizontal, naissance
    new_obj = ("gene", n)
    for name, gene, share in donors:
        w = want(new_obj)
        if w:
            a = bc.gene_activity(gene.reshape(1, -1))[0]
            add(w, ("add", gene.copy(), "hgt", name), mu_g * P_HGT * share, new_obj, cmp=np.maximum(comp, a),
                ne=n_expr + 1)
    if births:
        w = want(new_obj)
        if w:
            rnd = rng.integers(0, 2 ** 63, size=2, dtype=np.uint64)
            a = bc.gene_activity(rnd.reshape(1, -1))[0]
            add(w, ("add", rnd, "birth", None), mu_g * P_BIRTH, new_obj, cmp=np.maximum(comp, a), ne=n_expr + 1)
        for c in range(bc.n_components):
            w = want(new_obj)
            if w:
                newg = bc.at_edge(c, rng)
                a = bc.gene_activity(newg.reshape(1, -1))[0]
                add(w, ("add", newg, "birth", c), mu_g * P_BIRTH * bc.hit_probability(c), new_obj,
                    cmp=np.maximum(comp, a), ne=n_expr + 1)
    # organes
    fb = [(f, bit) for f in QUANT_FIELDS for bit in range(MODULE_LOW_BITS, gen.LOCUS_BITS)]
    for k in range(km):
        obj = ("module", k)
        if full or obj == focus:
            sel = [(x, 1.0) for x in fb]
        else:
            m = int(rng.binomial(len(fb), keep))
            sel = [(fb[q], 1.0 / keep) for q in rng.choice(len(fb), m, replace=False)]
        for (f, bit), w in sel:
            row = mods[k].copy()
            row[f] ^= np.uint16(1 << bit)
            add(w, ("module", k, row), mu_b, obj, md=_with_row(mods, k, row))
        w = want(obj)
        if w:
            row = mods[k].copy()
            row[MOD_FLAGS] ^= np.uint16(1)
            add(w, ("module", k, row), mu_b, obj, md=_with_row(mods, k, row))
        rep = (int(mods[k][MOD_FLAGS]) >> 1) & 7
        for r2 in (rep - 1, rep + 1):
            w = want(obj)
            if w and 0 <= r2 <= 7:
                row = mods[k].copy()
                row[MOD_FLAGS] = np.uint16((int(row[MOD_FLAGS]) & 1) | (r2 << 1))
                add(w, ("module", k, row), mu_b * 3, obj, md=_with_row(mods, k, row))
        w = want(obj)
        add(w, ("mod_del", k), mu_g * P_DEL / km, obj, md=np.delete(mods, k, axis=0) if w else mods)
        if km < MAX_MODULES:
            w = want(("module", km))
            add(w, ("mod_dup", k, mods[k].copy()), mu_g * P_DUP / km, ("module", km),
                md=np.vstack([mods, mods[k][None, :]]) if w else mods)
    if births and km < MAX_MODULES:
        for t_org in range(N_ORGAN_TYPES):
            for _ in range(ORGAN_DRAFTS):
                w = want(("module", km))
                if not w:
                    continue
                row = np.zeros(MOD_FIELDS, dtype=np.uint16)
                row[MOD_TYPE] = t_org
                row[MOD_POS] = gen.gray_encode(rng.uniform())
                row[MOD_ANGLE] = gen.gray_encode(rng.uniform())
                row[MOD_SIZE] = gen.gray_encode(rng.uniform(0.1, 0.85))
                row[MOD_DEV] = gen.gray_encode(rng.uniform(0.0, 0.3))
                row[MOD_POWER] = gen.gray_encode(rng.uniform(0.0, 0.6))
                row[MOD_FLAGS] = np.uint16(rng.integers(0, 2))
                add(w, ("mod_birth", None, row), mu_g * P_ORGAN_BIRTH / ORGAN_DRAFTS, ("module", km),
                    md=np.vstack([mods, row[None, :]]))
    return out


def count_moves(st: GState) -> int:
    """Nombre approximatif de mutations de ``enumerate_moves`` (pour régler l'échantillonnage)."""
    g = st.genome
    n, km = g.n_genes, g.n_modules
    reach = 0
    if n:
        D = st.bc.gene_distances(g.genes)
        reach = int(((D > 0) & (D <= st.bc.radius[None, :] + _tail_range())).sum())
    return (gen.N_TRAITS * (gen.LOCUS_BITS - TRAIT_LOW_BITS) + 3 * n + reach + 1 + st.bc.n_components
            + km * (len(QUANT_FIELDS) * (gen.LOCUS_BITS - MODULE_LOW_BITS) + 5) + N_ORGAN_TYPES * ORGAN_DRAFTS)


def _with_row(mods, k, row):
    m2 = mods.copy()
    m2[k] = row
    return m2


def _tail_range():
    from .biochem import TAIL_RANGE
    return TAIL_RANGE

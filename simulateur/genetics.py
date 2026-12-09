"""Génétique : génomes, carte génotype → phénotype.

Un génome a deux parties :

* **des traits quantitatifs** : 12 loci de 16 bits (optimum et largeur thermiques, assimilation de matière
  organique, tolérance à l'O2, résistance à la dessiccation, protection UV, taille des cellules, dispersion,
  taux de mutation, efficacité nutritive, programme de colonie, système de transport interne). Valeur décodée en code de Gray / 65535 → [0, 1] : un bit muté produit
  un petit ou un grand effet, comme une vraie mutation ;
* **des gènes d'enzymes**, en nombre variable : chacun est une séquence de 128 bits. Ce qu'un gène sait
  faire dépend de la biochimie propre à la planète (``biochem.Biochemistry``) : chaque composant
  enzymatique (transporteur d'électrons, réductase, photosystème, fixation du carbone…) correspond à une
  séquence cible ; un gène n'a d'activité que s'il est à moins de quelques bits de cette cible. Dans un
  espace de 2⁶⁴ séquences, une fonction nouvelle est une cible minuscule : la trouver demande des gènes
  dérive, des duplications, des transferts de gènes ; puis la sélection affine l'enzyme. Avec 128 bits et
  un rayon d'activité de 8 à 14 bits, une séquence au hasard a entre 10⁻²⁶ et 10⁻²⁰ chances d'être active,
  l'ordre de grandeur mesuré pour les protéines (une protéine au hasard sur 10¹¹ fixe l'ATP ; une enzyme
  complexe est bien plus rare).

Le génome peut grandir (duplications, transferts horizontaux) ou rétrécir (délétions) ; chaque gène
coûte un peu d'énergie à copier.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LOCUS_BITS = 16
GENE_BITS = 128
GENE_WORDS = 2                  # un gène = deux mots de 64 bits

# loci des traits quantitatifs
(T_OPT, T_WIDTH, HETERO, O2_TOL, DESICC, UV_PROT, CELL_SIZE, DISPERSAL, MUTRATE, NUTRIENT,
 COLONY, VASCULAR, ELONG, FLAT, NERVE) = range(15)
SIZE = CELL_SIZE                # ancien nom
N_TRAITS = 15
TRAIT_NAMES = ["T_opt", "largeur_T", "assimilation", "tolérance_O2", "résistance_dessiccation",
               "protection_UV", "taille_cellule", "dispersion", "taux_mutation", "efficacité_nutriments",
               "programme_colonie", "transport_interne", "allongement", "aplatissement", "système_nerveux"]

# organisation du corps
CELL_RADIUS_MIN = 0.5e-6        # rayon d'une petite cellule [m] (bactérie)
CELL_RADIUS_DECADES = 1.7       # le gène de taille des cellules couvre 0,5 à 25 µm
MAX_DOUBLINGS = 48              # divisions au plus avant que les cellules d'un organisme ne se séparent
LOOSE_CLUSTER = 0.15            # part de ces divisions possible sans adhésine (grappes de cellules mal séparées)
TISSUE_DENSITY = 1000.0         # kg/m³

POPCOUNT16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def _gray_decode_table():
    n = np.arange(1 << 16, dtype=np.uint32)
    out = n.copy()
    shift = n >> 1
    while shift.any():
        out ^= shift
        shift >>= 1
    return (out.astype(np.float64) / 65535.0).astype(np.float32)


GRAY = _gray_decode_table()


def gray_encode(value01: float) -> int:
    v = int(round(np.clip(value01, 0.0, 1.0) * 65535))
    return v ^ (v >> 1)


def popcount64(x) -> np.ndarray:
    return np.bitwise_count(np.asarray(x, dtype=np.uint64)).astype(np.int64)


def gene_to_int(g) -> int:
    """Gène (2 mots de 64 bits) → entier de 128 bits."""
    return (int(g[0]) << 64) | int(g[1])


def int_to_gene(x: int) -> np.ndarray:
    return np.array([(x >> 64) & ((1 << 64) - 1), x & ((1 << 64) - 1)], dtype=np.uint64)


def gene_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances de Hamming entre gènes : a (n, 2) contre b (m, 2) → (n, m)."""
    return popcount64(a[:, None, 0] ^ b[None, :, 0]) + popcount64(a[:, None, 1] ^ b[None, :, 1])


def _no_modules():
    from .morphology import MOD_FIELDS
    return np.zeros((0, MOD_FIELDS), dtype=np.uint16)


@dataclass
class Genome:
    traits: np.ndarray          # (N_TRAITS,) uint16
    genes: np.ndarray           # (n, 2) uint64 : n gènes de 128 bits, n variable
    modules: np.ndarray = field(default_factory=_no_modules)   # (k, 7) uint16 : gènes d'organes

    def copy(self) -> "Genome":
        return Genome(self.traits.copy(), self.genes.copy(), self.modules.copy())

    def key(self) -> bytes:
        """Identité du génotype (l'ordre des gènes et des organes n'importe pas)."""
        g = self.genes.reshape(-1, GENE_WORDS)
        order = np.lexsort((g[:, 1], g[:, 0])) if len(g) else np.arange(0)
        m = self.modules
        mo = np.lexsort(m.T[::-1]) if len(m) else np.arange(0)
        return self.traits.tobytes() + g[order].tobytes() + b"|" + m[mo].tobytes()

    @property
    def n_genes(self) -> int:
        return int(self.genes.shape[0])

    @property
    def n_modules(self) -> int:
        return int(self.modules.shape[0])


def decode_traits(traits: np.ndarray) -> dict:
    """Traits quantitatifs (tableaux de taille S) à partir des loci (S, N_TRAITS)."""
    q = GRAY[traits]
    return {
        "T_opt": 240.0 + 160.0 * q[:, T_OPT],                   # 240-400 K
        "T_width": 4.0 + 36.0 * q[:, T_WIDTH],                  # K
        "hetero": q[:, HETERO],
        "o2_tol": q[:, O2_TOL],
        "desicc": q[:, DESICC],
        "uv_prot": q[:, UV_PROT],
        "cell_size": q[:, CELL_SIZE],
        "dispersal": q[:, DISPERSAL],
        "mutrate": q[:, MUTRATE],
        "nutrient": q[:, NUTRIENT],
        "colony": q[:, COLONY],
        "vascular": q[:, VASCULAR],
        "elong": q[:, ELONG],
        "flat": q[:, FLAT],
        "nerve": q[:, NERVE],
    }


def body_plan(ph: dict, adhesion) -> dict:
    """Organisation physique d'un organisme, à partir des traits et de l'activité de l'adhésine.

    * rayon d'une cellule : r = 0,5 µm × 10^(1,7 × gène) ;
    * cellules par organisme : après chaque division, les cellules filles peuvent rester attachées ; le programme de colonie fixe le nombre de divisions avant séparation (jusqu'à 48,
      soit 3 × 10¹⁴ cellules). Sans adhésine, seules des grappes lâches d'au plus ~100 cellules tiennent ;
    * masse = nombre de cellules × masse d'une cellule ; rayon du corps (forme compacte) = r × n^⅓.
    ``size`` résume la masse sur une échelle de 0 (10⁻¹⁵ kg) à 1 (1000 kg).
    """
    r = CELL_RADIUS_MIN * 10.0 ** (CELL_RADIUS_DECADES * ph["cell_size"].astype(np.float64))
    m_cell = TISSUE_DENSITY * 4.0 / 3.0 * np.pi * r ** 3
    # sans adhésine, des cellules qui ne se séparent pas bien forment des grappes lâches (≈ 2⁷ cellules au
    # plus, comme les « levures flocons » obtenues en laboratoire) ; une adhésine permet de grands corps
    adh = LOOSE_CLUSTER + (1.0 - LOOSE_CLUSTER) * np.clip(np.asarray(adhesion, dtype=np.float64) / 0.5, 0.0, 1.0)
    # nombre moyen de divisions avant séparation (les colonies réelles ont des tailles variables)
    d = MAX_DOUBLINGS * ph["colony"].astype(np.float64) * adh
    n = 2.0 ** d
    mass = m_cell * n
    return {
        "cell_radius": r,
        "n_cells": n,
        "mass": mass,
        "body_radius": r * n ** (1.0 / 3.0),
        "size": np.clip((np.log10(mass) + 15.0) / 18.0, 0.0, 1.0).astype(np.float32),
    }


def decode(genomes: list, biochem) -> dict:
    """Phénotypes : traits quantitatifs, activité de chaque composant enzymatique, de chaque réaction."""
    S = len(genomes)
    traits = np.array([g.traits for g in genomes], dtype=np.uint16).reshape(S, N_TRAITS)
    ph = decode_traits(traits)
    K = biochem.n_components
    comp = np.zeros((S, K), dtype=np.float32)
    n_genes = np.zeros(S, dtype=np.float32)
    for i, g in enumerate(genomes):
        n_genes[i] = g.n_genes
        if g.n_genes:
            comp[i] = biochem.gene_activity(g.genes).max(axis=0)
    ph["n_genes"] = n_genes
    ph["modules"], ph["n_modules"] = pack_modules([g.modules for g in genomes])
    return complete(ph, comp, biochem)


def pack_modules(mod_list):
    """Organes de plusieurs génomes dans un tableau (S, MAX_MODULES, 7) complété par des zéros."""
    from .morphology import MAX_MODULES, MOD_FIELDS
    S = len(mod_list)
    out = np.zeros((S, MAX_MODULES, MOD_FIELDS), dtype=np.uint16)
    n = np.zeros(S, dtype=np.int64)
    for i, m in enumerate(mod_list):
        k = min(len(m), MAX_MODULES)
        if k:
            out[i, :k] = m[:k]
        n[i] = k
    return out, n


def complete(ph: dict, comp: np.ndarray, biochem) -> dict:
    """Ajoute à des traits décodés ce qui dépend des gènes : composants, réactions, plan du corps."""
    ph["comp"] = comp
    ph["react"] = biochem.reaction_activity(comp)
    ph.update(body_plan(ph, comp[:, biochem.adhesion]))
    ph["phago"] = comp[:, biochem.phago]
    if "modules" not in ph:
        from .morphology import MAX_MODULES, MOD_FIELDS
        ph["modules"] = np.zeros((len(comp), MAX_MODULES, MOD_FIELDS), dtype=np.uint16)
        ph["n_modules"] = np.zeros(len(comp), dtype=np.int64)
    return ph


def distance(a: Genome, b: Genome) -> int:
    """Distance génétique : bits différents des traits, plus, pour chaque gène, la distance au gène le plus
    proche de l'autre génome (moyenne des deux sens), plafonnée à 16 bits par gène, plus 2 par gène
    d'écart de taille (une duplication différencie deux lignées)."""
    d = int(POPCOUNT16[a.traits ^ b.traits].sum()) + _module_distance(a.modules, b.modules)
    if a.n_genes == 0 and b.n_genes == 0:
        return d
    if a.n_genes == 0 or b.n_genes == 0:
        return d + 16 * max(a.n_genes, b.n_genes)
    m = gene_distance(a.genes, b.genes)
    gd = 0.5 * (np.minimum(m.min(axis=1), 16).sum() + np.minimum(m.min(axis=0), 16).sum())
    return d + int(round(gd)) + 2 * abs(a.n_genes - b.n_genes)


def _module_distance(ma, mb) -> int:
    """Distance entre listes d'organes : bits différents des organes appariés (même type, places voisines,
    plafonnés à 16 chacun), plus 16 par organe en plus ou en moins."""
    if len(ma) == 0 and len(mb) == 0:
        return 0
    d = 0
    used = set()
    for row in ma:
        best, bj = 16, None
        for j, other in enumerate(mb):
            if j in used or other[0] != row[0]:
                continue
            x = int(POPCOUNT16[row[1:] ^ other[1:]].sum())
            if x < best:
                best, bj = x, j
        if bj is not None:
            used.add(bj)
        d += best if bj is not None else 16
    return d + 16 * (len(mb) - len(used))


def genome_from_sequences(seqs, rng, n_genes: int = 4) -> Genome:
    """Construit un génome à partir de séquences de polymères (A = 0, B = 1)."""
    bits = "".join(s.replace("A", "0").replace("B", "1") for s in seqs) or "01"
    need = N_TRAITS * LOCUS_BITS + n_genes * GENE_BITS
    stream = (bits * (need // len(bits) + 1))[:need]
    traits = np.array([int(stream[LOCUS_BITS * k:LOCUS_BITS * (k + 1)], 2) for k in range(N_TRAITS)],
                      dtype=np.uint16)
    off = N_TRAITS * LOCUS_BITS
    full = (1 << GENE_BITS) - 1
    genes = []
    for k in range(n_genes):
        x = int(stream[off + GENE_BITS * k:off + GENE_BITS * (k + 1)], 2)
        # une séquence trop régulière (répétition d'un seul motif) donnerait des gènes identiques : on les
        # rend distincts par une rotation, comme le feraient les erreurs de copie de la chimie prébiotique
        r = (7 * k) % GENE_BITS
        x = ((x << r) | (x >> (GENE_BITS - r))) & full
        genes.append(int_to_gene(x))
    return Genome(traits, np.array(genes, dtype=np.uint64).reshape(-1, GENE_WORDS))


def genome_to_string(g: Genome) -> str:
    s = "".join(f"{int(x):04x}" for x in g.traits) + ":" + ".".join(f"{gene_to_int(x):032x}" for x in g.genes)
    if g.n_modules:
        s += ":" + ".".join("".join(f"{int(x):04x}" for x in row) for row in g.modules)
    return s

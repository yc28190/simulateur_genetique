"""Génétique : génomes, carte génotype → phénotype.

Un génome a deux parties :

* **des traits quantitatifs** : 10 loci de 16 bits (optimum et largeur thermiques, assimilation de matière
  organique, tolérance à l'O2, résistance à la dessiccation, protection UV, taille, dispersion, taux de
  mutation, efficacité nutritive). Valeur décodée en code de Gray / 65535 → [0, 1] : un bit muté produit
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

from dataclasses import dataclass

import numpy as np

LOCUS_BITS = 16
GENE_BITS = 128
GENE_WORDS = 2                  # un gène = deux mots de 64 bits

# loci des traits quantitatifs
T_OPT, T_WIDTH, HETERO, O2_TOL, DESICC, UV_PROT, SIZE, DISPERSAL, MUTRATE, NUTRIENT = range(10)
N_TRAITS = 10
TRAIT_NAMES = ["T_opt", "largeur_T", "assimilation", "tolérance_O2", "résistance_dessiccation",
               "protection_UV", "taille", "dispersion", "taux_mutation", "efficacité_nutriments"]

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


@dataclass
class Genome:
    traits: np.ndarray          # (N_TRAITS,) uint16
    genes: np.ndarray           # (n, 2) uint64 : n gènes de 128 bits, n variable

    def copy(self) -> "Genome":
        return Genome(self.traits.copy(), self.genes.copy())

    def key(self) -> bytes:
        """Identité du génotype (l'ordre des gènes n'importe pas)."""
        g = self.genes.reshape(-1, GENE_WORDS)
        order = np.lexsort((g[:, 1], g[:, 0])) if len(g) else np.arange(0)
        return self.traits.tobytes() + g[order].tobytes()

    @property
    def n_genes(self) -> int:
        return int(self.genes.shape[0])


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
        "size": q[:, SIZE],
        "dispersal": q[:, DISPERSAL],
        "mutrate": q[:, MUTRATE],
        "nutrient": q[:, NUTRIENT],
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
    ph["comp"] = comp
    ph["react"] = biochem.reaction_activity(comp)
    ph["n_genes"] = n_genes
    return ph


def distance(a: Genome, b: Genome) -> int:
    """Distance génétique : bits différents des traits, plus, pour chaque gène, la distance au gène le plus
    proche de l'autre génome (moyenne des deux sens), plafonnée à 16 bits par gène, plus 2 par gène
    d'écart de taille (une duplication différencie deux lignées)."""
    d = int(POPCOUNT16[a.traits ^ b.traits].sum())
    if a.n_genes == 0 and b.n_genes == 0:
        return d
    if a.n_genes == 0 or b.n_genes == 0:
        return d + 16 * max(a.n_genes, b.n_genes)
    m = gene_distance(a.genes, b.genes)
    gd = 0.5 * (np.minimum(m.min(axis=1), 16).sum() + np.minimum(m.min(axis=0), 16).sum())
    return d + int(round(gd)) + 2 * abs(a.n_genes - b.n_genes)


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
    return "".join(f"{int(x):04x}" for x in g.traits) + ":" + ".".join(f"{gene_to_int(x):032x}" for x in g.genes)

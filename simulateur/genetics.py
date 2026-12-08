"""Génétique : génomes binaires, carte génotype → phénotype, mutations.

Un génome est un tableau de 16 « loci » de 16 bits (256 bits). Deux sortes de
gènes :

* **gènes quantitatifs** (optimum thermique, tolérances, taille, dispersion,
  taux de mutation…) : valeur décodée en code de Gray / 65535 → [0, 1]. Un
  bit muté peut produire un petit ou un grand effet, comme une vraie mutation ;
* **gènes enzymatiques** (chimiolithotrophie, méthanogenèse, photosystèmes I
  et II, respiration aérobie) : l'activité dépend de la distance de Hamming
  entre le locus et un motif cible propre à la « biochimie » de la planète :
  a = max(0, 1 - d/7)². Un génome aléatoire a une activité nulle ; la
  sélection naturelle doit grimper la pente, mutation après mutation.

La photosynthèse oxygénique exige deux enzymes (PS-I et PS-II) : elle apparaît
tard, après la photosynthèse anoxygénique (PS-I seul) — un chemin évolutif
réaliste qui n'est pas imposé, mais rendu probable par la structure du paysage
adaptatif. Les mutations comprennent des duplications de gènes : comme les
deux photosystèmes (et l'oxydase de la respiration) sont des enzymes
homologues, une copie de gène peut devenir le point de départ d'une nouvelle
fonction.
"""

from __future__ import annotations

import numpy as np

N_LOCI = 16
LOCUS_BITS = 16

# indices des loci
T_OPT, T_WIDTH, CHEMO, METHANO, PS1, PS2, RESP, HETERO, O2_TOL, DESICC, UV_PROT, SIZE, \
    DISPERSAL, MUTRATE, NUTRIENT, NEUTRAL = range(16)

ENZYMES = (CHEMO, METHANO, PS1, PS2, RESP)
LOCUS_NAMES = ["T_opt", "largeur_T", "chimiotrophie", "méthanogenèse", "photosystème_I", "photosystème_II",
               "respiration_O2", "hétérotrophie", "tolérance_O2", "résistance_dessiccation",
               "protection_UV", "taille", "dispersion", "taux_mutation", "efficacité_nutriments", "neutre"]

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


class Biochemistry:
    """Motifs cibles des enzymes : la « chimie du vivant » propre à la planète."""

    def __init__(self, rng: np.random.Generator):
        self.motifs = np.zeros(N_LOCI, dtype=np.uint16)
        for k in ENZYMES:
            self.motifs[k] = rng.integers(0, 1 << 16)
        # enzymes homologues (comme dans le vivant) : les deux photosystèmes dérivent d'un
        # ancêtre commun, et l'oxydase terminale de la respiration d'une enzyme photosynthétique.
        # Une duplication de gène suivie de mutations peut donc les « inventer ».
        self.motifs[PS2] = self._flip(int(self.motifs[PS1]), 6, rng)
        self.motifs[RESP] = self._flip(int(self.motifs[PS2]), 4, rng)

    @staticmethod
    def _flip(v, n, rng):
        for b in rng.choice(16, size=n, replace=False):
            v ^= 1 << int(b)
        return v

    def activities(self, genomes: np.ndarray) -> np.ndarray:
        """Activités enzymatiques (S, N_LOCI) ; 0 pour les loci non enzymatiques."""
        out = np.zeros(genomes.shape, dtype=np.float32)
        for k in ENZYMES:
            d = POPCOUNT16[genomes[:, k] ^ self.motifs[k]].astype(np.float32)
            out[:, k] = np.clip(1.0 - d / 7.0, 0.0, 1.0) ** 2
        return out

    def near_motif(self, k: int, n_flips: int, rng) -> int:
        """Locus à n_flips bits du motif de l'enzyme k."""
        v = int(self.motifs[k])
        for b in rng.choice(16, size=n_flips, replace=False):
            v ^= 1 << int(b)
        return v


def decode(genomes: np.ndarray, biochem: Biochemistry) -> dict:
    """Phénotypes (tableaux de taille S)."""
    q = GRAY[genomes]                      # (S, 16) valeurs quantitatives
    act = biochem.activities(genomes)
    return {
        "T_opt": 240.0 + 160.0 * q[:, T_OPT],                   # 240-400 K
        "T_width": 4.0 + 36.0 * q[:, T_WIDTH],                  # K
        "chemo": act[:, CHEMO],
        "methano": act[:, METHANO],
        "ps1": act[:, PS1],
        "ps2": act[:, PS2],
        "resp": act[:, RESP],
        "hetero": q[:, HETERO],
        "o2_tol": q[:, O2_TOL],
        "desicc": q[:, DESICC],
        "uv_prot": q[:, UV_PROT],
        "size": q[:, SIZE],
        "dispersal": q[:, DISPERSAL],
        "mutrate": q[:, MUTRATE],
        "nutrient": q[:, NUTRIENT],
    }


def mutate(genome: np.ndarray, rng: np.random.Generator, n_flips: int, p_dup: float = 0.08) -> np.ndarray:
    """Mutations ponctuelles (bits inversés) et, parfois, duplication d'un gène enzymatique
    sur un autre locus enzymatique (source d'innovation : le nouveau paralogue diverge)."""
    g = genome.copy()
    if rng.uniform() < p_dup:
        src, dst = rng.choice(ENZYMES, size=2, replace=False)
        g[int(dst)] = g[int(src)]
    for _ in range(max(1, n_flips)):
        locus = int(rng.integers(0, N_LOCI))
        bit = int(rng.integers(0, LOCUS_BITS))
        g[locus] ^= np.uint16(1 << bit)
    return g


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(POPCOUNT16[a ^ b].sum())


def hamming_many(G: np.ndarray, b: np.ndarray) -> np.ndarray:
    return POPCOUNT16[G ^ b[None, :]].sum(axis=1)


def genome_from_sequences(seqs, rng) -> np.ndarray:
    """Construit un génome à partir de séquences de polymères (A=0, B=1)."""
    bits = "".join(s.replace("A", "0").replace("B", "1") for s in seqs)
    if not bits:
        bits = "01"
    g = np.zeros(N_LOCI, dtype=np.uint16)
    for k in range(N_LOCI):
        chunk = (bits * (1 + (LOCUS_BITS * (k + 1)) // len(bits)))[LOCUS_BITS * k:LOCUS_BITS * (k + 1)]
        g[k] = int(chunk, 2) if chunk else int(rng.integers(0, 1 << 16))
    return g


def genome_to_string(g: np.ndarray) -> str:
    return "".join(f"{int(x):04x}" for x in g)

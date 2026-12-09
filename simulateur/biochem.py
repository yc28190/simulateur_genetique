"""Biochimie de la planète : quels métabolismes sont possibles, et comment les enzymes s'y prennent.

Deux niveaux, à ne pas confondre :

* **La chimie est universelle.** Un métabolisme énergétique transfère des électrons d'un donneur
  (hydrogène, méthane, fer ferreux, sulfure, matière organique, ou l'eau avec la lumière) vers un
  accepteur (CO2 réduit en méthane, oxygène, sulfate, fer ferrique). L'énergie disponible est fixée
  par l'écart des potentiels redox (valeurs standard à pH 7) : une réaction n'est retenue que si elle
  libère au moins 0,1 V par électron. Pour fixer le carbone avec la lumière, un photosystème élève un
  électron d'environ 1 V ; partir de l'eau (+0,82 V) jusqu'au potentiel du carbone organique (−0,43 V)
  demande donc deux photosystèmes : c'est la physique, pas une règle copiée de la Terre.
* **La biochimie est propre à chaque planète.** Chaque composant enzymatique (transporteur d'électrons
  d'un donneur, réductase d'un accepteur, photosystèmes, fixation du carbone, enzyme de fermentation)
  correspond à une séquence cible de 128 bits tirée au hasard pour la planète, avec un rayon d'activité
  de 8 à 14 bits. Les composants d'une même famille (transporteurs, réductases, photosystèmes) sont
  apparentés : leurs cibles sont à quelques bits les unes des autres, ce qui permet de recruter une
  copie de gène pour une fonction voisine. Selon les tirages, une fonction est facile ou presque
  impossible à découvrir : chaque planète a son propre chemin évolutif.

Un métabolisme demande tous ses composants, en série sur le flux d'électrons : son activité est n / Σ 1/a_i
(Kacser et Burns 1973), proche de celle du composant le plus faible, mais chaque composant y contribue. Deux
étapes intermédiaires existent, comme dans le vivant :

* un photosystème seul peut pomper des protons avec la lumière (comme les rhodopsines microbiennes) : de
  l'énergie sans électrons à donner, donc sans fixation du carbone ;
* les chaînes respiratoires sont modulaires : l'enzyme de fermentation peut fournir, à moitié, les électrons
  de la matière organique à une réductase. Un fermenteur qui acquiert une réductase respire déjà un peu. La fixation du carbone n'est pas un métabolisme en soi : sans elle, un
organisme doit prendre son carbone dans la matière organique.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from .genetics import GENE_BITS, gene_distance, gene_to_int, int_to_gene

# potentiels redox standard à pH 7 [V] : couple oxydé/réduit
DONOR_E = {"H2": -0.41, "CH4": -0.24, "Fe": 0.0, "S": -0.22, "org": -0.43, "H2O": 0.82}
ACCEPTOR_E = {"CO2": -0.24, "O2": 0.82, "SO4": -0.22, "Fe3": 0.0}
DONOR_OXIDIZED = {"H2": None, "CH4": "CO2", "Fe": "Fe3", "S": "SO4", "org": "CO2", "H2O": "O2"}
ACCEPTOR_REDUCED = {"CO2": "CH4", "O2": None, "SO4": "S", "Fe3": "Fe"}
E_ORGANIC = -0.43               # potentiel du carbone organique (CO2/CH2O)
PHOTOSYSTEM_GAIN = 1.0          # élévation d'énergie d'un électron par un photosystème [V]
MIN_DE = 0.10                   # énergie minimale exploitable par électron [V]
TAIL_RANGE = 30            # portée de l'activité secondaire au-delà du rayon [bits] (même famille de protéines)
TAIL_HALF = 3.0            # l'activité secondaire diminue de moitié tous les 3 bits
ACTIVE_MIN = 0.005         # activité à partir de laquelle un gène est « fonctionnel » (bord du rayon)
SAME_COUPLE = {("CH4", "CO2"), ("Fe", "Fe3"), ("S", "SO4")}

DONOR_NAMES = {"light": "la lumière", "H2": "l'hydrogène", "CH4": "le méthane", "Fe": "le fer ferreux", "S": "le sulfure",
               "org": "la matière organique", "H2O": "l'eau"}
DONOR_FROM = {"H2": "de l'hydrogène", "CH4": "du méthane", "Fe": "du fer ferreux", "S": "du sulfure",
              "org": "de la matière organique", "H2O": "de l'eau"}
DONOR_TO = {"H2": "à l'hydrogène", "CH4": "au méthane", "Fe": "au fer ferreux", "S": "au sulfure",
            "org": "à la matière organique", "H2O": "à l'eau"}
ACCEPTOR_NAMES = {"CO2": "le CO2 (réduit en méthane)", "O2": "l'oxygène", "SO4": "le sulfate",
                  "Fe3": "le fer ferrique"}
ACCEPTOR_TO = {"CO2": "au CO2 (réduit en méthane)", "O2": "à l'oxygène", "SO4": "au sulfate",
               "Fe3": "au fer ferrique"}
# noms usuels des combinaisons (ce sont des noms de chimie, valables sur toute planète)
COMMON_NAMES = {
    ("chemo", "H2", "CO2"): "méthanogenèse", ("chemo", "H2", "O2"): "oxydation de l'hydrogène",
    ("chemo", "H2", "SO4"): "sulfato-réduction à l'hydrogène", ("chemo", "H2", "Fe3"): "ferri-réduction à l'hydrogène",
    ("chemo", "CH4", "O2"): "méthanotrophie", ("chemo", "CH4", "Fe3"): "oxydation du méthane par le fer",
    ("chemo", "Fe", "O2"): "ferro-oxydation", ("chemo", "S", "O2"): "sulfo-oxydation",
    ("chemo", "S", "Fe3"): "oxydation du sulfure par le fer", ("chemo", "org", "O2"): "respiration aérobie",
    ("chemo", "org", "SO4"): "sulfato-réduction", ("chemo", "org", "Fe3"): "ferri-réduction",
    ("chemo", "org", "CO2"): "méthanogenèse à partir de matière organique", ("ferment", "org", None): "fermentation",
    ("photo", "H2O", None): "photosynthèse oxygénique", ("photo", "Fe", None): "photosynthèse au fer",
    ("photo", "S", None): "photosynthèse au soufre", ("photo", "H2", None): "photosynthèse à l'hydrogène",
    ("pump", "light", None): "pompe à protons lumineuse",
}
DONOR_LATIN = {"light": "photo", "H2": "hydrogeno", "CH4": "methano", "Fe": "ferro", "S": "sulfo", "org": "organo", "H2O": "aquo"}
ACCEPTOR_LATIN = {"CO2": "methanogenes", "O2": "aerobia", "SO4": "sulfatireducens", "Fe3": "ferrireducens"}


@dataclass
class Reaction:
    index: int
    kind: str                   # "chemo", "photo" ou "ferment"
    donor: str
    acceptor: str | None
    dE: float                   # énergie par électron [V] (photo : apportée par la lumière)
    yield_: float               # rendement relatif
    components: tuple           # indices des composants requis
    name: str = ""
    produces: dict = field(default_factory=dict)

    @property
    def channel(self) -> str:
        """Ressource consommée : la lumière pour la photosynthèse, sinon le donneur d'électrons."""
        return "light" if self.kind in ("photo", "pump") else self.donor

    def describe(self) -> str:
        if self.kind == "photo":
            extra = " et libère de l'O2" if self.donor == "H2O" else ""
            return f"capte la lumière et prend ses électrons {DONOR_TO[self.donor]}{extra}"
        if self.kind == "ferment":
            return "fermente la matière organique (en méthane et CO2)"
        if self.kind == "pump":
            return "pompe des protons avec la lumière (énergie sans fixation du carbone)"
        return (f"tire son énergie {DONOR_FROM[self.donor]}, en cédant ses électrons {ACCEPTOR_TO[self.acceptor]} "
                f"({self.dE:.2f} V par électron)")

    def epithet(self, T_opt: float) -> str:
        if self.kind == "photo":
            base = "oxygenica" if self.donor == "H2O" else f"{DONOR_LATIN[self.donor]}phototropha"
        elif self.kind == "ferment":
            base = "fermentans"
        elif self.kind == "pump":
            base = "rhodophila"
        else:
            base = DONOR_LATIN[self.donor] + ACCEPTOR_LATIN[self.acceptor]
        return ("thermo" + base) if T_opt > 335.0 else base


class Biochemistry:
    """Chimie universelle et biochimie propre à la planète (tirée avec son générateur aléatoire)."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        # ------------------------------------------------------------- composants enzymatiques
        names = ([f"transporteur_{d}" for d in DONOR_E] + [f"réductase_{a}" for a in ACCEPTOR_E]
                 + ["fermentation", "fixation_C", "photosystème_a", "photosystème_b", "adhésine", "phagocytose",
                    "photorécepteur", "contractile", "biominéralisation"])
        self.component_names = names
        self.idx = {n: i for i, n in enumerate(names)}
        K = len(names)
        motifs = np.zeros((K, 2), dtype=np.uint64)

        def rnd():
            return int(rng.integers(0, 1 << 62)) << 66 | int(rng.integers(0, 1 << 62)) << 4 | int(rng.integers(0, 16))

        def near(base, lo, hi):
            k = int(rng.integers(lo, hi + 1))
            x = base if isinstance(base, int) else gene_to_int(base)
            for b in rng.choice(GENE_BITS, size=k, replace=False):
                x ^= 1 << int(b)
            return x

        root_carrier, root_red, root_ps = rnd(), rnd(), rnd()
        m = {}
        for d in DONOR_E:
            m[f"transporteur_{d}"] = near(root_carrier, 12, 30)
        for a in ACCEPTOR_E:
            m[f"réductase_{a}"] = near(root_red, 12, 30)
        m["fermentation"] = near(m["transporteur_org"], 10, 24)
        m["fixation_C"] = rnd()
        m["photosystème_a"] = near(root_ps, 4, 12)
        m["photosystème_b"] = near(m["photosystème_a"], 12, 26)
        # deux capacités qui ne sont pas des métabolismes : coller les cellules filles entre elles
        # (adhésine) et englober d'autres cellules (phagocytose, grâce à un squelette de la cellule
        # déformable). Leurs séquences sont sans parenté avec les enzymes.
        m["adhésine"] = rnd()
        m["phagocytose"] = rnd()
        # protéines des organes : un photorécepteur parent des photosystèmes (une protéine qui capte la
        # lumière peut servir à voir), une protéine contractile parente de la machinerie qui déforme la
        # cellule pour englober (le muscle naît du squelette de la cellule), et la biominéralisation
        m["photorécepteur"] = near(m["photosystème_a"], 10, 22)
        m["contractile"] = near(m["phagocytose"], 10, 22)
        m["biominéralisation"] = rnd()
        for n, x in m.items():
            motifs[self.idx[n]] = int_to_gene(x)
        self.motifs = motifs
        self.radius = rng.integers(8, 15, size=K).astype(np.int64)
        self.n_components = K
        self.fix = self.idx["fixation_C"]
        self.adhesion = self.idx["adhésine"]
        self.phago = self.idx["phagocytose"]
        self.photoreceptor = self.idx["photorécepteur"]
        self.contractile = self.idx["contractile"]
        self.biomin = self.idx["biominéralisation"]

        # ------------------------------------------------------------------- réactions
        reactions = []

        def add(kind, donor, acceptor, dE, yld, comps):
            name = COMMON_NAMES.get((kind, donor, acceptor if kind == "chemo" else None),
                                    f"oxydation de {DONOR_NAMES[donor]} par {ACCEPTOR_NAMES.get(acceptor, '?')}")
            prod = {}
            if kind == "chemo":
                if DONOR_OXIDIZED[donor]:
                    prod[DONOR_OXIDIZED[donor]] = 1.0
                if ACCEPTOR_REDUCED[acceptor]:
                    prod[ACCEPTOR_REDUCED[acceptor]] = 1.0
            elif kind == "photo":
                if DONOR_OXIDIZED[donor]:
                    prod[DONOR_OXIDIZED[donor]] = 1.0
            elif kind == "ferment":
                prod["CH4"] = 0.5
            reactions.append(Reaction(len(reactions), kind, donor, acceptor, dE, yld, tuple(comps), name, prod))

        for d, Ed in DONOR_E.items():
            if d == "H2O":
                continue
            for a, Ea in ACCEPTOR_E.items():
                if (d, a) in SAME_COUPLE:
                    continue                          # même couple redox : rien à gagner
                dE = Ea - Ed
                if dE >= MIN_DE:
                    add("chemo", d, a, dE, min(dE / 0.5, 2.5),
                        (self.idx[f"transporteur_{d}"], self.idx[f"réductase_{a}"]))
        add("ferment", "org", None, 0.07, 0.15, (self.idx["fermentation"],))
        add("pump", "light", None, 0.3, 0.3, (self.idx["photosystème_a"],))
        for d in ("H2", "Fe", "S", "H2O"):
            n_ps = int(np.ceil((DONOR_E[d] - E_ORGANIC + MIN_DE) / PHOTOSYSTEM_GAIN))
            comps = [self.idx[f"transporteur_{d}"], self.idx["photosystème_a"]]
            if n_ps >= 2:
                comps.append(self.idx["photosystème_b"])
            add("photo", d, None, PHOTOSYSTEM_GAIN * n_ps, 1.0, comps)
        self.reactions = reactions
        self.n_reactions = len(reactions)
        R = self.n_reactions
        self.req = np.zeros((R, K), dtype=bool)
        for r in reactions:
            self.req[r.index, list(r.components)] = True
        self.yields = np.array([r.yield_ for r in reactions], dtype=np.float32)
        self.channels = ["H2", "CH4", "Fe", "S", "org", "light"]
        self.react_channel = np.array([self.channels.index(r.channel) for r in reactions])
        self.code = {(r.kind, r.donor, r.acceptor): r.index for r in reactions}
        self.oxygenic = self.code[("photo", "H2O", None)]
        self.aerobic = self.code[("chemo", "org", "O2")]
        self.o2_users = np.array([r.acceptor == "O2" for r in reactions])
        self.inorganic_chemo = np.array([r.kind == "chemo" and r.donor != "org" for r in reactions])
        # probabilité qu'une séquence quelconque de 64 bits tombe à moins de m bits d'une cible
        tail = np.array([float(comb(GENE_BITS, k)) for k in range(GENE_BITS + 1)]) / 2.0 ** GENE_BITS
        self._cdf = np.cumsum(tail)

    # ----------------------------------------------------------------- activités
    def gene_distances(self, genes) -> np.ndarray:
        """Distance de Hamming de chaque gène à chaque cible : (n, K)."""
        genes = np.asarray(genes, dtype=np.uint64).reshape(-1, 2)
        return gene_distance(genes, self.motifs)

    def gene_activity(self, genes) -> np.ndarray:
        """Activité de chaque gène pour chaque composant (n, K).

        * À moins de r bits de la cible : activité principale (1 − d/(r+1))².
        * Au-delà, jusqu'à r + TAIL_RANGE bits : **activité secondaire** faible, qui prolonge l'activité du bord
          du rayon et diminue de moitié tous les TAIL_HALF bits. C'est la promiscuité des enzymes réelles : une
          protéine catalyse souvent faiblement les réactions de sa famille (10⁻³ à 10⁻⁶ de son activité
          principale). Plus loin (repliement sans rapport), plus rien.
        """
        d = self.gene_distances(genes)
        r = self.radius[None, :]
        core = np.clip(1.0 - d / (r + 1.0), 0.0, 1.0) ** 2
        edge = (1.0 / (r + 1.0)) ** 2
        tail = edge * 2.0 ** (-(d - r) / TAIL_HALF)
        a = np.where(d <= r, core, np.where(d <= r + TAIL_RANGE, tail, 0.0))
        return a.astype(np.float32)

    def reaction_activity(self, comp: np.ndarray) -> np.ndarray:
        """Activité des réactions (S, R) : flux d'une chaîne d'enzymes en série, n / Σ 1/a_i. Pour oxyder la matière
        organique, l'enzyme de fermentation peut remplacer à moitié le transporteur (chaîne modulaire)."""
        comp = np.asarray(comp, dtype=np.float32).copy()
        org, fer = self.idx["transporteur_org"], self.idx["fermentation"]
        comp[:, org] = np.maximum(comp[:, org], 0.5 * comp[:, fer])
        # un seul photosystème suffit à la photosynthèse sans oxygène, et les deux types en sont capables
        # (bactéries pourpres d'un côté, héliobactéries de l'autre) ; casser l'eau exige les deux en série
        ps_a, ps_b = self.idx["photosystème_a"], self.idx["photosystème_b"]
        either = comp.copy()
        either[:, ps_a] = np.maximum(comp[:, ps_a], comp[:, ps_b])
        single = getattr(self, "single_ps", None)
        if single is None:
            single = self.single_ps = self.req[:, ps_a] & ~self.req[:, ps_b]
        # Enzymes en série (Kacser et Burns 1973) : chacune oppose une « résistance » 1/a au flux, et le flux
        # vaut n / Σ 1/a_i (1 si toutes sont parfaites, 0 s'il en manque une). Il est toujours compris entre
        # l'activité de la plus faible et n fois celle-ci, mais améliorer n'importe laquelle l'augmente : il n'y
        # a pas de plateau quand deux enzymes sont exactement aussi faibles l'une que l'autre.
        n_req = self.req.sum(axis=1).astype(np.float64)
        inv = np.where(self.req[None, :, :], 1.0 / np.maximum(comp[:, None, :].astype(np.float64), 1e-30), 0.0)
        inv_e = np.where(self.req[None, :, :], 1.0 / np.maximum(either[:, None, :].astype(np.float64), 1e-30), 0.0)
        out = n_req[None, :] / inv.sum(axis=2)
        out[:, single] = (n_req[None, :] / inv_e.sum(axis=2))[:, single]
        out[out < 1e-25] = 0.0
        return out.astype(np.float32)


    def toward(self, gene, c: int, k: int, rng) -> np.ndarray:
        """Rapproche un gène de la cible c en corrigeant k bits différents (choisis au hasard)."""
        x = gene_to_int(gene)
        diff = x ^ gene_to_int(self.motifs[c])
        bits = [b for b in range(GENE_BITS) if (diff >> b) & 1]
        if bits:
            for b in rng.choice(bits, size=min(k, len(bits)), replace=False):
                x ^= 1 << int(b)
        return int_to_gene(x)

    def at_edge(self, c: int, rng) -> np.ndarray:
        """Une séquence juste à l'intérieur du rayon d'activité de la cible c (activité faible)."""
        x = gene_to_int(self.motifs[c])
        k = max(int(self.radius[c]) - 1, 0)
        for b in rng.choice(GENE_BITS, size=k, replace=False):
            x ^= 1 << int(b)
        return int_to_gene(x)

    def hit_probability(self, c: int) -> float:
        """Probabilité qu'une séquence quelconque de 128 bits ait une activité pour le composant c."""
        return float(self._cdf[int(self.radius[c])])

    def summary(self) -> list:
        """Description lisible de la biochimie : difficulté de chaque composant et de chaque métabolisme."""
        rows = []
        for r in self.reactions:
            comps = ", ".join(f"{self.component_names[c]} (rayon {self.radius[c]})" for c in r.components)
            rows.append((r.name, r.describe(), comps))
        return rows

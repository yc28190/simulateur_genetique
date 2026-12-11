"""Chimie prébiotique stochastique : vers l'apparition (éventuelle) de la vie.

Modèle de « chimie artificielle » de polymères sur un alphabet binaire {A, B}
(analogue abstrait d'un monde ARN), simulé par saut τ (tau-leaping) dans des
réacteurs placés sur de vrais sites de la planète :

* sources hydrothermales sous-marines (énergie chimique, minéraux catalytiques) ;
* mares volcaniques sur les terres émergées (cycles humide/sec) ;
* rivages et zones intertidales (UV + atmosphère réductrice, type Miller-Urey).

Réactions :

* apport de « nourriture » (monomères, dimères, trimères) dont le débit dépend
  de l'énergie disponible, du caractère réducteur du milieu, et chute en
  présence d'oxygène ;
* hydrolyse (rupture de liaisons, plus rapide à chaud : Arrhénius) ;
* ligation spontanée (rare), favorisée par les cycles humide/sec et les
  surfaces minérales ;
* ligation **catalysée** : une fraction des polymères (≥ 7 unités) se replie en
  catalyseur actif (tirage déterministe propre aux « lois chimiques » de la
  planète). Un catalyseur reconnaît une jonction x|y (2 à 4 unités de chaque
  côté, 6 au total) dont la séquence est complémentaire (A↔B) d'une fenêtre
  de sa propre séquence — reconnaissance par appariement, comme une ribozyme
  ligase.

La vie n'est pas programmée : on détecte l'émergence d'un **ensemble
autocatalytique RAF** (Hordijk & Steel) — un réseau de réactions où chaque
réaction est catalysée par une molécule du réseau et où tout est produit à
partir de la nourriture. Les réacteurs produisent aussi des amphiphiles qui,
au-delà d'une concentration critique, forment des vésicules ; chacune enferme
au hasard une partie des molécules. Si une vésicule contient à elle seule un
réseau autocatalytique complet, c'est la première protocellule.
Selon la chimie tirée et l'environnement, cela peut arriver vite, tard… ou
jamais.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from .constants import R_GAS

COMP = str.maketrans("AB", "BA")

# Amphiphiles et vésicules (unités du réacteur : nombres de molécules)
LIPID_SYNTH = 30.0          # synthèse d'amphiphiles par pas (énergie, réducteurs, minéraux)
CVC_FRESH = 300             # concentration critique de formation des vésicules, eau douce
CVC_SALINE = 900            # idem en eau de mer : Mg2+ et Ca2+ déstabilisent les membranes
LIPIDS_PER_VESICLE = 60     # amphiphiles consommés par vésicule formée
MAX_VESICLES = 25           # vésicules examinées par pas (limite de calcul)
# Un réacteur représente un micro-compartiment (pore minéral, gouttelette) de taille voisine de
# celle d'une vésicule : une vésicule qui s'y forme enferme une bonne part de son contenu.
VESICLE_FRACTION = 0.25     # fraction du contenu du réacteur enfermée par une vésicule
MIN_RAF = 3                 # réactions minimales d'un réseau capable de se reproduire
FOOD = ["A", "B", "AA", "AB", "BA", "BB"] + [a + b + c for a in "AB" for b in "AB" for c in "AB"]
FOOD_SET = frozenset(FOOD)


class ChemicalLaws:
    """Lois chimiques de l'univers simulé (fixées par la graine)."""

    def __init__(self, rng: np.random.Generator):
        self.salt = int(rng.integers(1, 1 << 30))
        # probabilité qu'un polymère long se replie en catalyseur actif
        self.p_active = float(10 ** rng.uniform(-1.5, -0.7))
        self.L_max = 14
        self.L_min_active = 7
        self._cache: dict[str, tuple] = {}

    def catalytic_sites(self, s: str) -> tuple:
        """Jonctions (gauche, droite) reconnues par s, ou () s'il est inactif."""
        r = self._cache.get(s)
        if r is not None:
            return r
        L = len(s)
        sites: tuple = ()
        if L >= self.L_min_active:
            h = zlib.crc32(f"{self.salt}:{s}".encode()) / 4294967296.0
            p = self.p_active * min(1.0, (L - 6) / 6.0)
            if h < p:
                out = []
                for k in range(L - 5):
                    j = s[k:k + 6].translate(COMP)
                    for cut in (2, 3, 4):
                        out.append((j[:cut], j[cut:]))
                # trié : l'ordre d'un set de chaînes varie d'un processus à l'autre
                sites = tuple(sorted(set(out)))
        self._cache[s] = sites
        return sites


@dataclass
class ReactorEnv:
    T: float
    energy: float
    reductant: float
    oxidant: float        # fraction d'O2
    wetdry: bool
    mineral: bool
    saline: bool          # eau de mer : les ions Mg/Ca déstabilisent les vésicules d'acides gras


class Reactor:
    VOLUME = 1500.0

    def __init__(self, cell: int, kind: str, laws: ChemicalLaws, rng: np.random.Generator, born: float):
        self.cell = cell
        self.kind = kind
        self.laws = laws
        self.rng = rng
        self.born = born
        self.counts: dict[str, int] = {}
        self.n_catalyzed = 0
        self.raf_streak = 0
        self.best_raf: set = set()
        self.best_expression = 0.0
        self.T_site = 330.0
        self.lipids = 0           # molécules amphiphiles (acides gras) libres dans le réacteur

    # ------------------------------------------------------------ cinétique
    def run(self, env: ReactorEnv, n_steps: int):
        for _ in range(n_steps):
            self._tau_step(env)

    def _tau_step(self, env: ReactorEnv):
        rng = self.rng
        c = self.counts
        laws = self.laws
        T = env.T
        arr = lambda Ea: np.exp(-Ea / R_GAS * (1.0 / T - 1.0 / 330.0))
        # 1. apport de nourriture
        lam = 250.0 * env.energy * min(env.reductant, 1.5) * (0.05 if env.oxidant > 1e-3 else 1.0)
        if lam > 0:
            for f in FOOD:
                w = 0.25 if len(f) == 1 else (0.08 if len(f) == 2 else 0.03)
                k = rng.poisson(lam * w)
                if k:
                    c[f] = c.get(f, 0) + int(k)
        # 1 bis. amphiphiles : synthèse de type Fischer-Tropsch sur les minéraux (milieu réducteur),
        # concentration par évaporation dans les mares ; dilution et hydrolyse
        lam_l = (LIPID_SYNTH * env.energy * min(env.reductant, 1.5) * (1.0 if env.mineral else 0.4)
                 * (2.0 if env.wetdry else 1.0) * (0.05 if env.oxidant > 1e-3 else 1.0))
        p_loss = 0.025 + 0.004 * arr(60000.0)
        self.lipids = int(rng.binomial(self.lipids, 1.0 - min(p_loss, 0.9)) + rng.poisson(lam_l))
        if not c:
            return
        seqs = list(c.keys())
        n = np.fromiter(c.values(), dtype=np.int64, count=len(seqs))
        L = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
        # 2. dilution / écoulement
        n = rng.binomial(n, 0.975)
        # 3. hydrolyse
        kh = 0.0015 * arr(65000.0) * (0.35 if env.wetdry else 1.0)
        p_break = 1.0 - np.exp(-kh * np.maximum(L - 1, 0))
        breaks = rng.binomial(n, np.clip(p_break, 0.0, 0.95))
        n -= breaks
        new: dict[str, int] = {}
        for i in np.flatnonzero(breaks):
            s = seqs[i]
            pos = rng.integers(1, len(s), size=int(breaks[i]))
            for p, k in zip(*np.unique(pos, return_counts=True)):
                a, b = s[:p], s[p:]
                new[a] = new.get(a, 0) + int(k)
                new[b] = new.get(b, 0) + int(k)
        c = {s: int(v) for s, v in zip(seqs, n) if v > 0}
        for s, v in new.items():
            c[s] = c.get(s, 0) + v
        if not c:
            self.counts = c
            return
        seqs = list(c.keys())
        n = np.fromiter(c.values(), dtype=np.int64, count=len(seqs))
        N = int(n.sum())
        # 4. ligation spontanée
        kl = 0.006 * arr(40000.0) * (5.0 if env.wetdry else 1.0) * (2.0 if env.mineral else 1.0)
        M = min(int(rng.poisson(kl * N * N / self.VOLUME)), 400)
        products: dict[str, int] = {}
        Lmax = laws.L_max
        if M > 0 and N > 1:
            picks = rng.choice(len(seqs), size=2 * M, p=n / N)
            for a, b in zip(picks[::2], picks[1::2]):
                if a == b and n[a] < 2:
                    continue
                if n[a] < 1 or n[b] < 1:
                    continue
                x, y = seqs[a], seqs[b]
                if len(x) + len(y) > Lmax:
                    continue
                n[a] -= 1
                n[b] -= 1
                z = x + y
                products[z] = products.get(z, 0) + 1
        # 5. ligation catalysée
        ends: dict[str, list] = {}
        starts: dict[str, list] = {}
        for i, s in enumerate(seqs):
            if n[i] > 0:
                for k in (2, 3, 4):
                    if len(s) >= k:
                        ends.setdefault(s[-k:], []).append(i)
                        starts.setdefault(s[:k], []).append(i)
        cats = [(i, laws.catalytic_sites(s)) for i, s in enumerate(seqs) if len(s) >= laws.L_min_active]
        cats = [(i, st) for i, st in cats if st and n[i] > 0]
        if cats:
            cats.sort(key=lambda it: -n[it[0]])
            kcat = 0.01 * arr(45000.0)
            budget = 600
            for i, sites in cats[:25]:
                for left, right in sites:
                    el = ends.get(left)
                    st = starts.get(right)
                    if not el or not st or budget <= 0:
                        continue
                    wl = n[el]
                    ws = n[st]
                    Sl, Sr = int(wl.sum()), int(ws.sum())
                    if Sl == 0 or Sr == 0:
                        continue
                    lam_c = kcat * n[i] * Sl * Sr / self.VOLUME
                    m = min(int(rng.poisson(lam_c)), 40, budget)
                    if m <= 0:
                        continue
                    budget -= m
                    ca = np.cumsum(wl)
                    cb = np.cumsum(ws)
                    A_idx = np.searchsorted(ca, rng.uniform(0, ca[-1], m), side="right")
                    B_idx = np.searchsorted(cb, rng.uniform(0, cb[-1], m), side="right")
                    for ia, ib in zip(A_idx, B_idx):
                        a = el[min(int(ia), len(el) - 1)]
                        b = st[min(int(ib), len(st) - 1)]
                        if n[a] < 1 or n[b] < 1 or (a == b and n[a] < 2):
                            continue
                        if len(seqs[a]) + len(seqs[b]) > Lmax:
                            continue
                        n[a] -= 1
                        n[b] -= 1
                        z = seqs[a] + seqs[b]
                        products[z] = products.get(z, 0) + 1
                        self.n_catalyzed += 1
        c = {s: int(v) for s, v in zip(seqs, n) if v > 0}
        for s, v in products.items():
            c[s] = c.get(s, 0) + v
        # élagage des espèces rares
        if len(c) > 350:
            keep = sorted(c.items(), key=lambda kv: -kv[1])[:300]
            c = dict(keep)
        self.counts = c

    # --------------------------------------------------------- détection RAF
    def network(self):
        """Réseau de réactions catalysées entre espèces présentes.

        Pour chaque polymère présent z = x + y (x et y présents), on cherche les
        catalyseurs présents qui reconnaissent la jonction x|y."""
        c = self.counts
        site_index: dict[tuple, list] = {}
        for s in c:
            for site in self.laws.catalytic_sites(s):
                site_index.setdefault(site, []).append(s)
        R = set()
        if not site_index:
            return R
        for z in c:
            Lz = len(z)
            if Lz < 4:
                continue
            for p in range(2, Lz - 1):
                x, y = z[:p], z[p:]
                if x not in c or y not in c:
                    continue
                for k in (2, 3, 4):
                    if len(x) >= k and len(y) >= 6 - k:
                        for cat in site_index.get((x[-k:], y[:6 - k]), ()):
                            R.add((cat, x, y))
        return R

    def analyse(self):
        """Calcule le RAF maximal du réseau catalytique actuel et son expression."""
        c = self.counts
        R = self.network()
        self.last_network = R
        raf = max_raf(R, FOOD_SET)
        products = {x + y for _, x, y in raf} - FOOD_SET
        mass_poly = sum(v * len(s) for s, v in c.items() if len(s) >= 4) + 1e-9
        mass_raf = sum(c.get(z, 0) * len(z) for z in products)
        expr = mass_raf / mass_poly
        self.best_raf = raf
        self.best_expression = expr
        if len(raf) >= 2 and expr >= 0.05:
            self.raf_streak += 1
        else:
            self.raf_streak = 0
        return raf, expr

    def encapsulate(self, env: ReactorEnv, R: set):
        """Formation de vésicules et tentative d'encapsulation d'un réseau autocatalytique.

        Au-dessus de la concentration critique (plus élevée en eau salée), les amphiphiles
        s'assemblent en vésicules. Chaque vésicule enferme au hasard une petite fraction des
        polymères du réacteur (tirage binomial molécule par molécule). Les petites molécules
        de nourriture traversent la membrane. La vésicule devient une protocellule si les
        molécules qu'elle contient forment, à elles seules, un ensemble autocatalytique (RAF)
        d'au moins MIN_RAF réactions : elle peut alors croître et se diviser.

        Renvoie (RAF interne, séquences enfermées) pour la meilleure vésicule viable, ou None.
        """
        cvc = CVC_SALINE if env.saline else CVC_FRESH
        n_ves = min(int((self.lipids - cvc) // LIPIDS_PER_VESICLE), MAX_VESICLES)
        if n_ves <= 0 or not R or not self.counts:
            return None, 0
        rng = self.rng
        seqs = sorted(self.counts)
        n = np.array([self.counts[x] for x in seqs], dtype=np.int64)
        best = None
        for _ in range(n_ves):
            k = rng.binomial(n, VESICLE_FRACTION)
            inside = {x for x, v in zip(seqs, k) if v > 0} | FOOD_SET
            R_in = {r for r in R if r[0] in inside and r[1] in inside and r[2] in inside}
            if len(R_in) < MIN_RAF:
                continue
            raf = max_raf(R_in, FOOD_SET)
            if len(raf) >= MIN_RAF and (best is None or len(raf) > len(best[0])):
                best = (raf, sorted(inside - FOOD_SET, key=lambda x: (-self.counts.get(x, 0), x)))
        return best, n_ves

    def diversity(self):
        return len(self.counts)

    def longest(self):
        return max((len(s) for s in self.counts), default=0)


def max_raf(reactions, food):
    """Algorithme de Hordijk & Steel : plus grand sous-réseau RAF."""
    R = set(reactions)
    while True:
        closure = set(food)
        changed = True
        while changed:
            changed = False
            for (_, x, y) in R:
                z = x + y
                if z not in closure and x in closure and y in closure:
                    closure.add(z)
                    changed = True
        R2 = {r for r in R if r[0] in closure and r[1] in closure and r[2] in closure}
        if R2 == R:
            return R
        R = R2


@dataclass
class AbiogenesisEvent:
    time: float
    cell: int
    kind: str
    T: float
    raf_size: int
    sequences: list = field(default_factory=list)
    expression: float = 0.0     # part de la masse des polymères du réacteur tenue par le réseau
    n_vesicles: int = 0
    catalysts: list = field(default_factory=list)   # catalyseurs du réseau enfermé (vue rapprochée)


SITE_NAMES = {"vent": "source hydrothermale sous-marine", "pool": "mare volcanique",
              "shore": "rivage intertidal"}


class PrebioticWorld:
    def __init__(self, grid, rng, n_reactors, n_steps):
        self.grid = grid
        self.rng = rng
        self.laws = ChemicalLaws(rng)
        self.n_reactors = n_reactors
        self.n_steps = n_steps
        self.reactors: list[Reactor] = []
        self.first_raf_time = None
        self.first_vesicle_time = None
        self.max_length = 0
        self.total_reactor_time = 0

    def summary(self, n_mol=40):
        """État des réacteurs pour les vues rapprochées de la visionneuse (site, molécules) : sans tirage
        aléatoire, il ne change rien à la simulation. ``None`` sans réacteur."""
        if not self.reactors:
            return None
        out = []
        for r in self.reactors:
            raf = r.best_raf or set()
            cats = sorted({c for c, _, _ in raf})
            top = sorted(r.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n_mol]
            # les catalyseurs du réseau, rares mais essentiels, en plus des molécules les plus nombreuses
            listed = {q for q, _ in top}
            top += [(q, r.counts.get(q, 0)) for q in cats if q not in listed]
            saline = getattr(r, "saline", r.kind != "pool")
            cvc = CVC_SALINE if saline else CVC_FRESH
            out.append({
                "site": r.kind, "cellule": int(r.cell), "T": float(getattr(r, "T_env", r.T_site)),
                "amphiphiles": int(r.lipids), "seuil_vesicules": int(cvc),
                "vesicules": int(min(max((r.lipids - cvc) // LIPIDS_PER_VESICLE, 0), MAX_VESICLES)),
                "reseau": len(raf), "expression": float(r.best_expression), "catalyseurs": cats[:12],
                # [séquence, nombre, catalyseur du réseau, capable de catalyser]
                "molecules": [[q, int(v), q in cats, bool(self.laws.catalytic_sites(q))] for q, v in top],
                "n_molecules": int(sum(r.counts.values())),
                "plus_long": max((len(q) for q in r.counts), default=0)})
        main = max(range(len(out)), key=lambda i: (out[i]["reseau"], out[i]["vesicules"], out[i]["amphiphiles"]))
        return {"reacteurs": out, "principal": int(main), "premier_reseau": self.first_raf_time,
                "premieres_vesicules": self.first_vesicle_time}

    def candidate_sites(self, *, vents, ocean, land, T, precip, volcano_cells_subaerial, coast):
        out = []
        vc = np.flatnonzero((vents.ravel() > 0.5) & ocean.ravel())
        for c in vc:
            out.append((int(c), "vent", 1.0 + float(vents.ravel()[c])))
        Tf = T.ravel()
        for c in volcano_cells_subaerial:
            if land.ravel()[c] and precip.ravel()[c] > 0.2 and 255 < Tf[c] < 345:
                out.append((int(c), "pool", 1.5))
        sc = np.flatnonzero(coast.ravel() & (Tf > 268) & (Tf < 335))
        if sc.size > 40:
            sc = self.rng.choice(sc, 40, replace=False)
        for c in sc:
            out.append((int(c), "shore", 0.6))
        return out

    def env_for(self, r: Reactor, *, T, reductant, f_o2, uv):
        Tc = float(T.ravel()[r.cell])
        if r.kind == "vent":
            # le fluide hydrothermal se mélange à l'eau de mer : la source ne peut être plus
            # froide que l'océan qui l'entoure
            Tr = max(r.T_site, Tc + 15.0)
            # la serpentinisation des roches du plancher produit du H2 sur place,
            # même sous une atmosphère peu réductrice
            return ReactorEnv(T=Tr, energy=1.0, reductant=max(reductant, 0.6), oxidant=f_o2, wetdry=False,
                              mineral=True, saline=True)
        if r.kind == "pool":
            return ReactorEnv(T=Tc + 25.0, energy=0.5 + 0.5 * uv, reductant=reductant, oxidant=f_o2,
                              wetdry=True, mineral=True, saline=False)
        return ReactorEnv(T=Tc, energy=0.25 + 0.6 * uv * min(reductant, 1.0), reductant=reductant,
                          oxidant=f_o2, wetdry=True, mineral=False, saline=True)

    def step(self, t, dt, *, vents, ocean, land, T, precip, volcano_cells_subaerial, coast,
             reductant, f_o2, uv, liquid_water):
        rng = self.rng
        if not liquid_water:
            self.reactors = []
            return None, []
        if dt < 1.0:
            # pas court (visionneuse) : la chimie avance par tranches de 1 Ma, au même rythme qu'avec un pas de
            # 1 Ma ; sans cela chaque pas compterait pour au moins 1 Ma de chimie et la vie naîtrait d'autant
            # plus tôt que le pas est court
            owed = getattr(self, "_owed_myr", 0.0) + dt
            if owed < 1.0 - 1e-9:
                self._owed_myr = owed
                return None, []
            self._owed_myr = owed - 1.0
            dt = 1.0
        notes = []
        sites = self.candidate_sites(vents=vents, ocean=ocean, land=land, T=T, precip=precip,
                                     volcano_cells_subaerial=volcano_cells_subaerial, coast=coast)
        # un réacteur survit si un site du même type existe encore à proximité (les champs
        # hydrothermaux et les mares migrent lentement) ; sinon il s'éteint peu à peu
        near: dict[str, np.ndarray] = {}
        for kind in ("vent", "pool", "shore"):
            m = np.zeros(self.grid.size, dtype=bool)
            cells = [c for c, k, _ in sites if k == kind]
            if cells:
                m[np.asarray(cells, dtype=int)] = True
                m = self.grid.dilate(m.reshape(self.grid.shape), 2).ravel()
            near[kind] = m
        # un réacteur dont le site a changé de nature (plancher émergé, mare noyée) disparaît
        oc = ocean.ravel()
        ld = land.ravel()
        alive = []
        for r in self.reactors:
            valid = bool(oc[r.cell]) if r.kind == "vent" else (bool(ld[r.cell]) if r.kind == "pool" else True)
            if valid and (near[r.kind][r.cell] or rng.uniform() < 0.8):
                alive.append(r)
        self.reactors = alive
        # nouveaux réacteurs
        while len(self.reactors) < self.n_reactors and sites:
            w = np.array([s[2] for s in sites])
            k = int(rng.choice(len(sites), p=w / w.sum()))
            c, kind, _ = sites.pop(k)
            r = Reactor(c, kind, self.laws, rng, t)
            if kind == "vent":
                r.T_site = float(rng.uniform(320.0, 375.0))
            self.reactors.append(r)
        # chimie, puis formation de vésicules : la vie naît si une vésicule enferme, par hasard,
        # un réseau autocatalytique complet (aucun taux imposé : tout dépend des molécules présentes)
        best = None
        for r in self.reactors:
            env = self.env_for(r, T=T, reductant=reductant, f_o2=f_o2, uv=uv)
            r.T_env, r.saline = float(env.T), bool(env.saline)          # pour les vues rapprochées
            if env.T < 250.0 or env.T > 420.0:
                continue
            steps = int(self.n_steps * min(max(dt, 1.0), 10.0) / 5.0) + 1
            r.run(env, steps)
            self.total_reactor_time += steps
            raf, expr = r.analyse()
            self.max_length = max(self.max_length, r.longest())
            if len(raf) >= 2 and self.first_raf_time is None and expr >= 0.05:
                self.first_raf_time = t
                notes.append(f"Premier ensemble autocatalytique (RAF de {len(raf)} réactions) dans une "
                             f"{SITE_NAMES[r.kind]} : la chimie commence à s'auto-entretenir.")
            if len(raf) < MIN_RAF:
                continue
            cell_raf, n_ves = r.encapsulate(env, raf)
            if n_ves > 0 and self.first_vesicle_time is None:
                self.first_vesicle_time = t
                notes.append(f"Premières vésicules : des molécules amphiphiles s'assemblent en petites bulles "
                             f"dans une {SITE_NAMES[r.kind]}.")
            if cell_raf is not None and (best is None or len(cell_raf[0]) > len(best[1][0])):
                best = (r, cell_raf, env, expr, n_ves)
        if best is not None:
            r, (raf, inside), env, expr, n_ves = best
            ev = AbiogenesisEvent(time=t, cell=r.cell, kind=r.kind, T=env.T, raf_size=len(raf),
                                  sequences=inside[:12], expression=float(expr), n_vesicles=n_ves,
                                  catalysts=sorted({c for c, _, _ in raf}))
            return ev, notes
        return None, notes

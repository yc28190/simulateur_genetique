"""Tests de la génétique des populations : taille efficace, fixation, tunnel stochastique, gènes silencieux."""

import numpy as np

from simulateur import genetics as gen
from simulateur.popgen import (drift_factor, effective_size, establishment_probability, substitution_factor,
                               tunnel_rate)


def test_taille_efficace_selon_la_masse():
    ne = effective_size(np.array([1e-15, 1e-12, 1e-4, 10.0]))
    assert 1e8 <= ne[0] <= 1e9                 # procaryotes
    assert 1e7 <= ne[1] <= 2e8                 # eucaryotes unicellulaires
    assert 1e5 <= ne[2] <= 2e6                 # petits invertébrés
    assert 1e4 <= ne[3] <= 1e5                 # vertébrés
    assert effective_size(1e-15, N=1000) == 1000.0      # jamais plus que l'effectif réel


def test_substitution_neutre_quasi_neutre_et_avantagee():
    Ne, N = 1e8, 1e20
    # neutre : la substitution se fait au taux de mutation (K/μ = 1), quel que soit N
    assert abs(float(substitution_factor(0.0, Ne, N)) - 1.0) < 1e-6
    # un coût d'un dix-milliardième est invisible à la sélection quand Ne = 10⁸ : quasi neutre
    assert float(substitution_factor(-1e-10, Ne, N)) > 0.9
    # un coût d'un millionième est purgé chez un microbe (Ne = 10⁸)…
    assert float(substitution_factor(-1e-6, Ne, N)) < 1e-50
    # …mais pas chez un grand animal (Ne = 10⁴)
    assert float(substitution_factor(-1e-6, 1e4, 1e6)) > 0.9
    # avantagée et visible : N mutants, chacun s'établit avec ≈ 2s
    k = float(substitution_factor(0.01, Ne, N))
    assert 0.9 < k / (N * 2 * 0.01) < 1.1
    assert abs(float(establishment_probability(0.01, 1e9)) - (1 - np.exp(-0.02))) < 1e-9
    # f(Ne s) de Kimura : moins de substitutions pour une mutation légèrement nuisible
    assert float(drift_factor(-1e-8, 1e8)) < 1.0 < float(drift_factor(1e-8, 1e8))


def _wright_fisher_wait(N, mu1, mu2, s1, s2, rng, tmax=100000):
    n = np.array([N, 0, 0])
    w = np.array([1.0, 1.0 + s1, 1.0 + s2])
    for t in range(tmax):
        p = n * w
        p = p / p.sum()
        q = np.array([p[0] * (1 - mu1), p[0] * mu1 + p[1] * (1 - mu2), p[1] * mu2 + p[2]])
        n = rng.multinomial(N, q)
        if n[2] >= N // 2:
            return t
    return tmax


def test_tunnel_stochastique_contre_wright_fisher():
    """Le taux de franchissement d'un col prédit (Iwasa, Michor, Nowak 2004) est celui d'une population simulée."""
    rng = np.random.default_rng(3)
    N, mu1, mu2, s1, s2 = 2000, 1e-3, 1e-3, -0.03, 0.1
    waits = [_wright_fisher_wait(N, mu1, mu2, s1, s2, rng) for _ in range(40)]
    sweep = 2 * np.log(N * s2) / s2
    simulated = 1.0 / (np.mean(waits) - sweep)
    predicted = float(tunnel_rate(N, mu1, s1, mu2, s2, N))
    assert 0.6 < simulated / predicted < 1.6


def test_genes_silencieux_et_activite_secondaire():
    from simulateur.biochem import ACTIVE_MIN, Biochemistry
    bc = Biochemistry(np.random.default_rng(0))
    a = bc.gene_activity(bc.motifs)
    # une enzyme catalyse faiblement les réactions de sa famille, pas celles d'une autre famille
    ps_a, ps_b, phago = bc.idx["photosystème_a"], bc.idx["photosystème_b"], bc.idx["phagocytose"]
    assert 1e-6 < a[ps_a, ps_b] <= 2 * ACTIVE_MIN          # faible : au plus le bord du rayon
    assert a[ps_a, phago] == 0.0
    # un gène silencieux n'a aucune activité et coûte presque rien ; le réexprimer rend sa fonction
    g = gen.Genome(np.zeros(gen.N_TRAITS, np.uint16), bc.motifs[[ps_a]].copy())
    g2 = gen.apply_mutation(g, ("silence", 0))
    ph = gen.decode([g, g2], bc)
    assert ph["comp"][0, ps_a] == 1.0 and ph["comp"][1, ps_a] == 0.0
    assert ph["n_genes"][1] == 0 and ph["n_silent"][1] == 1
    g3 = gen.apply_mutation(g2, ("activate", 0))
    assert gen.decode([g3], bc)["comp"][0, ps_a] == 1.0
    assert g2.key() != g.key() and g3.key() == g.key()
    # une paire de mutations s'applique dans l'ordre
    g4 = gen.apply_mutation(g, ("pair", ("dupgene", 0), ("silence", 1)))
    assert g4.n_genes == 2 and g4.n_silent == 1


def test_le_tunnel_franchit_un_col_d_organe():
    """Une ébauche d'organe inutile seule (coût) suivie d'un réglage qui la rend utile : la paire passe."""
    from simulateur.popgen import tunnel_lifetime
    # premier pas légèrement nuisible, second avantageux : le taux croît avec N et diminue avec |s₁|
    r1 = float(tunnel_rate(1e20, 1e-6, -1e-3, 1e-6, 0.01, 1e8))
    r2 = float(tunnel_rate(1e20, 1e-6, -1e-2, 1e-6, 0.01, 1e8))
    assert r1 > 5 * r2
    # premier pas neutre : la durée de vie de sa descendance est bornée (√(μ₂ π₂), puis Ne)
    T = float(tunnel_lifetime(0.0, 1e-6, 0.02, 1e8))
    assert 1e3 < T < 1e5


def test_enzymes_en_serie_sans_plateau():
    """Le flux d'une chaîne d'enzymes vaut n / Σ 1/a_i : améliorer n'importe laquelle l'augmente, même quand
    deux enzymes sont exactement aussi faibles l'une que l'autre (plus de plateau à franchir par paire)."""
    from simulateur.biochem import Biochemistry
    bc = Biochemistry(np.random.default_rng(0))
    ox = bc.oxygenic
    w, ps_a, ps_b = bc.idx["transporteur_H2O"], bc.idx["photosystème_a"], bc.idx["photosystème_b"]
    comp = np.zeros((4, bc.n_components), np.float32)
    comp[:, ps_a] = 1.0
    comp[:, [w, ps_b]] = [[0.25, 0.25], [0.33, 0.25], [0.25, 0.33], [0.0, 1.0]]
    r = bc.reaction_activity(comp)[:, ox]
    assert abs(r[0] - 3 / (1 + 4 + 4)) < 1e-6
    assert r[1] > r[0] and r[2] > r[0]                   # chacune compte
    assert r[3] == 0.0                                  # il en manque une : rien
    full = np.ones((1, bc.n_components), np.float32)
    assert abs(bc.reaction_activity(full)[0, ox] - 1.0) < 1e-6
    # jamais moins que la plus faible, jamais plus que n fois celle-ci
    rng = np.random.default_rng(1)
    c = rng.uniform(0.01, 1.0, size=(50, bc.n_components)).astype(np.float32)
    R = bc.reaction_activity(c)
    plain = [k for k in range(bc.n_reactions) if not bc.single_ps[k] and bc.reactions[k].donor != "org"]
    assert ox in plain
    for k in plain:
        a = c[:, bc.req[k]]
        assert np.all(R[:, k] >= a.min(axis=1) * 0.999)
        assert np.all(R[:, k] <= a.min(axis=1) * bc.req[k].sum() * 1.001)


def test_tirage_defensif_des_premieres_mutations_sans_biais():
    """Premières mutations d'un col : aucune éligible n'est oubliée (part uniforme), et la somme pondérée par
    1 / (K q) estime sans biais la somme sur toutes les éligibles, même quand leurs taux diffèrent de 10 ordres
    de grandeur."""
    from simulateur.popgen import tunnel_first_proposal
    rng = np.random.default_rng(7)
    n, K, Ne = 60, 6, 1e8
    rate1 = 10.0 ** rng.uniform(-20, -10, n)
    s1 = rng.choice([0.0, -1e-9, -1e-4, -0.05, -0.3, 1e-3], n)
    q, ok = tunnel_first_proposal(rate1, s1, Ne, 0.1, 0.5)
    assert ok.sum() > 10 and not ok[s1 <= -0.1].any() and not ok[s1 > 1.0 / Ne].any()
    assert abs(q.sum() - 1.0) < 1e-12 and np.all(q[~ok] == 0.0)
    assert np.all(q[ok] >= 0.5 / ok.sum() * (1 - 1e-12))
    # une seconde mutation très avantageuse derrière une première de taux minuscule : f grand là où q est petit
    f = np.where(ok, rng.uniform(0.0, 1.0, n), 0.0)
    f[np.flatnonzero(ok)[np.argmin(rate1[ok])]] = 50.0
    est = [float((f[j] / (K * q[j])).sum()) for j in (rng.choice(n, size=K, p=q) for _ in range(20000))]
    assert abs(np.mean(est) / f.sum() - 1.0) < 0.03


def test_avantage_mesure_par_rapport_au_parent():
    """Un mutant identique à son parent a un avantage nul ; un mutant moins bien adapté, un avantage négatif.
    Le phénotype d'un mutant reconstruit à partir de la table d'activité du parent est celui du génome décodé."""
    from simulateur.biosphere import Biosphere
    from simulateur.grid import SphericalGrid
    from simulateur.mutations import GState, Move
    from simulateur.names import NameGenerator
    from tests.test_vie import _area, _env
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(3), NameGenerator(np.random.default_rng(4)))
    bio.set_cell_area(_area(g))
    env = _env(g)
    bio.seed(0.0, 0, "vent", 330.0, ["ABBA", "BAAB"], env)
    for k in range(30):
        bio.step_realtime(k / 52.0, 1.0 / 52.0, env, _area(g))
    ctx = bio._context(env)
    bio._eff = bio._efficiency(bio.phenotypes(), ctx)
    hv = bio._equilibrate(ctx, env, n=2)
    gbar = hv["B_next"].astype(np.float64).sum(axis=0) / np.maximum(hv["B_prev"].astype(np.float64).sum(axis=0),
                                                                     1e-300)
    N = bio.individuals(_area(g))
    p = int(np.argmax(N.sum(axis=1)))
    cc = np.argsort(-N[p])[:3]
    g0 = bio.genomes[p]
    st0 = GState.of(g0, bio.biochem)
    # même génome, mais une température optimale très éloignée de celle de la planète (300 K)
    worse = g0.traits.copy()
    t_opt = float(gen.decode_traits(g0.traits[None, :])["T_opt"][0])
    target = 395.0 if t_opt < 320.0 else 240.0
    worse[gen.T_OPT] = gen.gray_encode((target - 240.0) / 160.0)
    same = Move(("traits", g0.traits), 1.0, ("trait", 0), g0.traits, st0.comp, g0.n_expressed, g0.n_silent,
                g0.modules)
    bad = Move(("traits", worse), 1.0, ("trait", gen.T_OPT), worse, st0.comp, g0.n_expressed, g0.n_silent,
               g0.modules)
    s = bio._fitness(bio._moves_arrays([same, bad]), cc, ctx, hv, gbar, p)
    assert np.all(np.abs(s[0]) < 1e-5)
    assert np.all(s[1] < 0.0)

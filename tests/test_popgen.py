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

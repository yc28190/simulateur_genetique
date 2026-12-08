"""Tests de la chimie prébiotique, de la génétique et de la biosphère."""

import numpy as np

from simulateur import genetics as gen
from simulateur.biosphere import BioEnv, Biosphere
from simulateur.grid import SphericalGrid
from simulateur.names import NameGenerator
from simulateur.prebiotic import FOOD_SET, ChemicalLaws, max_raf


def test_max_raf_reseau_simple():
    # c1 = AAB+ABA catalyse sa propre formation et celle de c2 : RAF
    c1 = "AAB" + "ABA"
    r1 = (c1, "AAB", "ABA")
    # réaction catalysée par une molécule jamais produite : éliminée
    r2 = ("BBBBBBB", "BA", "BB")
    raf = max_raf({r1, r2}, FOOD_SET)
    assert raf == {r1}


def test_max_raf_vide_sans_catalyseur_produit():
    r = ("ABABABAB", "AB", "AB")
    assert max_raf({r}, FOOD_SET) == set()


def test_lois_chimiques_deterministes():
    a = ChemicalLaws(np.random.default_rng(1))
    b = ChemicalLaws(np.random.default_rng(1))
    seqs = ["".join(np.random.default_rng(k).choice(["A", "B"], 10)) for k in range(200)]
    assert [a.catalytic_sites(s) for s in seqs] == [b.catalytic_sites(s) for s in seqs]
    assert any(a.catalytic_sites(s) for s in seqs)


def test_genetique_activite_et_mutation():
    rng = np.random.default_rng(0)
    bc = gen.Biochemistry(rng)
    g = np.zeros((1, gen.N_LOCI), dtype=np.uint16)
    g[0, gen.CHEMO] = bc.motifs[gen.CHEMO]
    act = bc.activities(g)
    assert act[0, gen.CHEMO] == 1.0
    g2 = gen.mutate(g[0], rng, 3, p_dup=0.0)
    assert 1 <= gen.hamming(g[0], g2) <= 3
    ph = gen.decode(g, bc)
    assert 240.0 <= ph["T_opt"][0] <= 400.0
    # les deux photosystèmes et l'oxydase sont des enzymes homologues
    assert gen.hamming(np.array([bc.motifs[gen.PS1]]), np.array([bc.motifs[gen.PS2]])) == 6


def _env(g, T=300.0):
    n = g.size
    ocean = np.ones(n, dtype=bool)
    vents = np.zeros(n)
    vents[::50] = 1.0
    return BioEnv(T=np.full(n, T), ocean=ocean, land=~ocean, sea_ice=np.zeros(n), snow=np.zeros(n),
                  insolation=np.full(n, 340.0), precip=np.ones(n), vents=vents, upwelling=np.full(n, 0.3),
                  coast=np.zeros(n), f_o2=0.0, p_h2=1e-3, uv=1.0, weathering_rel=1.0, h2_supply=1e19,
                  reductant=1.0)


def test_selection_naturelle_favorise_le_mieux_adapte():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(3), NameGenerator(np.random.default_rng(4)), mutants_per_myr=0)
    env = _env(g, T=300.0)
    base = np.zeros(gen.N_LOCI, dtype=np.uint16)
    base[gen.CHEMO] = bio.biochem.motifs[gen.CHEMO]
    base[gen.T_WIDTH] = gen.gray_encode(0.2)
    good, bad = base.copy(), base.copy()
    good[gen.T_OPT] = gen.gray_encode((300.0 - 240.0) / 160.0)   # adapté à 300 K
    bad[gen.T_OPT] = gen.gray_encode((340.0 - 240.0) / 160.0)    # mal adapté
    b = np.full(g.size, 0.01, dtype=np.float32)
    bio._add_strain(good, b.copy(), 0.0, None)
    bio._add_strain(bad, b.copy(), 0.0, None)
    bio.alive = True
    for k in range(10):
        bio.step(5.0 * (k + 1), 5.0, env)
    tot = bio.B.sum(axis=1)
    winner = bio.genomes[int(np.argmax(tot))]
    assert winner[gen.T_OPT] == good[gen.T_OPT]


def test_catastrophe_et_sterilisation():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(5), NameGenerator(np.random.default_rng(6)))
    env = _env(g)
    bio.seed(0.0, 0, "vent", 330.0, ["ABBA", "BAAB"], env)
    for k in range(8):
        bio.step(5.0 * (k + 1), 5.0, env)
    n0 = bio.genomes.shape[0]
    assert n0 > 1
    bio.catastrophe(50.0, 0.5)
    assert bio.genomes.shape[0] >= 1
    bio.sterilize(60.0)
    assert bio.genomes.shape[0] == 0


def test_premiere_cellule_rejoint_un_habitat():
    # le site d'origine a émergé et gelé : la protocellule doit s'installer dans l'océan voisin
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(5), NameGenerator(np.random.default_rng(6)))
    env = _env(g)
    site = 30
    env.ocean[site] = False
    env.land[site] = True
    env.vents[site] = 0.0
    env.T[site] = 175.0
    bio.seed(0.0, site, "vent", 330.0, ["ABBA", "BAAB"], env)
    cell = int(np.argmax(bio.B[0]))
    assert cell != site and env.ocean[cell]
    bio.step(2.0, 2.0, env)
    assert bio.alive and bio.genomes.shape[0] >= 1


def test_vesicules_et_encapsulation():
    from simulateur.prebiotic import CVC_SALINE, Reactor, ReactorEnv
    laws = ChemicalLaws(np.random.default_rng(1))
    r = Reactor(0, "vent", laws, np.random.default_rng(2), 0.0)
    # réseau autocatalytique de 3 réactions : chaque catalyseur est produit par le réseau
    R = {("ABBAAB", "AB", "BA"), ("ABBABA", "ABBA", "AB"), ("ABBA", "ABBA", "BA")}
    r.counts = {"AB": 2000, "BA": 2000, "ABBA": 800, "ABBAAB": 600, "ABBABA": 600}
    env = ReactorEnv(T=330.0, energy=1.0, reductant=1.0, oxidant=0.0, wetdry=False, mineral=True, saline=True)
    r.lipids = CVC_SALINE - 10          # sous la concentration critique : pas de vésicule
    best, n_ves = r.encapsulate(env, R)
    assert n_ves == 0 and best is None
    r.lipids = CVC_SALINE + 2000        # vésicules : l'une d'elles enferme le réseau complet
    best, n_ves = r.encapsulate(env, R)
    assert n_ves > 0 and best is not None and len(best[0]) == 3


def test_etablissement_des_mutants():
    p = Biosphere.establishment_probability(np.array([0.5, 0.95, 1.0, 1.2, 2.0]))
    assert p[0] < 1e-6 and p[1] < p[2]          # désavantagé : presque jamais
    assert abs(p[3] - 0.313) < 0.01             # processus de branchement (≈ 2s pour s petit)
    assert p[4] > 0.75


def test_premier_genome_issu_de_la_chimie():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(5), NameGenerator(np.random.default_rng(6)))
    seqs = ["AABBAB", "BABAAB", "ABBBAA"]
    bio.seed(0.0, 0, "vent", 330.0, seqs, _env(g), expression=0.3)
    ref = gen.genome_from_sequences(seqs, np.random.default_rng(0))
    for k in gen.ENZYMES:          # aucun gène d'enzyme n'est placé près de sa forme fonctionnelle
        assert bio.genomes[0][k] == ref[k]

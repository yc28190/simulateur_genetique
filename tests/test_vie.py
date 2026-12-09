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


def test_biochimie_planetaire():
    from simulateur.biochem import Biochemistry
    bc = Biochemistry(np.random.default_rng(0))
    names = {r.name for r in bc.reactions}
    # la chimie redox donne les grands métabolismes ; casser l'eau demande deux photosystèmes
    assert {"méthanogenèse", "respiration aérobie", "photosynthèse oxygénique", "fermentation"} <= names
    oxy = bc.reactions[bc.oxygenic]
    assert bc.idx["photosystème_b"] in oxy.components
    assert bc.idx["photosystème_b"] not in bc.reactions[bc.code[("photo", "S", None)]].components
    # une séquence au hasard n'est presque jamais une enzyme ; la cible exacte est pleinement active
    rnd = np.random.default_rng(1).integers(0, 2 ** 63, size=(500, 2), dtype=np.uint64)
    assert (bc.gene_activity(rnd) == 0).all()
    assert bc.gene_activity(bc.motifs[3:4])[0, 3] == 1.0
    assert all(1e-30 < bc.hit_probability(c) < 1e-15 for c in range(bc.n_components))
    # deux planètes ont des biochimies différentes
    other = Biochemistry(np.random.default_rng(5))
    assert not np.array_equal(bc.motifs, other.motifs)


def test_genome_variable():
    g = gen.genome_from_sequences(["ABBA", "BAAB", "AABBA"], np.random.default_rng(0))
    assert g.n_genes == 4 and len(set(map(tuple, g.genes.tolist()))) == 4
    h = gen.Genome(g.traits.copy(), np.vstack([g.genes, g.genes[:1]]))
    assert h.n_genes == 5 and gen.distance(g, h) > 0
    assert gen.Genome(g.traits.copy(), g.genes[::-1].copy()).key() == g.key()   # l'ordre n'importe pas


def _env(g, T=300.0):
    n = g.size
    ocean = np.ones(n, dtype=bool)
    vents = np.zeros(n)
    vents[::50] = 1.0
    return BioEnv(T=np.full(n, T), ocean=ocean, land=~ocean, sea_ice=np.zeros(n), snow=np.zeros(n),
                  insolation=np.full(n, 340.0), precip=np.ones(n), vents=vents, upwelling=np.full(n, 0.3),
                  coast=np.zeros(n), f_o2=0.0, p_h2=1e-3, uv=1.0, weathering_rel=1.0, h2_supply=1e19,
                  reductant=1.0, p_co2=1e-2, p_ch4=1e-4)


def _area(g):
    return g.weights.ravel() * 4 * np.pi * 6.371e6 ** 2


def test_selection_naturelle_favorise_le_mieux_adapte():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(3), NameGenerator(np.random.default_rng(4)))
    bio.set_cell_area(_area(g))
    env = _env(g, T=300.0)
    bc = bio.biochem
    # deux fermenteurs identiques, sauf leur température optimale
    genes = bc.motifs[[bc.idx["fermentation"]]].copy()
    traits = np.zeros(gen.N_TRAITS, dtype=np.uint16)
    traits[gen.T_WIDTH] = gen.gray_encode(0.2)
    traits[gen.HETERO] = gen.gray_encode(0.3)
    good, bad = traits.copy(), traits.copy()
    good[gen.T_OPT] = gen.gray_encode((300.0 - 240.0) / 160.0)   # adapté à 300 K
    bad[gen.T_OPT] = gen.gray_encode((340.0 - 240.0) / 160.0)    # mal adapté
    b = np.full(g.size, 0.01, dtype=np.float32)
    bio._add_strain(gen.Genome(good, genes.copy()), b.copy(), 0.0, None)
    bio._add_strain(gen.Genome(bad, genes.copy()), b.copy(), 0.0, None)
    bio.alive = True
    for k in range(40):
        bio.step_realtime(0.01 * k, 1.0 / 12.0, env, _area(g))
    tot = bio.B.sum(axis=1)
    winner = bio.genomes[int(np.argmax(tot))]
    assert winner.traits[gen.T_OPT] == good[gen.T_OPT]


def test_catastrophe_et_sterilisation():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(5), NameGenerator(np.random.default_rng(6)))
    bio.set_cell_area(_area(g))
    env = _env(g)
    bio.seed(0.0, 0, "vent", 330.0, ["ABBA", "BAAB"], env)
    for k in range(60):
        bio.step_realtime(k / 52.0, 1.0 / 52.0, env, _area(g))
    for k in range(5):
        bio.step_stable(2.0 + k, 1e6, env, _area(g))
    assert bio.alive and len(bio.genomes) >= 1
    bio.catastrophe(50.0, 0.5)
    assert len(bio.genomes) >= 1
    bio.sterilize(60.0)
    assert len(bio.genomes) == 0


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
    bio.step_stable(2.0, 1e6, env, _area(g))
    assert bio.alive and len(bio.genomes) >= 1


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


def test_fixation_des_mutants():
    u = Biosphere.fixation_probability(np.array([0.1, 0.01, 0.0, -0.01]), np.array([1e20, 1e20, 1e6, 1e20]))
    assert abs(u[0] - (1 - np.exp(-0.2))) < 1e-6    # ≈ 2s pour un mutant avantagé
    assert abs(u[2] - 1e-6) < 1e-12                 # 1/N pour un mutant neutre
    assert u[3] < 1e-100                            # presque jamais pour un mutant désavantagé


def test_premier_genome_issu_de_la_chimie():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(5), NameGenerator(np.random.default_rng(6)))
    seqs = ["AABBAB", "BABAAB", "ABBBAA"]
    bio.seed(0.0, 0, "vent", 330.0, seqs, _env(g), expression=0.3)
    ref = gen.genome_from_sequences(seqs, np.random.default_rng(0))
    # les gènes viennent des polymères, sans aucune activité enzymatique
    assert np.array_equal(bio.genomes[0].genes, ref.genes)
    assert (bio.biochem.gene_activity(bio.genomes[0].genes) == 0).all()


# ============================================================ étape 3 : corps, prédation, lignées, individus
def _aerobe(bc, cell_size=0.0, colony=0.0, adhesin=True):
    """Génome d'un organisme qui respire la matière organique avec l'oxygène."""
    traits = np.zeros(gen.N_TRAITS, dtype=np.uint16)
    traits[gen.T_OPT] = gen.gray_encode(60.0 / 160.0)
    traits[gen.T_WIDTH] = gen.gray_encode(0.5)
    traits[gen.O2_TOL] = gen.gray_encode(1.0)
    traits[gen.CELL_SIZE] = gen.gray_encode(cell_size)
    traits[gen.COLONY] = gen.gray_encode(colony)
    comps = ["transporteur_org", "réductase_O2"] + (["adhésine"] if adhesin else [])
    return gen.Genome(traits, bc.motifs[[bc.idx[c] for c in comps]].copy())


def test_plan_du_corps():
    from simulateur.biochem import Biochemistry
    bc = Biochemistry(np.random.default_rng(0))
    ph = gen.decode([_aerobe(bc), _aerobe(bc, colony=1.0, adhesin=False), _aerobe(bc, cell_size=0.6, colony=1.0),
                     _aerobe(bc, cell_size=1.0)], bc)
    # une bactérie ; une grappe sans adhésine (≤ ~2⁷ cellules) ; un grand corps avec adhésine ; une grande cellule
    assert ph["n_cells"][0] == 1.0 and 1e-16 < ph["mass"][0] < 1e-15
    assert 16 < ph["n_cells"][1] <= 2 ** 8
    assert ph["n_cells"][2] > 1e12 and ph["mass"][2] > 1e2
    assert ph["n_cells"][3] == 1.0 and ph["cell_radius"][3] > 20e-6


def test_limite_de_diffusion_et_oxygene():
    from simulateur.biochem import Biochemistry
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(3), NameGenerator(np.random.default_rng(4)))
    bc = bio.biochem
    ph = gen.decode([_aerobe(bc), _aerobe(bc, cell_size=0.3, colony=0.6)], bc)   # une bactérie, un corps de ~2 mm
    assert 1e-7 < ph["mass"][1] < 1e-2
    out = {}
    for f_o2 in (0.002, 0.21):
        env = _env(g)
        env.f_o2 = f_o2
        eff = bio._efficiency(ph, bio._context(env))
        out[f_o2] = eff["e_org"][:, 0] / max(float(eff["e_org"][0, 0]), 1e-30)
    # un gros corps est limité par la diffusion de l'O2 jusqu'à son centre, bien moins quand l'O2 abonde
    assert out[0.002][1] < 0.5
    assert out[0.21][1] > 2.0 * out[0.002][1]


def test_predation_selon_la_taille():
    w = Biosphere.prey_window(np.array([-1.0, 0.0, 1.0, 3.0, 8.0]))
    assert w[0] == 0.0 and w[1] < 0.05 and w[3] > 0.99 and w[4] < 1e-3 and w[2] > w[1]
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(3), NameGenerator(np.random.default_rng(4)))
    bc = bio.biochem
    prey = _aerobe(bc)
    pred = _aerobe(bc, cell_size=0.9)                  # ≈ 1000 fois plus lourd
    pred.genes = np.vstack([pred.genes, bc.motifs[[bc.phago]]])
    ph = gen.decode([prey, pred], bc)
    env = _env(g)
    env.f_o2 = 0.21
    eff = bio._efficiency(ph, bio._context(env))
    B = np.full((2, g.size), 0.1, dtype=np.float32)
    res = bio._predation(B, eff)
    # le petit est mangé ; le grand ne l'est presque pas (un peu de cannibalisme entre prédateurs)
    assert (res["eaten"][0] > 0).all() and (res["eaten"][1] < 0.1 * res["eaten"][0]).all()
    assert (res["gain"][1] > 0).all() and (res["gain"][1] <= res["eaten"][0]).all()


def test_premiere_population_individu_par_individu_et_lignees():
    g = SphericalGrid(12, 24)
    bio = Biosphere(g, np.random.default_rng(7), NameGenerator(np.random.default_rng(8)))
    bio.set_cell_area(_area(g))
    env = _env(g)
    bio.seed(0.0, 0, "vent", 330.0, ["ABBABA", "BAABAB", "AABBBA"], env, expression=0.4)
    fs = bio.founding_story
    assert fs is not None and len(fs["lines"]) >= 3 and fs["hours"] > 0
    if not bio.alive:
        return                                          # la première population peut s'éteindre
    N = bio.individuals(_area(g)).sum()
    assert N >= 1000                                    # quelques milliers de cellules, comptées une à une
    for k in range(6):
        bio.step_realtime(k / 12.0 * 1e-6, 1.0 / 12.0, env, _area(g))
    for k in range(3):
        bio.step_stable(1e-5 + k, 1e6, env, _area(g))
    book = bio.lineages
    assert len(book) >= len(bio.genomes)
    for lid in bio.strain_lineage:
        path = book.ancestry(lid)
        assert book.kind[path[0]] == "origine" and path[-1] == lid
        assert all(book.parent[b] == a for a, b in zip(path, path[1:]))
    gg = bio.genealogy(0)
    assert gg["n_mutations"] == len(gg["path"]) - 1
    from simulateur.individuals import biography
    b = biography(bio, int(np.argmax(bio.B.sum(axis=1))), env, np.random.default_rng(0), 4.0)
    assert b is not None and b["lines"][0][1].startswith("Naissance") and "Fin" in b["lines"][-1][1]

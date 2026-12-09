"""Individus : la première population cellule par cellule, et des vies d'individus suivies.

**Première population.** La première cellule vivante et ses descendantes sont simulées une à une :
chaque cellule accumule de l'énergie, se divise quand elle a doublé, peut mourir. À chaque division, ses
deux filles reçoivent des mutations **tirées au hasard** dans tout leur génome (un bit quelconque d'un
trait ou d'un gène, une duplication ou une perte de gène) avec le taux de mutation de la lignée. On
suit ainsi les premières générations de la vie jusqu'à quelques milliers de cellules, puis la
population passe au modèle par génotypes (``Biosphere``).

**Biographies.** Pour un organisme donné, on suit un individu de sa naissance à sa mort dans son vrai
environnement : croissance (modèle ontogénétique de West, dm/dt ∝ m^¾ (1 − (m/M)^¼)), reproduction,
dérive avec les courants marins et dispersion active, risques de prédation (selon sa taille et les
prédateurs présents dans sa région), stress du milieu.
"""

from __future__ import annotations

import numpy as np

from . import genetics as gen
from .lineage import describe_mutation

HOURS_PER_YEAR = 8766.0


def format_duration(hours: float) -> str:
    if hours < 48:
        return f"{hours:.0f} h" if hours >= 1 else f"{hours * 60:.0f} min"
    days = hours / 24.0
    if days < 60:
        return f"{days:.0f} jours"
    years = hours / HOURS_PER_YEAR
    if years < 2:
        return f"{days / 30.4:.0f} mois"
    return f"{years:.0f} ans" if years < 100 else f"{years:.3g} ans"


def place(bio, cell) -> str:
    g = bio.grid
    i, j = divmod(int(cell), g.nlon)
    lat = float(g.lat_deg[i])
    lon = float(g.lon_deg[j])
    lon = lon - 360.0 if lon > 180.0 else lon
    return f"{abs(lat):.0f}°{'N' if lat >= 0 else 'S'} {abs(lon):.0f}°{'E' if lon >= 0 else 'O'}"


# ======================================================================= première population
def _mutate_random(genome: gen.Genome, n_mut: int, rng, P_DUP: float, P_DEL: float):
    """Applique n_mut mutations tirées au hasard ; renvoie (génome, liste de « make » pour les décrire)."""
    g = genome.copy()
    makes = []
    for _ in range(n_mut):
        u = rng.uniform()
        if u < P_DUP and g.n_genes:
            i = int(rng.integers(g.n_genes))
            new = g.genes[i].copy()
            g = gen.Genome(g.traits.copy(), np.vstack([g.genes, new[None, :]]), g.modules.copy())
            makes.append(("add", new, "dup", None))
            continue
        if u < P_DUP + P_DEL and g.n_genes > 1:
            i = int(rng.integers(g.n_genes))
            makes.append(("del", i, g.genes[i].copy()))
            g = gen.Genome(g.traits.copy(), np.delete(g.genes, i, axis=0), g.modules.copy())
            continue
        nb_tr = gen.N_TRAITS * gen.LOCUS_BITS
        b = int(rng.integers(nb_tr + g.n_genes * gen.GENE_BITS))
        if b < nb_tr:
            tr = g.traits.copy()
            tr[b // gen.LOCUS_BITS] ^= np.uint16(1 << (b % gen.LOCUS_BITS))
            g = gen.Genome(tr, g.genes.copy(), g.modules.copy())
            makes.append(("traits", tr))
        else:
            b -= nb_tr
            i, k = divmod(b, gen.GENE_BITS)
            genes = g.genes.copy()
            word, bit = divmod(k, 64)
            genes[i, word] ^= np.uint64(1) << np.uint64(bit)
            g = gen.Genome(g.traits.copy(), genes, g.modules.copy())
            makes.append(("point", i))
    return g, makes


def found_population(bio, g0: gen.Genome, cell: int, env, t: float, rng, sid0: int, lid0: int,
                     max_cells: int = 4096, max_hours: float = 24 * 120.0):
    """Simule la première population individu par individu ; renvoie (génomes, effectifs, lignées, récit)."""
    from .biosphere import P_DEL, P_DUP     # import tardif (dépendance circulaire)
    bc = bio.biochem
    ctx = bio._ctx_cells(bio._context(env), np.array([cell]))
    genomes = [g0.copy()]
    lids = [lid0]
    keys = {g0.key(): 0}
    info = []                                   # (énergie disponible > 0, temps de génération [h], μ)

    def characterize(g):
        ph = gen.decode([g], bc)
        eff = bio._efficiency(ph, ctx)
        e_tot = sum(float(eff["e_" + ch][0, 0]) for ch in bc.channels + ["part"])
        tg = float(bio.generation_time_yr(ph["mass"])[0]) * HOURS_PER_YEAR
        mu = float(bio.mutation_rate(ph["mutrate"])[0])
        return (e_tot, tg, mu, ph)

    info.append(characterize(g0))
    story = []
    e0, tg0, mu0, _ = info[0]
    story.append((0.0, f"La première cellule naît à {place(bio, cell)}. Elle tire son énergie de ce que son "
                       f"réseau chimique transforme ({'assez pour vivre' if e0 > 0 else 'trop peu pour vivre'}) ; "
                       f"il lui faudrait environ {format_duration(tg0)} pour doubler et se diviser."))
    geno = np.array([0], dtype=np.int64)
    energy = np.array([0.5])
    born = np.array([0.0])
    focal = 0
    focal_gen = 0
    dt = tg0 / 10.0
    h = 0.0
    n_div_total = 0
    n_death_total = 0
    logged_sizes = {8, 64, 512}
    while h < max_hours and 0 < geno.size < max_cells:
        h += dt
        e_tot = np.array([info[k][0] for k in geno])
        tg = np.array([info[k][1] for k in geno])
        viable = e_tot > 0
        # mortalité : accidents et lyse (≈ 3 % par génération), faim si aucune énergie
        hz = (0.03 + 2.0 * ~viable) / tg
        dead = rng.uniform(size=geno.size) < -np.expm1(-hz * dt)
        energy = energy + viable * dt / tg * np.clip(1.0 + 0.2 * rng.standard_normal(geno.size), 0.3, None)
        if dead[focal]:
            story.append((h, f"Après {format_duration(h - born[focal])} de vie, la cellule suivie meurt "
                             f"({'faute d’énergie' if not viable[focal] else 'lyse accidentelle'}). "
                             f"On suit désormais une de ses parentes."))
        n_death_total += int(dead.sum())
        keep = ~dead
        if not keep.any():
            story.append((h, "Toutes les cellules sont mortes : cette première tentative de vie s'éteint."))
            geno = geno[keep]
            break
        old_focal_alive = keep[focal]
        idx = np.flatnonzero(keep)
        geno, energy, born = geno[keep], energy[keep], born[keep]
        focal = int(np.searchsorted(idx, focal)) if old_focal_alive else int(rng.integers(geno.size))
        div = np.flatnonzero(energy >= 1.0)
        if div.size:
            n_div_total += int(div.size)
            new_geno, new_energy, new_born = [], [], []
            focal_daughters = []
            for i in div:
                for d in range(2):
                    k = int(geno[i])
                    mu = info[k][2]
                    n_mut = int(rng.poisson(mu))
                    if n_mut:
                        child, makes = _mutate_random(genomes[k], n_mut, rng, P_DUP, P_DEL)
                        key = child.key()
                        if key in keys:
                            kc = keys[key]
                        else:
                            kc = len(genomes)
                            keys[key] = kc
                            genomes.append(child)
                            info.append(characterize(child))
                            kind, text, major = _describe_random(bc, genomes[k], child, makes, info[k][3],
                                                                 info[kc][3])
                            lids.append(bio.lineages.new(lids[k], t, sid0, cell, kind, text, major, child.n_genes))
                    else:
                        kc = k
                    if d == 0:
                        geno[i] = kc
                        energy[i] = 0.0
                        born[i] = h
                        if i == focal:
                            focal_daughters.append(("i", int(i), kc != k, kc))
                    else:
                        new_geno.append(kc)
                        new_energy.append(0.0)
                        new_born.append(h)
                        if i == focal:
                            focal_daughters.append(("n", len(new_geno) - 1, kc != k, kc))
            base = geno.size
            geno = np.concatenate([geno, np.array(new_geno, dtype=np.int64)])
            energy = np.concatenate([energy, np.array(new_energy)])
            born = np.concatenate([born, np.array(new_born)])
            if focal_daughters:
                focal_gen += 1
                pick = focal_daughters[int(rng.integers(len(focal_daughters)))]
                focal = pick[1] if pick[0] == "i" else base + pick[1]
                if focal_gen <= 3 or pick[2]:
                    msg = (f"Génération {focal_gen} : la cellule suivie se divise en deux ; on suit l'une des "
                           f"filles")
                    if pick[2]:
                        lid = lids[pick[3]]
                        msg += f", qui porte une mutation : {bio.lineages.text[lid]}"
                    story.append((h, msg + "."))
        for n in sorted(logged_sizes):
            if geno.size >= n:
                logged_sizes.discard(n)
                story.append((h, f"{geno.size} cellules vivantes ({len(set(geno.tolist()))} génotypes "
                                 f"différents) ; {n_death_total} sont déjà mortes."))
    counts = np.bincount(geno, minlength=len(genomes)) if geno.size else np.zeros(len(genomes), dtype=int)
    if geno.size:
        story.append((h, f"Au bout de {format_duration(h)}, la population compte {geno.size} cellules de "
                         f"{int((counts > 0).sum())} génotypes, issues de {n_div_total} divisions ; "
                         f"{len(genomes) - 1} mutations sont apparues. On passe au suivi par populations."))
    return genomes, counts, lids, story, h


def _describe_random(bc, g0, g1, makes, ph0, ph1):
    """Description d'une ou plusieurs mutations aléatoires."""
    parts = []
    major = False
    kind = None
    for mk in makes:
        if mk[0] == "point":
            a0 = bc.gene_activity(g0.genes[mk[1]:mk[1] + 1])[0] if mk[1] < g0.n_genes else np.zeros(1)
            a1 = bc.gene_activity(g1.genes[mk[1]:mk[1] + 1])[0] if mk[1] < g1.n_genes else np.zeros(1)
            if a0.max() > 0 or a1.max() > 0:
                c = int(np.argmax(np.maximum(a0, a1)))
                parts.append(f"mutation ponctuelle du gène de {bc.component_names[c].replace('_', ' ')} "
                             f"({a0[c]:.2f} → {a1[c]:.2f})")
                major = major or abs(a1[c] - a0[c]) > 0.1
            else:
                parts.append("mutation ponctuelle d'un gène sans fonction")
            kind = kind or "ponctuelle"
        else:
            k, text, mj = describe_mutation(bc, gen, g0, g1, mk, ph0["comp"][0], ph1["comp"][0],
                                            {"n_cells": ph0["n_cells"][0], "cell_radius": ph0["cell_radius"][0]},
                                            {"n_cells": ph1["n_cells"][0], "cell_radius": ph1["cell_radius"][0]})
            parts.append(text)
            major = major or mj
            kind = kind or k
    return kind or "trait", " ; ".join(parts), major


# ============================================================================ biographies
def biography(bio, i: int, env, rng, t: float, title: str = "") -> dict | None:
    """Vie d'un individu de la souche i, de sa naissance à sa mort, dans l'environnement actuel."""
    if i >= len(bio.genomes) or bio.B.shape[0] == 0:
        return None
    bc = bio.biochem
    ph = bio.phenotypes()
    ctx = bio._context(env)
    eff = bio._efficiency(ph, ctx)
    e_tot = sum(eff["e_" + ch][i] for ch in bc.channels + ["part"]).astype(np.float64)
    if e_tot.max() <= 0:
        return None
    viab = e_tot / e_tot.max()
    w = bio.B[i].astype(np.float64)
    if w.sum() <= 0:
        return None
    cell = int(rng.choice(bio.C, p=w / w.sum()))
    pr = bio._predation(bio.B.astype(np.float32), eff)
    M = float(ph["mass"][i])
    lm = np.log10(M)
    tg = float(bio.generation_time_yr(M)) * HOURS_PER_YEAR
    n_cells = float(ph["n_cells"][i])
    sp = bio.species[bio.strain_species[i]]
    words = bio._body_words(ph, i)
    unicell = n_cells < 16
    lines = []
    T_c = float(env.T[cell]) - 273.15
    hab = "dans l'océan" if bool(env.ocean[cell]) else "sur la terre ferme"
    neighbors = _neighbors(bio, cell, i)
    m0 = M / 2.0 if unicell else max(M * 1e-3, float(ph["cell_radius"][i]) ** 3 * 4.19e3)
    lines.append((0.0, f"Naissance {hab} à {place(bio, cell)}, eau à {T_c:.0f} °C."
                       if bool(env.ocean[cell]) else
                       f"Naissance {hab} à {place(bio, cell)}, {T_c:.0f} °C."))
    lines.append((0.0, f"Mode de vie : {sp.guild}"
                       + (" ; il chasse aussi des proies plus petites que lui" if float(ph["phago"][i]) > 0.3 else "")
                       + "."))
    if int(ph["n_modules"][i]) > 0:
        mo = bio.morph(ph)
        v = float(mo["v_water"][i] if bool(env.ocean[cell]) else mo["v_land"][i])
        R = float(eff["m_Rf"][i])
        lines.append((0.0, f"Corps : {bio.describe_body(ph, i)}. Il se déplace à {v * 100:.3g} cm/s et repère "
                           f"ses proies ou ses prédateurs jusqu'à {R:.2g} m."))
    if neighbors:
        lines.append((0.0, f"Voisins les plus nombreux : {neighbors}."))
    # croissance ontogénétique (West 2001) : l'adulte (≈ 90 % de M) est atteint en environ un temps de génération
    a = 4.0 * M ** 0.25 / tg * 2.0
    m = m0
    age = 0.0
    dt = tg / 60.0
    adult = False
    offspring = 0
    next_repro = None
    path_cells = [cell]
    speed_kmh = 10.0 ** (1.0 + 2.0 * float(ph["dispersal"][i])) / HOURS_PER_YEAR
    cell_km = float(np.sqrt(bio._cell_area.mean())) / 1e3 if bio._cell_area is not None else 300.0
    pos = np.zeros(2)                                  # déplacement accumulé dans la cellule [km]
    cause = None
    while age < 20.0 * tg:
        age += dt
        m += dt * a * m ** 0.75 * max(1.0 - (m / M) ** 0.25, 0.0)
        # déplacement : courants (plancton) et nage / dispersion active
        if bool(env.ocean[cell]) and env.u is not None:
            pos += np.array([env.u[cell], env.v[cell]]) * 3.6 * dt * (1.0 if M < 1e-3 else 0.3)
        pos += rng.standard_normal(2) * speed_kmh * dt
        moved = _move(bio, cell, pos, cell_km)
        if moved is not None:
            cell = moved
            pos[:] = 0.0
            path_cells.append(cell)
        # risques : prédateurs de sa taille, milieu défavorable, mort « naturelle »
        P = 0.0
        if pr is not None and pr.get("cls") is not None:
            me = bio._defense(eff, [i])
            me["lm"] = np.array([np.log10(max(m, 1e-18))])           # un jeune est plus petit que l'adulte
            P = float(bio.pressure_on(pr, me, np.array([cell]))[0, 0])
        h_pred = (1.0 - np.exp(-P)) * np.log(2.0) / tg * 3.0
        h_env = (1.0 - min(viab[cell] * 3.0, 1.0)) * 5.0 / tg
        h_nat = (0.02 if unicell else 0.3) / tg * (1.0 + (age / (4.0 * tg)) ** 3)
        hz = h_pred + h_env + h_nat
        if rng.uniform() < -np.expm1(-hz * dt):
            u = rng.uniform() * hz
            if u < h_pred:
                cause = f"mangé par un prédateur ({_predator_name(bio, pr, eff, cell, m, i)})"
            elif u < h_pred + h_env:
                cause = "tué par un milieu défavorable (" + _stress(bio, env, cell, ph, i) + ")"
            else:
                cause = "mort de vieillesse ou d'accident" if not unicell else "lyse de la cellule"
            break
        if not adult and m >= 0.9 * M:
            adult = True
            if not unicell:
                lines.append((age, f"Devient adulte : {words['taille']}, {words['masse']}, {words['cellules']} "
                                   f"cellules."))
                next_repro = age
        if unicell and m >= 0.98 * M:
            cause = "division : la cellule se partage en deux filles"
            break
        if adult and not unicell and next_repro is not None and age >= next_repro:
            n_off = max(1, int(rng.poisson(2.0)))
            offspring += n_off
            if offspring <= 2 * n_off:
                lines.append((age, f"Se reproduit à {place(bio, cell)} : {n_off} descendant(s)."))
            next_repro = age + tg * 0.5
    if len(set(path_cells)) > 1:
        lines.append((age, f"Au cours de sa vie, il a parcouru {len(set(path_cells))} régions, de "
                           f"{place(bio, path_cells[0])} à {place(bio, path_cells[-1])}."))
    if cause is None:
        cause = "toujours en vie à la fin du suivi"
    end = f"Fin à l'âge de {format_duration(age)} : {cause}."
    if not unicell:
        end += f" Il laisse {offspring} descendant(s)."
    lines.append((age, end))
    return {"t": float(t), "title": title or sp.name, "species": sp.name, "organization": bio.organization(ph, i),
            "body": words, "lines": lines}


def _neighbors(bio, cell, me):
    col = bio.B[:, cell].astype(np.float64).copy()
    col[me] = 0.0
    order = [int(k) for k in np.argsort(-col)[:3] if col[k] > 0]
    names = []
    ph = bio.phenotypes()
    for k in order:
        sp = bio.species[bio.strain_species[k]]
        if sp.name not in [n.split(" (")[0] for n in names]:
            names.append(f"{sp.name} ({bio.organization(ph, k)})")
    return ", ".join(names)


def _predator_name(bio, pr, eff, cell, m, me):
    idx = pr["pred_idx"]
    dfn = bio._defense(eff, [me])
    dfn["lm"] = np.array([np.log10(max(m, 1e-18))])
    cap = bio.capture(bio._attack(eff, idx), dfn)[:, 0]
    cap[idx == me] = 0.0
    k = int(idx[int(np.argmax(cap * pr["W_ind"][:, cell]))])
    return bio.species[bio.strain_species[k]].name


def _stress(bio, env, cell, ph, i):
    T = float(bio.effective_T(env)[cell])
    if abs(T - float(ph["T_opt"][i])) > float(ph["T_width"][i]):
        return "eau trop chaude" if T > float(ph["T_opt"][i]) else "eau trop froide"
    if not bool(env.ocean[cell]):
        return "dessèchement"
    return "ressources insuffisantes"


def _move(bio, cell, pos, cell_km):
    """Change de cellule quand le déplacement dépasse la moitié d'une cellule."""
    g = bio.grid
    i, j = divmod(int(cell), g.nlon)
    dx_km = cell_km * max(float(g.coslat[i]), 0.1) / max(float(np.mean(g.coslat)), 0.1)
    if abs(pos[0]) > dx_km / 2:
        j = (j + (1 if pos[0] > 0 else -1)) % g.nlon
    elif abs(pos[1]) > cell_km / 2:
        i = int(np.clip(i + (1 if pos[1] > 0 else -1), 0, g.nlat - 1))
    else:
        return None
    return i * g.nlon + j

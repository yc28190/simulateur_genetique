"""Évolution d'une lignée, de la première cellule à ses descendants : récit et figure.

    python -m outils.lignee sorties/essais/B5.pkl                # la lignée à organe la plus répandue
    python -m outils.lignee sorties/essais/B5.pkl --lignee 1234  # une lignée choisie (numéro du registre)

Entrée : un état sauvegardé par ``python -m outils.essai_cols ... --etat`` (biosphère finale, génome de chaque
lignée au moment où elle s'est établie, parts de biomasse de chaque lignée tous les 5 pas).

Sans ``--lignee``, on choisit, parmi les lignées qui portent au moins un organe, celle dont la part de la
biomasse a été la plus grande à un moment ; on suit ensuite, parmi ses descendantes qui gardent l'organe,
celle qui a survécu le plus longtemps. Le chemin complet va de la première cellule à cette descendante.

Sorties, à côté de l'état (ou dans ``--sortie``) :

* ``lignee_<état>.png`` : en haut, l'organisme dessiné à quelques étapes clés (profil, avant à droite, dos
  en haut, organes à l'échelle du corps) ; en dessous, au fil du temps, la masse du corps, le nombre de
  cellules, les métabolismes, le développement des organes et la part de la biomasse de la lignée ;
* ``lignee_<état>.md`` : le récit, mutation par mutation (les mutations majeures en gras).
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np

from simulateur import genetics as gen


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def peak_shares(shares) -> dict:
    """Part maximale de la biomasse atteinte par chaque lignée au fil des relevés."""
    peak = {}
    for _, d in shares:
        for lid, s in d.items():
            if s > peak.get(lid, 0.0):
                peak[lid] = s
    return peak


def children_map(parents) -> dict:
    ch = {}
    for i, p in enumerate(parents):
        ch.setdefault(p, []).append(i)
    return ch


def choose_path(st, lid=None):
    """Chemin de la première cellule à la lignée étudiée, prolongé par sa descendance à organe."""
    bio, genomes = st["bio"], st["genomes"]
    L = bio.lineages
    peak = peak_shares(st["shares"])
    with_organ = [i for i, (g, _) in genomes.items() if g.n_modules > 0]
    if lid is None:
        if with_organ:
            lid = max(with_organ, key=lambda i: (peak.get(i, 0.0), -L.born[i]))
        else:                                               # aucun organe : la lignée la plus répandue
            lid = max(genomes, key=lambda i: peak.get(i, 0.0))
    # descendance qui garde l'organe : on suit la descendante qui a survécu le plus longtemps (à égalité, la plus
    # répandue). Le chemin passe par les génomes intermédiaires des cols, qui ne sont jamais des souches.
    ch = children_map(L.parent)
    clade, stack = [], [lid]
    while stack:
        x = stack.pop()
        clade.append(x)
        stack.extend(ch.get(x, []))
    last_seen = {}
    for ts, d in st["shares"]:
        for k in d:
            last_seen[k] = ts
    has_organ = genomes.get(lid, (None,))[0] is not None and genomes[lid][0].n_modules > 0
    cands = [c for c in clade if c in genomes and (not has_organ or genomes[c][0].n_modules > 0)]
    end = max(cands, key=lambda c: (last_seen.get(c, L.born[c]), peak.get(c, 0.0))) if cands else lid
    path = list(L.ancestry(end))
    return lid, path, peak


def phenotypes(bio, genomes, path):
    """Phénotypes décodés des lignées du chemin dont le génome est connu (les génomes intermédiaires d'un col,
    jamais majoritaires, ne sont pas des souches : on n'a que leur description)."""
    idx = [i for i in path if i in genomes]
    ph = gen.decode([genomes[i][0] for i in idx], bio.biochem)
    return idx, ph


def key_stages(idx, ph, mo, max_n=6, t=None):
    """Étapes à dessiner : première cellule, première colonie, naissance de l'organe, organe le plus développé,
    plus grande masse, fin du chemin."""
    n = len(idx)
    if n == 0:
        return []
    marks = [0]
    col = np.flatnonzero(ph["n_cells"] >= 16)
    if col.size:
        marks.append(int(col[0]))
    org = np.flatnonzero(ph["n_modules"] > 0)
    if org.size:
        marks.append(int(org[0]))
        has = np.arange(ph["modules"].shape[1])[None, :] < ph["n_modules"][:, None]
        d = np.where(has, mo["d_eff"], 0.0).max(axis=1)
        marks.append(int(np.argmax(d)))
    marks.append(int(np.argmax(ph["mass"])))
    marks.append(n - 1)
    marks = sorted(set(marks))
    if t is not None:                                       # deux étapes à moins de 1 Ma : on garde la dernière
        marks = [m for k, m in enumerate(marks) if k == len(marks) - 1 or t[marks[k + 1]] - t[m] >= 1.0]
    if len(marks) > max_n:
        keep = np.linspace(0, len(marks) - 1, max_n).round().astype(int)
        marks = [marks[k] for k in keep]
    return marks


def body_dict(bio, ph, mo, i):
    return {"L": float(mo["L"][i]), "width": float(mo["width"][i]), "height": float(mo["height"][i]),
            "organs": bio.organs(ph, i)}


def narrative(bio, path, genomes, peak, title) -> str:
    from simulateur.events import format_time
    L = bio.lineages
    lines = [f"# {title}", "",
             f"{len(path) - 1} mutations établies, de la première cellule à la dernière descendante suivie. "
             "Les mutations majeures (une fonction ou le plan du corps change nettement) sont en gras ; "
             "« porteurs rares » désigne la première mutation d'un col, jamais majoritaire. La part de la biomasse est "
             "relevée tous les 5 pas : « — » signale une lignée trop brève ou trop rare pour être relevée.", "",
             "| quand | mutation | part max. de la biomasse |", "|---|---|---|"]
    for i in path:
        txt = L.text[i].replace("|", "/")
        if L.major[i]:
            txt = f"**{txt}**"
        s = peak.get(i, 0.0)
        share = "—" if s <= 0 else (f"{s:.1e}" if s < 1e-4 else f"{s:.2%}")
        lines.append(f"| {format_time(L.born[i] / 1e6)} | {txt} | {share} |")
    return "\n".join(lines) + "\n"


def figure(st, lid, path, peak, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simulateur.events import format_time
    from simulateur.viz import AXIS, INK2, SERIES, _draw_organism, setup_style
    setup_style()
    bio, genomes, shares = st["bio"], st["genomes"], st["shares"]
    L = bio.lineages
    bc = bio.biochem
    idx, ph = phenotypes(bio, genomes, path)
    mo = bio.morph(ph)
    t = np.array([L.born[i] / 1e6 for i in idx])
    last = path[-1]
    gone = L.ended[last]
    if gone is None:                                         # encore vivante : jusqu'au dernier relevé où elle compte
        seen = [ts_ for ts_, d in shares if last in d]
        gone = seen[-1] if seen and seen[-1] < shares[-1][0] else None
    t_run = shares[-1][0] / 1e6 if shares else t[-1]
    t_end = max(min(gone / 1e6, t_run) if gone is not None else t_run, t[-1])
    marks = key_stages(idx, ph, mo, t=t)

    fig = plt.figure(figsize=(15, 15), constrained_layout=True)
    gs = fig.add_gridspec(6, max(len(marks), 1), height_ratios=[2.2, 1, 1, 1.3, 1, 1])
    for c, m in enumerate(marks):
        ax = fig.add_subplot(gs[0, c])
        _draw_organism(ax, body_dict(bio, ph, mo, m))
        w = bio._body_words(ph, m)
        n_c = float(ph["n_cells"][m])
        org = bio.organization(ph, m)
        if org == "unicellulaire" and n_c >= 2:
            org = "grappe de cellules"
        cells = "1 cellule" if n_c < 1.5 else f"≈ {n_c:.0f} cellules"
        ax.set_title(f"{format_time(t[m])}\n{org}, {cells}\n{w['taille']}, {w['masse']}", fontsize=9, loc="left")

    def stairs(ax, y, **kw):
        ax.step(np.append(t, t_end), np.append(y, y[-1]), where="post", **kw)

    o2 = None
    if st.get("mode") == "B" and shares:
        from outils.essai_cols import OXYGEN_STEP
        dt = (shares[1][0] - shares[0][0]) / 5 if len(shares) > 1 else 2e6
        o2 = (t[0] * 1e6 + OXYGEN_STEP * dt) / 1e6

    def marks_on(ax, label=False):
        for m in marks:
            ax.axvline(t[m], color=AXIS, lw=0.8, zorder=0)
        if o2 is not None:
            ax.axvline(o2, color=SERIES[0], lw=0.8, ls="--", zorder=0)
            if label:
                ax.text(o2, ax.get_ylim()[1], " O2 imposé", va="top", ha="left", fontsize=8, color=INK2)
        if gone is not None and gone / 1e6 < t_run:
            ax.axvline(gone / 1e6, color=SERIES[7], lw=0.8, ls=":", zorder=0)
            if label:
                ax.text(gone / 1e6, ax.get_ylim()[1], " disparition", va="top", ha="left", fontsize=8,
                        color=INK2)

    ax = fig.add_subplot(gs[1, :])
    stairs(ax, ph["mass"], color=SERIES[0])
    ax.set_yscale("log")
    ax.set_ylabel("kg")
    ax.set_title("Masse d'un organisme", loc="left")
    marks_on(ax, label=True)
    ax = fig.add_subplot(gs[2, :], sharex=ax)
    stairs(ax, ph["n_cells"], color=SERIES[1])
    ax.set_yscale("log")
    ax.set_ylabel("cellules")
    ax.set_title("Cellules par organisme (au-delà de ~150, il faut une adhésine)", loc="left")
    marks_on(ax)

    # métabolismes : activité de chaque réaction utilisée à un moment du chemin
    ax = fig.add_subplot(gs[3, :], sharex=ax)
    react = ph["react"]
    used = [k for k in range(bc.n_reactions) if react[:, k].max() > 0.05]
    # par ordre d'acquisition (première fois que la voie dépasse la moitié de son maximum)
    used = sorted(used, key=lambda k: int(np.argmax(react[:, k] >= 0.5 * react[:, k].max())))[:12]
    for c, k in enumerate(used):
        stairs(ax, react[:, k], color=SERIES[c % len(SERIES)], label=bc.reactions[k].name)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("activité")
    ax.set_title("Métabolismes (activité de la voie, 1 = enzymes optimales)", loc="left")
    if used:
        ax.legend(loc="upper left", fontsize=7.5, ncol=3)
    marks_on(ax)

    ax = fig.add_subplot(gs[4, :], sharex=ax)
    km = ph["modules"].shape[1]
    has = np.arange(km)[None, :] < ph["n_modules"][:, None]
    typ = ph["modules"][:, :, 0].astype(int)
    names = ["œil", "appendice", "bouche", "carapace", "branchies", "lame"]
    drawn = False
    for ty in range(6):
        d = np.where(has & (typ == ty), mo["d_eff"], -1.0).max(axis=1)
        if (d >= 0).any():
            stairs(ax, np.where(d >= 0, d, np.nan), color=SERIES[ty % len(SERIES)], label=names[ty])
            drawn = True
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("développement")
    ax.set_title("Organes : développement effectif (0,25 : premiers yeux ; 0,3 : mâchoires ; limité par le "
                 "nombre de cellules de l'organe)", loc="left")
    if drawn:
        ax.legend(loc="upper left", fontsize=8, ncol=3)
    marks_on(ax)

    # part de la biomasse : l'ancêtre du chemin vivant à chaque relevé, et toute la descendance de la lignée
    ax = fig.add_subplot(gs[5, :], sharex=ax)
    ch = children_map(L.parent)
    clade, stack = set(), [lid]
    while stack:
        x = stack.pop()
        clade.add(x)
        stack.extend(ch.get(x, []))
    ts = np.array([s[0] / 1e6 for s in shares])
    on_path = set(path)
    p_share = np.array([sum(v for k, v in d.items() if k in on_path) for _, d in shares])
    c_share = np.array([sum(v for k, v in d.items() if k in clade) for _, d in shares])
    ax.plot(ts, p_share, color=SERIES[0], label="lignées du chemin")
    ax.plot(ts, c_share, color=SERIES[2], label=f"toute la descendance de la lignée {lid}")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("part")
    ax.set_xlabel("temps (Ma)")
    ax.set_title("Part de la biomasse de la planète", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    marks_on(ax)
    fig.suptitle(title + "\nEn haut : l'organisme à quelques étapes (profil, avant à droite ; chaque dessin à sa "
                 "propre échelle, voir sa taille) ; traits gris : ces étapes", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etat", help="état sauvegardé par outils.essai_cols --etat (.pkl)")
    p.add_argument("--lignee", type=int, default=None, help="numéro de la lignée (registre) ; défaut : choix auto")
    p.add_argument("--sortie", default=None, help="dossier des sorties (défaut : celui de l'état)")
    a = p.parse_args()
    st = load(a.etat)
    lid, path, peak = choose_path(st, a.lignee)
    bio = st["bio"]
    L = bio.lineages
    sp = bio.species[L.species[lid]].name if L.species[lid] < len(bio.species) else "?"
    base = os.path.splitext(os.path.basename(a.etat))[0]
    out = a.sortie or os.path.dirname(os.path.abspath(a.etat))
    os.makedirs(out, exist_ok=True)
    genomes = st["genomes"]
    birth = next((i for i in path if i in genomes and genomes[i][0].n_modules > 0), lid)
    title = (f"Planète {st.get('mode', '')}{st.get('seed', '')} — lignée {lid} ({sp}) ; "
             f"{L.text[birth][:90]}")
    with open(os.path.join(out, f"lignee_{base}.md"), "w") as f:
        f.write(narrative(bio, path, st["genomes"], peak, title))
    figure(st, lid, path, peak, os.path.join(out, f"lignee_{base}.png"), title)
    print(f"lignée {lid} : {len(path)} étapes ; {os.path.join(out, f'lignee_{base}.png')}")


if __name__ == "__main__":
    main()

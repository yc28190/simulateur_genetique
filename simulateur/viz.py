"""Visualisations : cartes, séries temporelles, phylogénie, animation.

Conventions graphiques : un seul axe vertical par graphique (petits multiples
sinon), traits fins, grille discrète, couleurs catégorielles dans un ordre fixe
(validé pour les daltonismes), rampes séquentielles mono-teinte, palette
divergente bleu ↔ rouge centrée sur un gris neutre (0 °C, niveau de la mer).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402


# ------------------------------------------------------------------ palette
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
RED_RAMP = ["#fbe0e0", "#f6b3b3", "#f08282", "#ec4647", "#c92f30", "#8f1d1e"]
GREEN_RAMP = ["#e6f5e3", "#b9e4b2", "#7fcb76", "#3aa742", "#008a17", "#00630f", "#003f09"]
BROWN_RAMP = ["#f3e6cc", "#e2c99c", "#c9a36b", "#a87b45", "#82592c", "#5b3c1a"]
NEUTRAL = "#efefef"

CMAP_TEMP_COLD = BLUE_RAMP[::-1]
CMAP_TEMP = LinearSegmentedColormap.from_list("temp", CMAP_TEMP_COLD + [NEUTRAL] + RED_RAMP)
CMAP_PRECIP = LinearSegmentedColormap.from_list("precip", ["#f7fbff"] + BLUE_RAMP)
CMAP_BIO = LinearSegmentedColormap.from_list("bio", ["#f7f7f2"] + GREEN_RAMP)
CMAP_OCEAN = LinearSegmentedColormap.from_list("ocean", BLUE_RAMP[::-1])   # profond (sombre) -> côte (clair)
CMAP_LAND = LinearSegmentedColormap.from_list("land", BROWN_RAMP)


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "lines.linewidth": 1.6,
    })


# ================================================================= cartes
def _extent():
    return [0, 360, -90, 90]


def relief_rgb(elev, sea, ice=None):
    """Image RVB du relief : océan en bleus (profondeur), terres en bruns (altitude), glace en blanc."""
    e = elev - sea
    oc = e < 0
    depth = np.clip(-e / 6000.0, 0, 1)
    high = np.clip(e / 5000.0, 0, 1) ** 0.7
    rgb = np.where(oc[..., None], CMAP_OCEAN(1 - depth)[..., :3], CMAP_LAND(high)[..., :3])
    if ice is not None:
        a = np.clip(ice, 0, 1)[..., None] * 0.85
        rgb = rgb * (1 - a) + a * np.array([0.96, 0.97, 0.99])
    return rgb


def _map_axes(ax, title):
    ax.set_title(title, loc="left")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.tick_params(labelsize=7)
    ax.grid(False)


def plate_boundaries(plate_id):
    b = (plate_id != np.roll(plate_id, -1, axis=1)) | (plate_id != np.concatenate([plate_id[1:], plate_id[-1:]], 0))
    return b


def plot_state_maps(snap, grid, path, title=""):
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.6), constrained_layout=True)
    ext = _extent()
    # 1. relief
    ax = axes[0, 0]
    ax.imshow(relief_rgb(snap.elevation, snap.sea_level, snap.ice), origin="lower", extent=ext, aspect="auto",
              interpolation="nearest")
    _map_axes(ax, "Relief, océans et glaces")
    # 2. température
    ax = axes[0, 1]
    T = snap.T - 273.15
    lo, hi = float(min(T.min(), -1)), float(max(T.max(), 1))
    im = ax.imshow(T, origin="lower", extent=ext, aspect="auto", cmap=CMAP_TEMP,
                   norm=TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi), interpolation="nearest")
    fig.colorbar(im, ax=ax, label="°C", shrink=0.85)
    _map_axes(ax, "Température de surface")
    # 3. courants
    ax = axes[0, 2]
    base = np.where(snap.ocean, 0.92, 0.55)
    ax.imshow(np.stack([base * 0.85, base * 0.92, base], -1), origin="lower", extent=ext, aspect="auto",
              interpolation="nearest")
    if snap.psi is not None and np.abs(snap.psi).max() > 0:
        psi = np.where(snap.ocean, snap.psi, np.nan)
        m = float(np.nanmax(np.abs(psi)))
        lv = np.linspace(-m, m, 11)
        lv = lv[np.abs(lv) > 1e-9]
        ax.contour(grid.lon_deg, grid.lat_deg, psi, levels=lv[lv > 0], colors=INK, linewidths=0.7)
        ax.contour(grid.lon_deg, grid.lat_deg, psi, levels=lv[lv < 0], colors=INK, linewidths=0.7,
                   linestyles="dashed")
        _map_axes(ax, f"Courants de surface (gyres, max {m:.0f} Sv)")
        ax.text(2, -86, "trait plein : sens horaire · tirets : anti-horaire", fontsize=7, color=INK2)
    else:
        _map_axes(ax, "Courants de surface (pas d'océan)")
    # 4. précipitations
    ax = axes[1, 0]
    im = ax.imshow(snap.precip, origin="lower", extent=ext, aspect="auto", cmap=CMAP_PRECIP, vmin=0,
                   interpolation="nearest")
    fig.colorbar(im, ax=ax, label="m/an", shrink=0.85)
    _map_axes(ax, "Précipitations")
    # 5. plaques et volcans
    ax = axes[1, 1]
    gray = np.clip((snap.elevation - snap.elevation.min()) / max(np.ptp(snap.elevation), 1.0), 0, 1)
    ax.imshow(0.55 + 0.4 * gray, origin="lower", extent=ext, aspect="auto", cmap="gray", vmin=0, vmax=1,
              interpolation="nearest")
    b = plate_boundaries(snap.plate_id)
    jj, ii = np.nonzero(b)
    ax.scatter(grid.lon_deg[ii], grid.lat_deg[jj], s=1.2, c=INK, marker="s", linewidths=0)
    cj, ci = np.nonzero(snap.cont)
    ax.scatter(grid.lon_deg[ci], grid.lat_deg[cj], s=2.5, c=SERIES[1], marker="s", linewidths=0, alpha=0.35)
    # seulement les champs hydrothermaux les plus actifs, pour garder la carte lisible
    pos = snap.vents[snap.vents > 0.5]
    thr = max(0.5, float(np.quantile(pos, 0.9))) if pos.size > 40 else 0.5
    vj, vi = np.nonzero(snap.vents > thr)
    ax.scatter(grid.lon_deg[vi], grid.lat_deg[vj], s=9, c=SERIES[7], marker="^", linewidths=0)
    _map_axes(ax, f"Plaques ({len(np.unique(snap.plate_id))}), croûte continentale, sources hydrothermales")
    # 6. biomasse
    ax = axes[1, 2]
    if snap.biomass is not None and snap.biomass.max() > 0:
        im = ax.imshow(snap.biomass, origin="lower", extent=ext, aspect="auto", cmap=CMAP_BIO, vmin=0,
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, label="biomasse (unités relatives)", shrink=0.85)
        _map_axes(ax, "Biomasse")
    else:
        ax.imshow(np.full(snap.T.shape, 0.95), origin="lower", extent=ext, aspect="auto", cmap="gray", vmin=0,
                  vmax=1)
        ax.text(180, 0, "aucune vie", ha="center", va="center", color=INK2, fontsize=12)
        _map_axes(ax, "Biomasse")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_relief_sequence(res, path, n=8):
    setup_style()
    snaps = res.snapshots
    if not snaps:
        return False
    idx = np.unique(np.linspace(0, len(snaps) - 1, min(n, len(snaps))).astype(int))
    cols = 4
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.1 * rows + 0.6), constrained_layout=True, squeeze=False)
    from .events import format_time
    for k, ax in enumerate(axes.ravel()):
        if k >= len(idx):
            ax.axis("off")
            continue
        s = snaps[idx[k]]
        ax.imshow(relief_rgb(s.elevation, s.sea_level, s.ice), origin="lower", extent=_extent(), aspect="auto",
                  interpolation="nearest")
        ax.set_title(format_time(s.time), loc="left", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("Évolution de la surface (dérive des continents, niveau marin, glaces)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


# ========================================================= séries temporelles
def _event_lines(axes, res):
    marks = []
    for e in res.chronicle.events:
        m = e.message
        if e.category == "vie" and m.startswith("APPARITION"):
            marks.append((e.time, "vie"))
        elif e.category == "atmosphère" and m.startswith("GRANDE OXYDATION"):
            marks.append((e.time, "O2"))
        elif e.category == "étoile" and "géante rouge" in m and "devient" in m:
            marks.append((e.time, "géante"))
    for ax in axes:
        for t, lab in marks:
            ax.axvline(t / 1000.0, color=AXIS, lw=0.8, ls=(0, (3, 3)), zorder=0)
    if marks:
        ax0 = axes[0]
        for t, lab in marks:
            ax0.text(t / 1000.0, 0.97, " " + lab, transform=ax0.get_xaxis_transform(), fontsize=7, color=INK2,
                     ha="left", va="top")


def _stack_guilds(ax, x, get, names, edge=False, max_groups=7):
    """Biomasse empilée par mode de vie : les sept plus importants, le reste regroupé dans « autres »."""
    if not names:
        return False
    series = [np.nan_to_num(np.asarray(get(i), dtype=float)) for i in range(len(names))]
    tot = np.array([s_.sum() for s_ in series])
    if tot.sum() <= 0:
        return False
    keep = [int(i) for i in np.argsort(-tot) if tot[i] > 0][:max_groups]
    rest = [i for i in range(len(names)) if i not in keep and tot[i] > 0]
    ys = [series[i] for i in keep]
    labels = [names[i] for i in keep]
    colors = SERIES[:len(keep)]
    if rest:
        ys.append(np.sum([series[i] for i in rest], axis=0))
        labels.append("autres")
        colors = colors + [INK2]
    kw = dict(edgecolor=SURFACE, linewidth=0.6) if edge else dict(linewidth=0)
    ax.stackplot(x, *ys, colors=colors, labels=labels, **kw)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    return True


def plot_timeseries(res, path):
    setup_style()
    h = res.history
    t = h["t"] / 1000.0
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True, constrained_layout=True)
    ax = axes.ravel()

    # étoile
    a = ax[0]
    a.plot(t, h["L_star"], color=SERIES[3])
    a.set_yscale("log")
    a.set_ylabel("L / L☉")
    a.set_title("Luminosité de l'étoile", loc="left")

    # température
    a = ax[1]
    Tm = h["T_mean"] - 273.15
    a.fill_between(t, h["T_min"] - 273.15, h["T_max"] - 273.15, color=SERIES[0], alpha=0.15, linewidth=0,
                   label="min–max")
    a.plot(t, Tm, color=SERIES[0], label="moyenne")
    a.axhline(0, color=AXIS, lw=0.8)
    a.set_ylabel("°C")
    a.set_title("Température de surface", loc="left")
    a.legend(loc="upper left")
    if np.isfinite(Tm).any():
        lo = np.nanpercentile(h["T_min"] - 273.15, 1)
        hi = np.nanpercentile(h["T_max"] - 273.15, 99)
        a.set_ylim(max(lo - 10, -150), min(hi + 10, 1500))

    # atmosphère
    a = ax[2]
    for k, (key, lab) in enumerate([("p_co2", "CO2"), ("p_o2", "O2"), ("p_ch4", "CH4"), ("p_n2", "N2")]):
        y = np.clip(h[key], 1e-12, None)
        a.plot(t, y, color=SERIES[k], label=lab, lw=1.4)
    a.set_yscale("log")
    a.set_ylim(1e-10, None)
    a.set_ylabel("bar")
    a.set_title("Composition de l'atmosphère (pressions partielles)", loc="left")
    a.legend(loc="lower left", ncol=4)

    # eau
    a = ax[3]
    a.plot(t, h["water_oceans"], color=SERIES[0], label="surface")
    a.plot(t, h["mantle_water_oceans"], color=SERIES[1], label="manteau")
    a.set_ylabel("océans terrestres")
    a.set_title("Inventaire d'eau", loc="left")
    a.legend(loc="upper right")

    # surface
    a = ax[4]
    a.plot(t, h["ocean_frac"], color=SERIES[0], label="océans")
    a.plot(t, h["cont_frac"], color=SERIES[1], label="croûte continentale")
    a.plot(t, h["ice_frac"], color=SERIES[2], label="glace")
    a.set_ylim(0, 1.02)
    a.set_ylabel("fraction de la surface")
    a.set_title("Océans, continents, glaces", loc="left")
    a.legend(loc="upper right")

    # intérieur
    a = ax[5]
    a.plot(t, h["T_mantle"], color=SERIES[1], label="manteau")
    a.set_ylabel("K")
    a.set_title("Température du manteau", loc="left")

    # diversité
    a = ax[6]
    ns = h["n_species"]
    if np.isfinite(ns).any():
        a.plot(t, ns, color=SERIES[5])
        a.set_title("Diversité : espèces vivantes", loc="left")
    else:
        a.text(0.5, 0.5, "aucune vie", transform=a.transAxes, ha="center", color=INK2)
        a.set_title("Diversité", loc="left")
    a.set_ylabel("espèces")
    a.set_xlabel("temps depuis la naissance de l'étoile (Ga)")

    # composition de la biosphère
    a = ax[7]
    if _stack_guilds(a, t, lambda i: h[f"guild_{i}"], res.guild_names, edge=True):
        a.set_title("Biomasse par mode de vie", loc="left")
    else:
        a.text(0.5, 0.5, "aucune vie", transform=a.transAxes, ha="center", color=INK2)
        a.set_title("Biomasse par mode de vie", loc="left")
    a.set_ylabel("biomasse (relative)")
    a.set_xlabel("temps depuis la naissance de l'étoile (Ga)")
    _event_lines(ax, res)
    fig.suptitle(f"{res.planet_name} — histoire de la planète", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.savefig(path, dpi=105)
    plt.close(fig)


def plot_geophysics(res, path):
    setup_style()
    h = res.history
    t = h["t"] / 1000.0
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True, constrained_layout=True)
    ax = axes.ravel()
    ax[0].plot(t, h["q_surface"], color=SERIES[1])
    ax[0].set_title("Flux de chaleur de surface", loc="left")
    ax[0].set_ylabel("mW/m²")
    ax[1].plot(t, h["plate_speed"], color=SERIES[0])
    ax[1].set_title("Vitesse des plaques", loc="left")
    ax[1].set_ylabel("cm/an")
    ax[2].plot(t, h["field"], color=SERIES[6])
    ax[2].set_title("Champ magnétique (Terre = 1)", loc="left")
    ax[3].plot(t, h["magma_rate"], color=SERIES[7])
    ax[3].set_title("Production de magma", loc="left")
    ax[3].set_ylabel("km³/an")
    ax[4].plot(t, h["rotation_h"], color=SERIES[2])
    ax[4].set_title("Durée du jour", loc="left")
    ax[4].set_ylabel("heures")
    ax[4].set_yscale("log")
    ax[5].plot(t, h["a_au"], color=SERIES[3])
    ax[5].set_title("Distance à l'étoile", loc="left")
    ax[5].set_ylabel("UA")
    for a in ax[3:]:
        a.set_xlabel("temps (Ga)")
    fig.suptitle("Géophysique et orbite", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ================================================================ phylogénie
def plot_phylogeny(res, path, max_species=700):
    species = res.species
    if not species:
        return False
    setup_style()
    sp = species
    if len(sp) > max_species:
        # on garde les lignées les plus importantes et leurs ancêtres
        keep = set(s.sid for s in sorted(sp, key=lambda s: -s.peak_biomass)[:max_species])
        by = {s.sid: s for s in sp}
        for sid in list(keep):
            p = by[sid].parent
            while p is not None and p not in keep:
                keep.add(p)
                p = by[p].parent
        sp = [s for s in sp if s.sid in keep]
    by = {s.sid: s for s in sp}
    children: dict = {}
    roots = []
    for s in sp:
        if s.parent is not None and s.parent in by:
            children.setdefault(s.parent, []).append(s.sid)
        else:
            roots.append(s.sid)
    order = []
    stack = list(reversed(sorted(roots, key=lambda k: by[k].born)))
    while stack:
        k = stack.pop()
        order.append(k)
        for c in sorted(children.get(k, []), key=lambda c: -by[c].born):
            stack.append(c)
    y = {k: i for i, k in enumerate(order)}
    t_end = res.end_time
    fig, ax = plt.subplots(figsize=(13, 7.5), constrained_layout=True)
    # couleurs : les sept modes de vie les plus fréquents parmi les espèces, les autres en gris
    counts = {}
    for sp in species:
        counts[sp.guild] = counts.get(sp.guild, 0) + 1
    top = [g for g, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:7]]
    gi = {g: i for i, g in enumerate(top)}
    for k in order:
        s = by[k]
        x1 = (s.extinct if s.extinct is not None else t_end) / 1000.0
        col = SERIES[gi[s.guild]] if s.guild in gi else INK2
        ax.plot([s.born / 1000.0, x1], [y[k], y[k]], color=col, lw=0.9, solid_capstyle="butt")
        if s.parent is not None and s.parent in y:
            ax.plot([s.born / 1000.0] * 2, [y[s.parent], y[k]], color=AXIS, lw=0.4)
    for g, i in gi.items():
        ax.plot([], [], color=SERIES[i], label=g, lw=2)
    ax.legend(loc="upper left", ncol=3)
    ax.set_yticks([])
    ax.set_xlabel("temps depuis la naissance de l'étoile (Ga)")
    ax.set_title(f"Arbre phylogénétique ({len(species)} espèces apparues ; couleur = mode de vie à l'origine "
                 f"de l'espèce)", loc="left")
    # repères : grandes transitions
    labels = {"photosynthèse oxygénique": "photosynthèse O2", "respiration aérobie": "respiration",
              "prédation": "prédation", "multicellularité": "multicellularité",
              "organismes macroscopiques": "macroscopiques", "animaux": "animaux", "plantes terrestres": "plantes"}
    for key, lab in labels.items():
        tt = res.transitions.get(key)
        if tt is not None:
            ax.axvline(tt / 1000.0, color=AXIS, lw=0.8, ls=(0, (3, 3)))
            ax.text(tt / 1000.0, 1.0, lab, transform=ax.get_xaxis_transform(), rotation=90, fontsize=7,
                    color=INK2, ha="right", va="top")
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return True


# ================================================================ accrétion
def plot_accretion(res, path):
    acc = res.accretion
    snaps = getattr(acc, "snapshots", None)
    if not snaps:
        return False
    setup_style()
    idx = np.unique(np.linspace(0, len(snaps) - 1, min(4, len(snaps))).astype(int))
    fig, axes = plt.subplots(1, len(idx), figsize=(3.4 * len(idx), 3.6), constrained_layout=True, squeeze=False)
    lim = 0
    for k in idx:
        _, x, y, m = snaps[k]
        lim = max(lim, float(np.max(np.abs(np.concatenate([np.asarray(x), np.asarray(y)])))))
    for ax, k in zip(axes[0], idx):
        tt, x, y, m = snaps[k]
        m = np.asarray(m)
        ax.scatter(x, y, s=8 + 400 * m / max(m.max(), 1e-9), c=SERIES[1], alpha=0.8, linewidths=0)
        ax.scatter([0], [0], s=60, c=SERIES[3], marker="*")
        ax.set_xlim(-lim * 1.05, lim * 1.05)
        ax.set_ylim(-lim * 1.05, lim * 1.05)
        ax.set_aspect("equal")
        ax.set_title(f"{len(m)} corps", loc="left")
        ax.set_xlabel("UA")
    fig.suptitle("Accrétion : les embryons planétaires se percutent et fusionnent", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


# ================================================================ animation
def make_animation(res, path, max_frames=60):
    snaps = res.snapshots
    if len(snaps) < 2:
        return False
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except Exception:
        return False
    setup_style()
    from .events import format_time
    idx = np.unique(np.linspace(0, len(snaps) - 1, min(max_frames, len(snaps))).astype(int))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.0), constrained_layout=True)
    s0 = snaps[idx[0]]
    im1 = a1.imshow(relief_rgb(s0.elevation, s0.sea_level, s0.ice), origin="lower", extent=_extent(),
                    aspect="auto", interpolation="nearest")
    vmax = max((float(s.biomass.max()) for s in snaps if s.biomass is not None), default=1.0)
    im2 = a2.imshow(np.zeros_like(s0.T), origin="lower", extent=_extent(), aspect="auto", cmap=CMAP_BIO, vmin=0,
                    vmax=max(vmax, 1e-6), interpolation="nearest")
    for a in (a1, a2):
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    a2.set_title("biomasse", loc="left")
    title = a1.set_title("", loc="left")

    def update(k):
        s = snaps[idx[k]]
        im1.set_data(relief_rgb(s.elevation, s.sea_level, s.ice))
        im2.set_data(s.biomass if s.biomass is not None else np.zeros_like(s.T))
        title.set_text(f"{res.planet_name} — {format_time(s.time)}  (T moy. {float(np.mean(s.T))-273.15:.0f} °C)")
        return im1, im2, title

    anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
    anim.save(path, writer=PillowWriter(fps=4), dpi=80)
    plt.close(fig)
    return True


# ================================================================ tout
REGIME_STYLE = {"G": ("géologique, sans vie", "#9c9c9c"), "A": ("stable (mutations fixées)", SERIES[0]),
                "B": ("populations", SERIES[1]), "C": ("individus", SERIES[6]),
                "O": ("suivi au ralenti, sans vie", "#5a6372")}


def plot_organization(res, path):
    """Masse du plus grand organisme (≥ 0,5 % de la biomasse) au fil du temps, avec des repères de taille."""
    h = res.history
    if "trait_max_mass" not in h.data:
        return False
    t = h["t"] / 1000.0
    m = h["trait_max_mass"]
    ok = np.isfinite(m) & (m > 0)
    if not ok.any():
        return False
    fig, ax = plt.subplots(1, 1, figsize=(13, 4.6), constrained_layout=True)
    ax.plot(t[ok], m[ok], color=SERIES[0], lw=2, drawstyle="steps-post")
    ax.set_yscale("log")
    lo, hi = 1e-16, max(float(np.nanmax(m)) * 30.0, 1e-9)
    ax.set_ylim(lo, hi)
    refs = [(5e-16, "bactérie"), (1e-12, "protiste"), (1e-6, "1 mm"), (2e-2, "souris"), (70.0, "humain")]
    for y, lab in refs:
        if lo < y < hi:
            ax.axhline(y, color=AXIS, lw=0.8, ls=(0, (3, 3)))
            ax.text(t[ok][0], y, lab, color=INK2, fontsize=8, va="bottom")
    for key, lab in (("prédation", "prédation"), ("multicellularité", "multicellularité"),
                     ("organismes macroscopiques", "macroscopiques"), ("animaux", "animaux")):
        tt = res.transitions.get(key)
        if tt is not None:
            ax.axvline(tt / 1000.0, color=AXIS, lw=0.8)
            ax.text(tt / 1000.0, 1.0, lab, transform=ax.get_xaxis_transform(), rotation=90, fontsize=7,
                    color=INK2, ha="right", va="top")
    ax.set_ylabel("masse d'un individu (kg)")
    ax.set_xlabel("temps depuis la naissance de l'étoile (Ga)")
    ax.set_title("Le plus grand organisme (au moins 0,5 % de la biomasse) : la complexité naît de la "
                 "diffusion et de la prédation", loc="left")
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return True


def _draw_organism(ax, b):
    """Silhouette schématique, de profil : l'avant à droite, le dos en haut. Les organes sont placés et
    dimensionnés d'après leurs gènes (place le long et autour du corps, taille relative à la longueur)."""
    from matplotlib.patches import Ellipse, Circle, Polygon, Wedge
    L = 1.0
    H = max(b["height"] / max(b["L"], 1e-30), 0.05)
    body = Ellipse((0.0, 0.0), L, H, facecolor="#dcdcdc", edgecolor=INK2, lw=1.2, zorder=2)
    ax.add_patch(body)
    ext = [0.6, 0.6 * max(H, 0.4)]

    def anchor(o):
        x = 0.5 - o["pos"]                                         # avant (pos 0) à droite
        dors = np.cos(2 * np.pi * o["angle"])
        rx = np.sqrt(max(1.0 - (2 * x) ** 2, 0.0))
        return x, dors * H / 2 * rx, dors

    for o in b["organs"]:
        x, y, dors = anchor(o)
        rel = o["size"]
        k = min(o["count"], 6)
        if o["type"] == 0:                                         # œil
            r = max(min(rel, 0.3) / 2, 0.012)
            col = INK2 if o["dev"] < 0.75 else "#191919"
            ax.add_patch(Circle((x, y * 0.8), r, facecolor="white" if o["dev"] < 0.25 else col,
                                edgecolor="#191919", lw=0.8, zorder=4))
            if o["dev"] >= 0.75:
                ax.add_patch(Circle((x + r * 0.3, y * 0.8), r * 0.45, facecolor=SERIES[0], zorder=5))
        elif o["type"] == 2:                                       # bouche
            g = max(min(rel, 1.0) * 0.5, 0.02)
            ax.add_patch(Wedge((x + 0.02, y * 0.3), g, -25, 25, facecolor="#191919" if o["dev"] > 0.3 else INK2,
                               zorder=4))
            if "dents" in o["name"]:
                for t in np.linspace(-0.6, 0.6, 5):
                    ax.plot([x + 0.02 + g * 0.6, x + 0.02 + g * 0.85], [y * 0.3 + t * g * 0.4] * 2, color="white",
                            lw=1, zorder=5)
        elif o["type"] == 1:                                       # appendice
            l = min(rel, 2.0)
            reps = [x + (j - (o["repeat"] - 1) / 2) * 0.08 for j in range(min(o["repeat"], 6))]
            for xx in reps:
                xs, ys, _ = xx, dors * H / 2 * np.sqrt(max(1.0 - (2 * xx) ** 2, 0.0)), dors
                if "bras" in o["name"] or "tentacule" in o["name"]:
                    dx, dy = 0.55 * l, -0.45 * l * (1 if dors <= 0 else -1)   # tourné vers la bouche
                elif o["pos"] > 0.75 and abs(np.sin(2 * np.pi * o["angle"])) < 0.5 and dors > -0.5:
                    dx, dy = -l, 0.0                                # queue : vers l'arrière
                elif dors < -0.5:
                    dx, dy = -0.15 * l, -l                          # patte : vers le bas
                elif dors > 0.5:
                    dx, dy = -0.3 * l, 0.8 * l                      # appendice dorsal
                else:
                    dx, dy = -0.6 * l, -0.5 * l                     # appendice latéral (vu de profil)
                lw = 1.0 + 3.0 * o["power"]
                ax.plot([xs, xs + dx], [ys, ys + dy], color=SERIES[1], lw=lw, solid_capstyle="round", zorder=3)
                if o["paired"]:
                    ax.plot([xs + 0.02, xs + 0.02 + dx], [ys, ys + dy], color=SERIES[1], lw=lw * 0.6, alpha=0.45,
                            zorder=1)
                ext[0] = max(ext[0], abs(xs + dx) + 0.05)
                ext[1] = max(ext[1], abs(ys + dy) + 0.05)
        elif o["type"] == 3:                                       # carapace
            c = o["dev"] if o["dev"] > 0 else 0.3
            th = np.linspace(np.pi * (0.5 - 0.5 * max(c, 0.2)), np.pi * (0.5 + 0.5 * max(c, 0.2)), 40)
            ax.plot(0.5 * np.cos(th) * 1.02, H / 2 * np.sin(th) * 1.08, color="#7a5a2a", lw=3.5, zorder=3)
        elif o["type"] == 4:                                       # branchies
            for j in range(4):
                ax.plot([x - j * 0.015] * 2, [y * 0.5 - 0.03, y * 0.5 + 0.03], color=SERIES[7], lw=1, zorder=4)
        elif o["type"] == 5:                                       # lame photosynthétique
            l = min(rel, 2.0)
            d = 1 if dors >= 0 else -1
            ax.add_patch(Polygon([[x, y], [x - 0.25 * l, y + d * 0.5 * l], [x, y + d * l], [x + 0.25 * l, y + d * 0.5 * l]],
                                 closed=True, facecolor=SERIES[2], alpha=0.7, edgecolor=SERIES[5], zorder=1))
            ext[1] = max(ext[1], abs(y + d * l) + 0.05)
    ax.set_xlim(-ext[0], max(ext[0], 0.7))
    ax.set_ylim(-ext[1], ext[1])
    ax.set_aspect("equal")
    ax.axis("off")


def plot_bestiary(res, path, max_n=12):
    """Bestiaire : silhouettes des organismes marquants, dessinées d'après leurs gènes d'organes."""
    from .events import format_time
    best = [b for b in res.bestiary if b.get("organs")] or list(res.bestiary)
    if not best:
        return False                     # monde microbien : rien à dessiner
    best = sorted(best, key=lambda b: b["t"])[-max_n:]
    n = len(best)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), constrained_layout=True, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, b in zip(axes.ravel(), best):
        _draw_organism(ax, b)
        ax.set_title(f"{b['species']}\n{b['organization']}, {b['words']['taille']}, {b['words']['masse']} "
                     f"({format_time(b['t'])})", fontsize=9, loc="left")
    fig.suptitle(f"{res.planet_name} — bestiaire (profil, avant à droite, dos en haut ; organes à l'échelle du "
                 f"corps)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def plot_clock(res, path):
    """L'horloge adaptative : longueur de chaque pas au fil du temps, selon le régime."""
    if not res.clock:
        return False
    setup_style()
    t = np.array([c[0] for c in res.clock])
    dt = np.array([c[1] for c in res.clock], dtype=float)
    reg = np.array([c[2] for c in res.clock])
    fig, ax = plt.subplots(1, 1, figsize=(13, 4.6), constrained_layout=True)
    for k in ("G", "A", "B", "C", "O"):
        m = reg == k
        if m.any():
            lab, col = REGIME_STYLE[k]
            ax.scatter(t[m], dt[m], s=10 if k in ("G", "A") else 6, color=col, label=f"{lab} ({int(m.sum())} pas)",
                       linewidths=0, alpha=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("durée du pas (années)")
    ax.set_xlabel("temps depuis la naissance de l'étoile (Ma)")
    for y, lab in ((1.0 / 365.25, "1 jour"), (1.0 / 12.0, "1 mois"), (1.0, "1 an"), (1e3, "1000 ans"), (1e6, "1 Ma")):
        ax.axhline(y, color=AXIS, lw=0.6, zorder=0)
        ax.text(t.min(), y, f" {lab}", va="bottom", ha="left", fontsize=8, color=INK2)
    ax.legend(loc="center right")
    ax.set_title("Horloge adaptative : le temps ralentit quand un événement perturbe la vie", loc="left")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def plot_episode(res, index, path):
    """Séries d'un épisode rapide (pas de quelques jours à dix ans)."""
    f = res.fine
    if f is None or f.n == 0:
        return False
    m = f["episode"] == index
    if not m.any():
        return False
    ep = next((e for e in res.episodes if e.index == index), None)
    setup_style()
    y = f["year"][m]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True, constrained_layout=True)
    ax = axes.ravel()

    a = ax[0]
    a.fill_between(y, f["T_min"][m] - 273.15, f["T_max"][m] - 273.15, color=SERIES[0], alpha=0.15, linewidth=0,
                   label="min–max")
    a.plot(y, f["T_mean"][m] - 273.15, color=SERIES[0], label="moyenne")
    a.set_ylabel("°C")
    a.set_title("Température de surface", loc="left")
    a.legend(loc="upper left")

    a = ax[1]
    a.step(y, f["dt_years"][m], where="post", color=SERIES[6])
    a.set_yscale("log")
    a.set_ylabel("années")
    a.set_title("Durée du pas", loc="left")

    a = ax[2]
    _stack_guilds(a, y, lambda i: f[f"guild_{i}"][m], res.guild_names)
    a.set_ylabel("biomasse (relative)")
    a.set_title("Biomasse par mode de vie", loc="left")

    a = ax[3]
    ind = f["individuals"][m]
    if np.isfinite(ind).any() and np.nanmax(ind) > 0:
        a.plot(y, np.maximum(ind, 1.0), color=SERIES[7])
        a.set_yscale("log")
    a.set_ylabel("individus")
    a.set_title("Nombre d'individus", loc="left")

    a = ax[4]
    a.plot(y, f["n_strains"][m], color=SERIES[6], label="génotypes (souches)")
    a.plot(y, f["n_species"][m], color=SERIES[5], label="espèces")
    a.set_ylabel("nombre")
    a.set_title("Diversité", loc="left")
    a.legend(loc="upper left")

    a = ax[5]
    for i, (k, lab) in enumerate((("p_co2", "CO2"), ("p_o2", "O2"), ("p_ch4", "CH4"))):
        v = f[k][m]
        if np.isfinite(v).any() and np.nanmax(v) > 0:
            a.plot(y, np.maximum(v, 1e-12), color=SERIES[i], label=lab)
    a.set_yscale("log")
    a.set_ylabel("bar")
    a.set_title("Gaz de l'atmosphère", loc="left")
    a.legend(loc="upper left")
    for a in axes[-1]:
        a.set_xscale("symlog", linthresh=0.1)
        a.set_xlabel("années depuis le début de l'épisode (échelle logarithmique au-delà de 0,1 an)")
    title = f"{res.planet_name} — épisode {index}"
    if ep is not None:
        title += f" : {ep.cause} ({ep.years:.1f} ans, {ep.steps} pas)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def render_all(res, outdir, animation=True):
    os.makedirs(outdir, exist_ok=True)
    files = {}
    p = os.path.join(outdir, "series_temporelles.png")
    plot_timeseries(res, p)
    files["series"] = p
    p = os.path.join(outdir, "geophysique.png")
    plot_geophysics(res, p)
    files["geophysique"] = p
    if res.snapshots:
        from .events import format_time
        final = res.snapshots[-1]
        p = os.path.join(outdir, "cartes_finales.png")
        plot_state_maps(final, res.grid, p, f"{res.planet_name} — état à {format_time(final.time)}")
        files["cartes_finales"] = p
        # état au moment de la plus grande biomasse (ou à mi-parcours)
        best = max(res.snapshots, key=lambda s: float(s.biomass.sum()) if s.biomass is not None else -1)
        if best is not final:
            p = os.path.join(outdir, "cartes_apogee.png")
            plot_state_maps(best, res.grid, p, f"{res.planet_name} — état à {format_time(best.time)}")
            files["cartes_apogee"] = p
        p = os.path.join(outdir, "relief_sequence.png")
        if plot_relief_sequence(res, p):
            files["relief"] = p
    p = os.path.join(outdir, "horloge.png")
    if plot_clock(res, p):
        files["horloge"] = p
    if res.episodes:
        p = os.path.join(outdir, "episode_1.png")
        if plot_episode(res, res.episodes[0].index, p):
            files["episode_1"] = p
    p = os.path.join(outdir, "phylogenie.png")
    if plot_phylogeny(res, p):
        files["phylogenie"] = p
    p = os.path.join(outdir, "organisation.png")
    if plot_organization(res, p):
        files["organisation"] = p
    if getattr(res, "bestiary", None):
        p = os.path.join(outdir, "bestiaire.png")
        if plot_bestiary(res, p):
            files["bestiaire"] = p
    p = os.path.join(outdir, "accretion.png")
    if plot_accretion(res, p):
        files["accretion"] = p
    if animation:
        p = os.path.join(outdir, "animation.gif")
        try:
            if make_animation(res, p):
                files["animation"] = p
        except Exception:  # l'animation est un bonus : on n'échoue pas pour elle
            pass
    return files

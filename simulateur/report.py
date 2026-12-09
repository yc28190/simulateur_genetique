"""Rapport : fichiers texte/CSV/JSON et page HTML autonome."""

from __future__ import annotations

import html
import json
import os

import numpy as np

from . import genetics as gen

from .events import CATEGORIES, format_time
from .individuals import format_duration
from .lineage import KINDS
from .realtime import format_step, format_year
from .viz import render_all


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_data_files(res, outdir):
    os.makedirs(outdir, exist_ok=True)
    files = {}
    p = os.path.join(outdir, "chronique.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"Chronique de la planète {res.planet_name} (graine {res.config.seed})\n")
        f.write("=" * 72 + "\n")
        f.write(res.chronicle.to_text(3) + "\n")
    files["chronique"] = p
    p = os.path.join(outdir, "historique.csv")
    res.history.to_csv(p)
    files["historique"] = p
    p = os.path.join(outdir, "resume.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"résumé": res.summary, "configuration": res.config.to_dict(),
                   "événements": res.chronicle.to_list()}, f, ensure_ascii=False, indent=2, default=_json_default)
    files["resume"] = p
    if res.fine is not None and res.fine.n:
        p = os.path.join(outdir, "historique_episodes.csv")
        res.fine.to_csv(p)
        files["historique_episodes"] = p
    if res.clock:
        p = os.path.join(outdir, "horloge.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("t_Ma,pas_annees,regime\n")
            for t, dt, reg in res.clock:
                f.write(f"{t:.9f},{dt:.6g},{reg}\n")
        files["horloge"] = p
    if res.species:
        p = os.path.join(outdir, "especes.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("id,nom,parent,apparition_Ma,extinction_Ma,mode_de_vie,complexite,biomasse_max,T_opt_K,"
                    "taille,nombre_de_genes,genome_fondateur\n")
            for s in res.species:
                f.write(f"{s.sid},{s.name},{'' if s.parent is None else s.parent},{s.born:.1f},"
                        f"{'' if s.extinct is None else f'{s.extinct:.1f}'},{s.guild},{s.complexity},"
                        f"{s.peak_biomass:.4g},{s.traits.get('T_opt', float('nan')):.1f},"
                        f"{s.traits.get('size', float('nan')):.3f},"
                        f"{s.founder.n_genes},{gen.genome_to_string(s.founder)}\n")
        files["especes"] = p
    if res.lineages is not None and len(res.lineages):
        p = os.path.join(outdir, "lignees.csv")
        res.lineages.to_csv(p, {sp.sid: sp.name for sp in res.species})
        files["lignees"] = p
    if res.founding or res.biographies or res.genealogies:
        p = os.path.join(outdir, "vies.txt")
        with open(p, "w", encoding="utf-8") as f:
            for title, lines in life_sections(res):
                f.write(title + "\n" + "-" * len(title) + "\n")
                for ln in lines:
                    f.write(ln + "\n")
                f.write("\n")
        files["vies"] = p
    return files


def life_sections(res):
    """Récits : première population, vies d'individus, généalogies (titre, lignes de texte)."""
    out = []
    for fs in res.founding:
        lines = [f"[{format_duration(h)}] {txt}" for h, txt in fs["lines"]]
        out.append((f"Les premières heures de la vie ({format_time(fs['t'])}, {fs['species']})", lines))
    for b in res.biographies:
        head = (f"Vie d'un individu — {b['title']} ({format_time(b['t'])}) : {b['organization']}, "
                f"{b['body']['taille']}, {b['body']['masse']}")
        out.append((head, [f"[{format_duration(h)}] {txt}" for h, txt in b["lines"]]))
    for g in res.genealogies:
        counts = ", ".join(f"{n} {KINDS.get(k, k)}" for k, n in sorted(g["counts"].items(), key=lambda x: -x[1]))
        lines = [f"{g['n_mutations']} mutations établies depuis la première cellule : {counts}.",
                 "Étapes majeures :"]
        for t, k, txt in g["major"][:60]:
            lines.append(f"  {format_time(t):>10}  {txt}")
        if len(g["major"]) > 60:
            lines.append(f"  … et {len(g['major']) - 60} autres")
        out.append((f"Généalogie de {g['species']} ({g['organization']})", lines))
    return out


CSS = """
:root { --surface:#ffffff; --page:#f9f9f9; --ink:#191919; --ink2:#666666; --hair:#e7e7e7; --accent:#257de0; }
@media (prefers-color-scheme: dark) {
  :root { --surface:#191919; --page:#0b0b0b; --ink:#efefef; --ink2:#9c9c9c; --hair:#303030; --accent:#338ced; }
  img { background:#ffffff; }
}
body { margin:0; background:var(--page); color:var(--ink);
       font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1180px; margin:0 auto; padding:28px 20px 60px; }
h1 { font-size:30px; margin:0 0 4px; }
h2 { font-size:20px; margin:36px 0 10px; padding-bottom:6px; border-bottom:1px solid var(--hair); }
h3 { font-size:16px; margin:22px 0 6px; }
ul.life { margin:0; padding-left:18px; color:var(--ink); }
ul.life li { margin:2px 0; }
.sub { color:var(--ink2); margin:0 0 18px; }
.card { background:var(--surface); border:1px solid var(--hair); border-radius:10px; padding:16px 20px; }
.fate { font-size:17px; border-left:4px solid var(--accent); }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; }
.kv { background:var(--surface); border:1px solid var(--hair); border-radius:8px; padding:10px 12px; }
.kv .k { color:var(--ink2); font-size:12px; }
.kv .v { font-size:16px; font-weight:600; }
img { max-width:100%; border-radius:8px; border:1px solid var(--hair); }
ol.chron { list-style:none; padding:0; margin:0; }
ol.chron li { padding:5px 0; border-bottom:1px solid var(--hair); display:grid; grid-template-columns:150px 26px 1fr; }
ol.chron .t { color:var(--ink2); font-variant-numeric:tabular-nums; }
ol.chron li.i1 .m { font-weight:600; }
table { border-collapse:collapse; width:100%; font-size:13px; background:var(--surface); }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--hair); }
th { color:var(--ink2); font-weight:600; }
td.n { font-variant-numeric:tabular-nums; }
a { color:var(--accent); }
"""


def write_html(res, outdir, images: dict, data_files: dict):
    e = html.escape
    s = res.summary
    rel = lambda p: os.path.relpath(p, outdir)
    parts = [f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>{e(res.planet_name)} — simulation planétaire</title><style>{CSS}</style></head><body><main>"]
    parts.append(f"<h1>{e(res.planet_name)}</h1><p class='sub'>Simulation complète d'une planète, de l'accrétion à "
                 f"sa fin · graine {res.config.seed} · {e(res.star_description)} · calcul en {res.runtime_s:.0f} s</p>")
    parts.append(f"<div class='card fate'><strong>Destin :</strong> {e(res.fate)}</div>")

    # chiffres clés
    keys = ["masse (M⊕)", "rayon (km)", "gravité (m/s²)", "orbite initiale (UA)", "journée initiale (h)",
            "obliquité initiale (°)", "lune (masse relative)", "eau initiale (océans terrestres)",
            "température moyenne min/max (°C)", "durée avec océans liquides (Ga)", "apparition de la vie",
            "espèces apparues", "diversité maximale (espèces simultanées)", "extinction de la vie",
            "fin de la simulation"]
    parts.append("<h2>Fiche de la planète</h2><div class='grid'>")
    for k in keys:
        if k in s:
            v = s[k]
            if isinstance(v, tuple):
                v = f"{v[0]} / {v[1]}"
            parts.append(f"<div class='kv'><div class='k'>{e(k)}</div><div class='v'>{e(str(v))}</div></div>")
    parts.append("</div>")

    if s.get("grandes transitions"):
        names = {}
        parts.append("<h2>Grandes étapes de l'évolution</h2><table><tr><th>étape</th><th>date</th></tr>")
        for k, v in s["grandes transitions"].items():
            parts.append(f"<tr><td>{e(names.get(k, k))}</td><td class='n'>{e(v)}</td></tr>")
        parts.append("</table>")

    order = [("series", "Histoire de la planète"), ("relief", "La surface au fil du temps"),
             ("cartes_apogee", "Instantané au maximum de vie"), ("cartes_finales", "État final"),
             ("phylogenie", "Arbre du vivant"), ("organisation", "Taille des organismes"),
             ("bestiaire", "Bestiaire"),
             ("geophysique", "Géophysique et orbite"),
             ("accretion", "Formation par accrétion"), ("animation", "Animation")]
    for key, title in order:
        if key in images:
            parts.append(f"<h2>{e(title)}</h2><img src='{e(rel(images[key]))}' alt='{e(title)}'>")

    if res.clock:
        parts.append("<h2>Horloge adaptative</h2><p>Quand la planète est stable, le temps avance par pas de plusieurs "
                     "millions d'années et la vie évolue de mutation fixée en mutation fixée. Quand un événement la "
                     "perturbe (apparition de la vie, impact, climat qui bascule, innovation, oxygénation), le temps "
                     "ralentit : la planète est suivie de jour en jour tant que la vie compte peu d'individus, puis de "
                     "mois en mois et d'année en année, jusqu'au retour au calme.</p>")
        for k in ("horloge : pas par régime", "horloge : pas le plus court / le plus long", "épisodes rapides",
                  "durée totale des épisodes (années)", "générations par an (moyenne pendant les épisodes)"):
            if k in s:
                parts.append(f"<div class='kv'><div class='k'>{e(k)}</div><div class='v'>{e(str(s[k]))}</div></div>")
        if "horloge" in images:
            parts.append(f"<img src='{e(rel(images['horloge']))}' alt='horloge adaptative'>")
        if res.episodes:
            parts.append("<table><tr><th>épisode</th><th>début</th><th>cause</th><th>durée</th><th>pas</th>"
                         "<th>pas le plus court / long</th><th>fin</th></tr>")
            for ep in res.episodes[:200]:
                parts.append(f"<tr><td class='n'>{ep.index}</td><td class='n'>{e(format_time(ep.start_myr))}</td>"
                             f"<td>{e(ep.cause)}</td><td class='n'>{ep.years:.1f} ans</td><td class='n'>{ep.steps}</td>"
                             f"<td class='n'>{e(format_step(ep.dt_min))} / {e(format_step(ep.dt_max))}</td>"
                             f"<td>{e(ep.end_reason)}</td></tr>")
            parts.append("</table>")
        if "episode_1" in images:
            parts.append(f"<h2>Premier épisode, en détail</h2><img src='{e(rel(images['episode_1']))}' "
                         f"alt='premier épisode'>")

    if getattr(res, "bestiary", None):
        parts.append("<h2>Formes des organismes marquants</h2><table><tr><th>espèce</th><th>date</th>"
                     "<th>organisation</th><th>taille, masse</th><th>corps et organes</th></tr>")
        for b in sorted(res.bestiary, key=lambda b: b["t"]):
            parts.append(f"<tr><td><em>{e(b['species'])}</em></td><td class='n'>{e(format_time(b['t']))}</td>"
                         f"<td>{e(b['organization'])}</td><td>{e(b['words']['taille'])}, {e(b['words']['masse'])}</td>"
                         f"<td>{e(b['words'].get('corps', ''))}</td></tr>")
        parts.append("</table>")
    secs = life_sections(res)
    if secs:
        parts.append("<h2>Individus et lignées</h2><p>La première population est simulée cellule par cellule, "
                     "avec des mutations tirées au hasard à chaque division. Des individus sont ensuite suivis de "
                     "leur naissance à leur mort dans leur environnement réel (courants, prédateurs, climat). "
                     "Chaque mutation établie est enregistrée : on peut remonter l'ascendance d'un organisme "
                     "jusqu'à la première cellule.</p>")
        for title, lines in secs:
            parts.append(f"<h3>{e(title)}</h3><ul class='life'>")
            for ln in lines:
                parts.append(f"<li>{e(ln)}</li>")
            parts.append("</ul>")

    parts.append("<h2>Chronique</h2><ol class='chron'>")
    for ev in res.chronicle.filter(2):
        sym = CATEGORIES.get(ev.category, "•")
        parts.append(f"<li class='i{ev.importance}'><span class='t'>{e(format_time(ev.time))}</span>"
                     f"<span>{sym}</span><span class='m'>{e(ev.message)}</span></li>")
    parts.append("</ol>")

    if res.species:
        top = sorted(res.species, key=lambda sp: -sp.peak_biomass)[:25]
        parts.append("<h2>Espèces les plus prospères</h2><table><tr><th>espèce</th><th>apparition</th>"
                     "<th>extinction</th><th>mode de vie</th><th>organisation</th><th>T optimale</th></tr>")
        for sp in top:
            ext = format_time(sp.extinct) if sp.extinct is not None else "—"
            parts.append(f"<tr><td><em>{e(sp.name)}</em></td><td class='n'>{e(format_time(sp.born))}</td>"
                         f"<td class='n'>{e(ext)}</td><td>{e(sp.guild)}</td><td>{e(sp.complexity)}</td>"
                         f"<td class='n'>{sp.traits.get('T_opt', float('nan'))-273.15:.0f} °C</td></tr>")
        parts.append("</table>")

    parts.append("<h2>Données</h2><ul>")
    labels = {"chronique": "chronique complète (texte)", "historique": "séries temporelles (CSV)",
              "resume": "résumé et événements (JSON)", "especes": "toutes les espèces (CSV)",
              "historique_episodes": "séries des épisodes rapides, pas par pas (CSV)",
              "horloge": "durée et régime de chaque pas (CSV)",
              "lignees": "toutes les lignées et leurs mutations (CSV)",
              "vies": "première population, vies d'individus, généalogies (texte)"}
    for k, p in data_files.items():
        parts.append(f"<li><a href='{e(rel(p))}'>{e(labels.get(k, k))}</a></li>")
    parts.append("</ul></main></body></html>")
    p = os.path.join(outdir, "rapport.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return p


def write_report(res, outdir, animation=True):
    os.makedirs(outdir, exist_ok=True)
    data = write_data_files(res, outdir)
    images = render_all(res, os.path.join(outdir, "figures"), animation=animation)
    page = write_html(res, outdir, images, data)
    return page, images, data

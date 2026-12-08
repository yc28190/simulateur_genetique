"""Rapport : fichiers texte/CSV/JSON et page HTML autonome."""

from __future__ import annotations

import html
import json
import os

import numpy as np

from .events import CATEGORIES, format_time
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
    rt = getattr(res, "realtime", None)
    if rt is not None:
        p = os.path.join(outdir, "historique_temps_reel.csv")
        rt.history.to_csv(p)
        files["historique_temps_reel"] = p
        p = os.path.join(outdir, "chronique_temps_reel.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"Phase temps réel de {res.planet_name} : {rt.years:.1f} ans, pas de {format_step(rt.years_per_step)} "
                    f"({rt.end_reason})\n" + "=" * 72 + "\n")
            f.write("\n".join(ev.line() for ev in rt.events) + "\n")
        files["chronique_temps_reel"] = p
    if res.species:
        p = os.path.join(outdir, "especes.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("id,nom,parent,apparition_Ma,extinction_Ma,mode_de_vie,complexite,biomasse_max,T_opt_K,"
                    "taille,genome_fondateur\n")
            for s in res.species:
                f.write(f"{s.sid},{s.name},{'' if s.parent is None else s.parent},{s.born:.1f},"
                        f"{'' if s.extinct is None else f'{s.extinct:.1f}'},{s.guild},{s.complexity},"
                        f"{s.peak_biomass:.4g},{s.traits.get('T_opt', float('nan')):.1f},"
                        f"{s.traits.get('size', float('nan')):.3f},"
                        f"{''.join(f'{int(x):04x}' for x in s.founder)}\n")
        files["especes"] = p
    return files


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
        names = {"chimio": "chimiolithotrophie", "methano": "méthanogenèse", "anox": "photosynthèse anoxygénique",
                 "oxy": "photosynthèse oxygénique", "resp": "respiration aérobie", "euk": "cellules complexes",
                 "multi": "multicellularité", "land": "tapis microbiens terrestres", "plants": "plantes terrestres",
                 "animals": "animaux", "big": "grands animaux"}
        parts.append("<h2>Grandes étapes de l'évolution</h2><table><tr><th>étape</th><th>date</th></tr>")
        for k, v in s["grandes transitions"].items():
            parts.append(f"<tr><td>{e(names.get(k, k))}</td><td class='n'>{e(v)}</td></tr>")
        parts.append("</table>")

    order = [("series", "Histoire de la planète"), ("relief", "La surface au fil du temps"),
             ("cartes_apogee", "Instantané au maximum de vie"), ("cartes_finales", "État final"),
             ("phylogenie", "Arbre du vivant"), ("geophysique", "Géophysique et orbite"),
             ("accretion", "Formation par accrétion"), ("animation", "Animation")]
    for key, title in order:
        if key in images:
            parts.append(f"<h2>{e(title)}</h2><img src='{e(rel(images[key]))}' alt='{e(title)}'>")

    rt = getattr(res, "realtime", None)
    if rt is not None:
        parts.append(f"<h2>Phase temps réel</h2><p>Après l'apparition de la vie, la planète est suivie par pas de "
                     f"{format_step(rt.years_per_step)} : saisons, climat transitoire, éruptions, atmosphère, "
                     f"populations, générations et mutations. Durée : {rt.years:.1f} ans ({e(rt.end_reason)}).</p>")
        for k in ("générations par an (moyenne)", "mutants tirés / établis",
                  "température en temps réel min/max (°C)"):
            if k in s:
                parts.append(f"<div class='kv'><div class='k'>{e(k)}</div><div class='v'>{e(str(s[k]))}</div></div>")
        if "temps_reel" in images:
            parts.append(f"<img src='{e(rel(images['temps_reel']))}' alt='phase temps réel'>")
        if rt.events:
            parts.append("<ol class='chron'>")
            for ev in rt.events[-200:]:
                sym = CATEGORIES.get(ev.category, "•")
                parts.append(f"<li><span class='t'>{e(format_year(ev.year))}</span><span>{sym}</span>"
                             f"<span class='m'>{e(ev.message)}</span></li>")
            parts.append("</ol>")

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
              "historique_temps_reel": "séries annuelles de la phase temps réel (CSV)",
              "chronique_temps_reel": "chronique de la phase temps réel (texte)"}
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

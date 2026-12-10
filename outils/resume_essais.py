"""Tableau récapitulatif des essais de cols (fichiers JSON de ``outils.essai_cols``).

    python -m outils.resume_essais sorties/essais
    python -m outils.resume_essais docs/essais_cols        # essais documentés (décembre 2026)

Pour chaque planète : date de la photosynthèse oxygénique et de la multicellularité (≥ 16 cellules), adhésine
maximale, plus grand nombre de cellules, organes (lignées où un organe naît ; développement maximal parmi les
souches de plus de 0,5 % de la biomasse), cols franchis par tunnel stochastique, durée du calcul.
Lit aussi l'ancien format des premiers essais (clés ``transitions`` et ``oxy_t``).
"""

from __future__ import annotations

import glob
import json
import os
import sys


def row(d: dict) -> dict:
    tr = d.get("transitions_Ma", d.get("transitions", {}))
    track = d.get("suivi", d.get("oxy_t", []))
    kinds = d.get("sortes_de_lignees", d.get("kinds", {}))
    adh = max((x[2] for x in track), default=0.0)
    cells = max((x[3] for x in track), default=0)
    dev = max((x[6] for x in track if len(x) > 6), default=None)
    return {
        "planète": f"{d.get('mode', '')}{d.get('graine', d.get('seed', ''))}",
        "O2 photo (Ma)": tr.get("photosynthèse oxygénique", "—"),
        "≥16 cellules (Ma)": tr.get("multicellularité", "—"),
        "adhésine max": adh,
        "cellules max": cells,
        "lignées à organe": kinds.get("organe_nouveau", 0),
        "dév. organe max": "—" if dev is None else dev,
        "cols franchis": d.get("cols_franchis", d.get("tunnels", 0)),
        "calcul (s)": d.get("secondes", d.get("seconds", "")),
    }


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "sorties/essais"
    rows = [row(json.load(open(p))) for p in sorted(glob.glob(os.path.join(folder, "*.json")))]
    if not rows:
        print(f"Aucun essai dans {folder}.")
        return
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()

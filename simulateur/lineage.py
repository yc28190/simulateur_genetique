"""Registre des lignées : l'arbre généalogique de toutes les mutations qui se sont établies.

Chaque souche de la biosphère est une **lignée** : un génotype né d'un parent par une mutation précise
(un bit d'un trait, une enzyme améliorée, un gène dupliqué, reçu d'une voisine ou né d'ADN non codant,
un gène perdu). On garde, pour chaque lignée : son parent, sa date et son lieu de naissance, la mutation
qui l'a créée, son espèce, la date de sa disparition et le nombre maximal d'individus atteint.

On peut ainsi remonter l'ascendance de n'importe quel organisme jusqu'à la première cellule, mutation
après mutation, et suivre la descendance d'une lignée.
"""

from __future__ import annotations

import numpy as np

# catégories de mutations
KINDS = {
    "origine": "première cellule",
    "trait": "mutation ponctuelle d'un trait",
    "ponctuelle": "mutation ponctuelle d'un gène",
    "affinage": "enzyme affinée",
    "remaniement": "gène remanié (nouvelle fonction)",
    "duplication": "duplication de gène",
    "transfert": "transfert horizontal de gène",
    "naissance": "naissance d'un gène",
    "perte": "perte d'un gène",
    "recolonisation": "recolonisation depuis la croûte",
    "organe": "organe modifié",
    "silence": "gène rendu silencieux",
    "réveil": "gène silencieux réexprimé",
    "dérive": "dérive neutre de gènes silencieux",
    "organe_nouveau": "naissance d'un organe",
    "organe_dupliqué": "duplication d'un organe",
    "organe_perdu": "perte d'un organe",
}


class LineageBook:
    def __init__(self):
        self.parent: list[int] = []
        self.born: list[float] = []
        self.ended: list[float | None] = []
        self.species: list[int] = []
        self.cell: list[int] = []
        self.kind: list[str] = []
        self.text: list[str] = []
        self.major: list[bool] = []
        self.n_genes: list[int] = []
        self.peak: list[float] = []        # nombre maximal d'individus

    def __len__(self):
        return len(self.parent)

    def new(self, parent, t, species, cell, kind, text, major, n_genes) -> int:
        self.parent.append(-1 if parent is None else int(parent))
        self.born.append(float(t))
        self.ended.append(None)
        self.species.append(int(species))
        self.cell.append(int(cell))
        self.kind.append(kind)
        self.text.append(text)
        self.major.append(bool(major))
        self.n_genes.append(int(n_genes))
        self.peak.append(0.0)
        return len(self.parent) - 1

    def end(self, lid, t):
        if 0 <= lid < len(self.ended) and self.ended[lid] is None:
            self.ended[lid] = float(t)

    def update_peak(self, lids, counts):
        for lid, n in zip(lids, counts):
            if n > self.peak[lid]:
                self.peak[lid] = float(n)

    def ancestry(self, lid) -> list[int]:
        """Lignées de la première cellule jusqu'à ``lid`` (incluse)."""
        out = []
        seen = set()
        while lid >= 0 and lid not in seen:
            seen.add(lid)
            out.append(lid)
            lid = self.parent[lid]
        return out[::-1]

    def descendants(self, lid) -> int:
        """Nombre de lignées issues de ``lid``."""
        children = {}
        for i, p in enumerate(self.parent):
            children.setdefault(p, []).append(i)
        n, stack = 0, [lid]
        while stack:
            for c in children.get(stack.pop(), []):
                n += 1
                stack.append(c)
        return n

    def summary(self, lid) -> dict:
        """Ascendance d'une lignée : nombre de mutations de chaque sorte et étapes majeures."""
        path = self.ancestry(lid)
        counts = {}
        for i in path[1:]:
            counts[self.kind[i]] = counts.get(self.kind[i], 0) + 1
        major = [(self.born[i], self.kind[i], self.text[i]) for i in path if self.major[i]]
        return {"path": path, "n_mutations": len(path) - 1, "counts": counts, "major": major}

    def to_csv(self, path, species_names=None, format_time=None):
        fmt = format_time or (lambda x: f"{x:.6f}")
        with open(path, "w", encoding="utf-8") as f:
            f.write("lignee,parent,naissance_Ma,disparition_Ma,espece,cellule,mutation,description,majeure,"
                    "nombre_de_genes,individus_max\n")
            for i in range(len(self.parent)):
                sp = self.species[i]
                name = species_names.get(sp, str(sp)) if species_names else str(sp)
                end = "" if self.ended[i] is None else f"{self.ended[i]:.6f}"
                text = self.text[i].replace('"', "'")
                f.write(f"{i},{'' if self.parent[i] < 0 else self.parent[i]},{self.born[i]:.6f},{end},"
                        f"{name},{self.cell[i]},{self.kind[i]},\"{text}\",{int(self.major[i])},{self.n_genes[i]},"
                        f"{self.peak[i]:.3g}\n")


def describe_mutation(biochem, gen, g0, g1, make, comp0, comp1, ph0=None, ph1=None) -> tuple[str, str, bool]:
    """Décrit la mutation qui transforme le génome g0 en g1 : (catégorie, texte, majeure ?).

    Une mutation est « majeure » quand elle change nettement une fonction (activité d'un composant qui
    varie de plus de 0,1) ou le plan du corps (nombre de cellules, taille des cellules doublée).
    """
    names = [n.replace("_", " ") for n in biochem.component_names]
    kind = make[0]
    if kind in ("module", "mod_del", "mod_dup", "mod_birth"):
        from .morphology import describe_module_change
        return describe_module_change(g0, make)
    from .biochem import ACTIVE_MIN

    def gene_words(gene):
        a = biochem.gene_activity(np.asarray(gene).reshape(1, -1))[0]
        if a.max() >= ACTIVE_MIN:
            k = int(np.argmax(a))
            return f"{names[k]} (activité {a[k]:.2f})", True
        if a.max() > 0:
            k = int(np.argmax(a))
            return f"activité secondaire de {names[k]} ({a[k]:.1e})", False
        return "sans fonction", False

    dcomp = np.asarray(comp1, dtype=float) - np.asarray(comp0, dtype=float)
    k_best = int(np.argmax(np.abs(dcomp))) if dcomp.size else 0
    func = bool(dcomp.size and abs(dcomp[k_best]) > 0.1)
    if kind == "pair":
        k1, t1, m1 = describe_mutation(biochem, gen, g0, gen.apply_mutation(g0, make[1]), make[1], comp0, comp0)
        k2, t2, m2 = describe_mutation(biochem, gen, gen.apply_mutation(g0, make[1]), g1, make[2], comp0, comp1)
        return k2, f"{t2} (col franchi : après « {t1} »)", True
    if kind == "dupgene":
        w, ok = gene_words(g0.genes[make[1]])
        return "duplication", f"duplication du gène {w}", ok and func
    if kind == "silence":
        w, ok = gene_words(g0.genes[make[1]])
        return "silence", f"le gène {w} cesse d'être exprimé (copie silencieuse)", func
    if kind == "activate":
        w, ok = gene_words(g0.genes[make[1]])
        return "réveil", f"un gène silencieux s'exprime de nouveau : {w}", func or ok
    if kind == "drift":
        n_bits = int(sum(bin(int(a) ^ int(b)).count("1") for a, b in zip(g0.genes.ravel(), make[1].ravel())))
        return "dérive", f"dérive neutre : {n_bits} bits changent dans {g0.n_silent} gène(s) silencieux", False

    def act(k):
        return f"activité {comp0[k]:.2f} → {comp1[k]:.2f}"

    if kind == "traits":
        locus = int(np.flatnonzero(g0.traits != g1.traits)[0]) if (g0.traits != g1.traits).any() else 0
        v0 = float(gen.GRAY[g0.traits[locus]])
        v1 = float(gen.GRAY[g1.traits[locus]])
        name = gen.TRAIT_NAMES[locus]
        if locus == gen.T_OPT:
            text = f"{name} : {240 + 160 * v0:.0f} K → {240 + 160 * v1:.0f} K"
        else:
            text = f"{name} : {v0:.2f} → {v1:.2f}"
        body = False
        if ph0 is not None and ph1 is not None:
            n0, n1 = float(ph0["n_cells"]), float(ph1["n_cells"])
            r0, r1 = float(ph0["cell_radius"]), float(ph1["cell_radius"])
            body = (n0 != n1) or abs(np.log2(r1 / r0)) >= 1.0 / 3.0
            if n0 != n1:
                text += f" (organisme de {n0:.3g} → {n1:.3g} cellules)"
        return "trait", text, body
    if kind == "del":
        i = make[1]
        w, ok = gene_words(g0.genes[i])
        silent = " silencieux" if g0.mask()[i] else ""
        return "perte", f"perte d'un gène{silent} ({w})", func
    if kind == "mod":
        i = make[1]
        c = make[3] if len(make) > 3 else k_best
        sub = make[4] if len(make) > 4 else "climb"
        if sub == "climb":
            return "affinage", f"affinage de la protéine {names[c]} ({act(c)})", func
        return "remaniement", f"un gène se remanie en {names[c]} ({act(c)})", func
    # ajout d'un gène
    origin = make[2] if len(make) > 2 else "dup"
    info = make[3] if len(make) > 3 else None
    what, _ = gene_words(make[1])
    if origin == "hgt":
        src = f" de {info}" if info else ""
        return "transfert", f"reçoit par transfert horizontal{src} un gène : {what}", func
    if origin == "birth":
        return "naissance", f"un gène naît d'ADN non codant : {what}", func
    return "duplication", f"un gène dupliqué : {what}", func

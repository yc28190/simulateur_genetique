"""Génération de noms (planète, continents, espèces) — purement décoratif.

Les noms sont tirés d'un générateur de syllabes déterministe (graine) : ils
rendent la chronique lisible (« le supercontinent Vasharo se fracture… »).
"""

from __future__ import annotations

import numpy as np

_ONSETS = ["", "b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "th", "kr", "dr",
           "st", "pl", "tr", "gl", "sh", "ch", "br", "gr", "vr", "x"]
_VOWELS = ["a", "e", "i", "o", "u", "ae", "ia", "ou", "ei", "y"]
_CODAS = ["", "", "", "n", "r", "s", "l", "th", "x", "m"]

_LAT_GENUS_END = ["us", "a", "ium", "ella", "ia", "ops", "on", "ix", "obacter", "ococcus", "oderma", "omyces"]


class NameGenerator:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.used: set[str] = set()

    def _syllable(self) -> str:
        r = self.rng
        return (_ONSETS[int(r.integers(len(_ONSETS)))] + _VOWELS[int(r.integers(len(_VOWELS)))]
                + _CODAS[int(r.integers(len(_CODAS)))])

    def word(self, n_min=2, n_max=3) -> str:
        for _ in range(50):
            n = int(self.rng.integers(n_min, n_max + 1))
            w = "".join(self._syllable() for _ in range(n))
            w = w[:12]
            if len(w) >= 4 and w not in self.used:
                self.used.add(w)
                return w.capitalize()
        return ("X" + str(len(self.used))).capitalize()

    def planet(self) -> str:
        return self.word(2, 3)

    def landmass(self) -> str:
        return self.word(2, 3) + self.rng.choice(["ia", "a", "ea", "ana", "or", "ide"])

    def genus(self) -> str:
        base = self.word(1, 2).lower()
        return (base + _LAT_GENUS_END[int(self.rng.integers(len(_LAT_GENUS_END)))]).capitalize()

    @staticmethod
    def epithet(traits: dict) -> str:
        """Épithète spécifique descriptive (latin de fantaisie) d'après le phénotype."""
        T = traits.get("T_opt", 300.0)
        if traits.get("land", False):
            return "terrestris"
        if traits.get("oxygenic", 0) > 0.3:
            return "oxygenica" if T < 330 else "thermoxygenica"
        if traits.get("ps1", 0) > 0.3:
            return "phototropha"
        if traits.get("methano", 0) > 0.3:
            return "methanogenes"
        if traits.get("chemo", 0) > 0.3:
            return "hydrogenovora"
        if traits.get("hetero", 0) > 0.6 and traits.get("resp", 0) > 0.3:
            return "aerovora" if traits.get("size", 0) < 0.8 else "magna"
        if T > 345:
            return "hyperthermophila"
        if T > 320:
            return "thermophila"
        if T < 275:
            return "psychrophila"
        return "primigenia"

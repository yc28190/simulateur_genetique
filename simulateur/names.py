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
        """Épithète spécifique descriptive (latin de fantaisie) d'après le mode de vie et le phénotype."""
        T = traits.get("T_opt", 300.0)
        guild = traits.get("guild")
        if guild is None:      # déduit du phénotype si le mode de vie n'est pas fourni
            if traits.get("oxygenic", 0) > 0.3:
                guild = 3
            elif traits.get("ps1", 0) > 0.3:
                guild = 2
            elif traits.get("methano", 0) > 0.3:
                guild = 1
            elif traits.get("chemo", 0) > 0.3:
                guild = 0
            else:
                guild = 5 if traits.get("resp", 0) > 0.3 else 4
        if guild == 3:
            if traits.get("desicc", 0) > 0.6:
                return "terrestris"
            return "oxygenica" if T < 330 else "thermoxygenica"
        if guild == 2:
            return "phototropha" if T < 330 else "thermophototropha"
        if guild == 1:
            return "methanogenes" if T < 345 else "hyperthermomethanogenes"
        if guild == 0:
            if T > 345:
                return "hyperthermophila"
            return "hydrogenovora" if T > 290 else "psychrophila"
        if guild == 5:
            size = traits.get("size", 0)
            return "magna" if size > 0.8 else ("aerovora" if size > 0.4 else "respirans")
        if T > 330:
            return "thermofermentans"
        return "fermentans"

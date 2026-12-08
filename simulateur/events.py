"""Chronique des événements et séries temporelles de la simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CATEGORIES = {
    "étoile": "★", "formation": "◎", "intérieur": "◉", "tectonique": "▲", "volcanisme": "♨",
    "climat": "☀", "océan": "≈", "atmosphère": "☁", "impact": "☄", "chimie": "⚗",
    "vie": "✿", "évolution": "🧬", "extinction": "✝", "fin": "■", "horloge": "⏱",
}


def format_time(t_myr: float) -> str:
    """Temps depuis la naissance de l'étoile, lisible."""
    if t_myr < 0.9995:
        return f"{t_myr*1000:.0f} ka"
    if t_myr < 999.5:
        return f"{t_myr:.0f} Ma"
    return f"{t_myr/1000:.2f} Ga"


@dataclass
class Event:
    time: float
    category: str
    message: str
    importance: int = 2      # 1 majeur, 2 normal, 3 détail

    def line(self) -> str:
        sym = CATEGORIES.get(self.category, "•")
        return f"[{format_time(self.time):>9}] {sym} {self.message}"


class Chronicle:
    def __init__(self, log=None):
        self.events: list[Event] = []
        self.log = log
        self._last: dict[str, float] = {}

    def add(self, t, category, message, importance=2, throttle_key=None, throttle_myr=0.0):
        """Ajoute un événement ; ``throttle_key`` évite les répétitions trop rapprochées."""
        if throttle_key is not None:
            last = self._last.get(throttle_key)
            if last is not None and t - last < throttle_myr:
                return None
            self._last[throttle_key] = t
        ev = Event(float(t), category, message, importance)
        self.events.append(ev)
        if self.log is not None and importance <= 2:
            self.log(ev.line())
        return ev

    def filter(self, max_importance=2, categories=None):
        return [e for e in self.events if e.importance <= max_importance
                and (categories is None or e.category in categories)]

    def to_text(self, max_importance=3) -> str:
        return "\n".join(e.line() for e in self.events if e.importance <= max_importance)

    def to_list(self):
        return [dict(time=e.time, category=e.category, message=e.message, importance=e.importance)
                for e in self.events]


class History:
    """Séries temporelles : une liste par variable."""

    def __init__(self):
        self.data: dict[str, list] = {}
        self.n = 0

    def record(self, **values):
        for k in values:
            if k not in self.data:
                self.data[k] = [np.nan] * self.n
        for k, lst in self.data.items():
            v = values.get(k, np.nan)
            lst.append(float(v) if v is not None else np.nan)
        self.n += 1

    def __getitem__(self, key):
        return np.asarray(self.data.get(key, [np.nan] * self.n), dtype=float)

    def keys(self):
        return list(self.data.keys())

    def to_csv(self, path):
        keys = self.keys()
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for i in range(self.n):
                f.write(",".join(f"{self.data[k][i]:.6g}" for k in keys) + "\n")

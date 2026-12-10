"""Configuration de la simulation et générateurs aléatoires reproductibles."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np


@dataclass
class SimConfig:
    """Paramètres d'une simulation.

    Toute la stochasticité découle de ``seed`` : deux simulations avec la même
    graine et la même configuration donnent exactement le même résultat.
    """

    seed: int = 42

    # Grille de surface (latitude x longitude)
    nlat: int = 48
    nlon: int = 96

    # Pas de temps géologique de base [Myr] et durée maximale [Myr]
    dt_myr: float = 5.0
    dt_early_myr: float = 1.0          # pas pendant les 300 premiers Myr
    max_time_myr: float = 14000.0

    # Étoile et orbite visée par le disque protoplanétaire
    star_mass: float = 1.0             # masses solaires
    orbit_au: float = 1.0              # rayon central du disque d'embryons [UA]

    # Accrétion (N-corps)
    n_embryos: int = 30                # embryons « oligarques » (taille ~ Mars)
    accretion_inflation: float = 130.0 # facteur de grossissement des rayons (accélère l'accrétion)
    accretion_sim_years: float = 1000.0
    disk_mass_earth: Optional[float] = None   # masse solide du disque (None = aléatoire)

    # Surcharges optionnelles (None = émergent / aléatoire)
    obliquity_deg: Optional[float] = None
    water_mass_fraction: Optional[float] = None
    moon_mass_ratio: Optional[float] = None    # masse de la lune / masse de la planète (0 = pas de lune)
    day_length_h: Optional[float] = None       # durée du jour juste après le dernier impact géant [h]
    final_orbit_au: Optional[float] = None     # demi-grand axe final de la planète [UA]
    eccentricity: Optional[float] = None       # excentricité orbitale finale

    # Climat
    climate_iterations: int = 120

    # Océan : recalcul des courants tous les N pas
    currents_every: int = 4

    # Chimie prébiotique
    prebiotic_reactors: int = 4
    prebiotic_steps: int = 14

    # Biosphère
    max_strains: int = 220
    bio_substep_myr: float = 0.5       # durée d'un sous-pas biologique (générations successives)
    mutants_per_myr: int = 30          # mutants individuels tirés par Ma (mode vie géologique)
    mut_parents: int = 10              # lignées principales dont toutes les mutations sont évaluées
    mut_cells: int = 6                 # régions où les mutations de chaque lignée sont évaluées
    stable_rounds: int = 20            # manches de balayages sélectifs au plus par pas stable

    # Arrêt (la simulation peut ensuite être reprise là où elle s'est arrêtée)
    max_minutes: Optional[float] = None    # temps de calcul maximal [minutes]
    max_steps: Optional[int] = None        # nombre maximal de pas

    # Sorties
    snapshot_every_myr: float = 250.0
    film_every_myr: float = 10.0        # image légère de la planète pour le film (0 : aucune ; voir film.py)
    checkpoint_every_myr: float = 0.0   # point de reprise (état complet) tous les N Ma dans <sortie>/reprises/
    pause_at_myr: Optional[float] = None  # suspend la simulation dès que ce temps est atteint (visionneuse)
    pause_before_myr: Optional[float] = None  # suspend avant le premier pas qui dépasserait ce temps
    output_dir: Optional[str] = None
    verbose: bool = True

    def to_dict(self):
        return asdict(self)


PRESETS = {
    # rapide : test / aperçu (~1 minute)
    "rapide": dict(nlat=32, nlon=64, dt_myr=10.0, dt_early_myr=2.0, n_embryos=24,
                   accretion_sim_years=700.0, climate_iterations=80, max_strains=160,
                   bio_substep_myr=1.0, mutants_per_myr=20,
                   prebiotic_reactors=3, prebiotic_steps=10, snapshot_every_myr=500.0),
    # standard : bon compromis
    "standard": dict(),
    # complet : pour une simulation entière de 24 à 48 h de calcul (grille plus fine, pas géologiques
    # de 2,5 Ma, plus de lignées suivies et de mutations évaluées)
    "complet": dict(nlat=48, nlon=96, dt_myr=2.5, dt_early_myr=1.0, n_embryos=40, accretion_sim_years=1500.0,
                    climate_iterations=160, max_strains=300, mut_parents=20, mut_cells=10, stable_rounds=30,
                    prebiotic_reactors=6, prebiotic_steps=20, snapshot_every_myr=100.0),
    # fin : plus de résolution, plus lent
    "fin": dict(nlat=64, nlon=128, dt_myr=2.5, n_embryos=40, accretion_sim_years=1500.0,
                climate_iterations=160, max_strains=300, prebiotic_reactors=6,
                bio_substep_myr=0.25, mutants_per_myr=40,
                prebiotic_steps=20, snapshot_every_myr=200.0),
}


def make_config(preset: str = "standard", **overrides) -> SimConfig:
    if preset not in PRESETS:
        raise ValueError(f"Préréglage inconnu : {preset!r} (choix : {', '.join(PRESETS)})")
    params = dict(PRESETS[preset])
    params.update({k: v for k, v in overrides.items() if v is not None})
    return SimConfig(**params)


class RandomStreams:
    """Flux aléatoires indépendants par sous-système.

    Chaque module tire ses nombres aléatoires de son propre flux : modifier un
    module ne change pas la séquence aléatoire des autres.
    """

    NAMES = ("star", "accretion", "formation", "interior", "tectonics", "volcanism",
             "impacts", "climate", "prebiotic", "biosphere", "names", "misc")

    def __init__(self, seed: int):
        ss = np.random.SeedSequence(seed)
        children = ss.spawn(len(self.NAMES))
        self._gens = {n: np.random.default_rng(c) for n, c in zip(self.NAMES, children)}

    def __getitem__(self, name: str) -> np.random.Generator:
        return self._gens[name]

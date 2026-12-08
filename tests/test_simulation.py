"""Test de bout en bout : une petite simulation complète et reproductible."""

import numpy as np

from simulateur.config import make_config
from simulateur.simulation import Simulation


def _petite(seed=11, **over):
    return make_config("rapide", seed=seed, nlat=16, nlon=32, n_embryos=14, accretion_sim_years=300.0,
                       max_time_myr=400.0, dt_myr=10.0, dt_early_myr=5.0, climate_iterations=40,
                       prebiotic_reactors=2, prebiotic_steps=4, max_strains=40, verbose=False,
                       **({"realtime_years": 3} | over))


def test_simulation_complete_reproductible():
    r1 = Simulation(_petite()).run()
    r2 = Simulation(_petite()).run()
    assert r1.planet_name == r2.planet_name
    assert r1.history.n > 5
    assert np.allclose(r1.history["T_mean"], r2.history["T_mean"], equal_nan=True)
    assert len(r1.chronicle.events) > 5
    assert r1.snapshots
    assert r1.summary["masse (M⊕)"] > 0


def test_rapport(tmp_path):
    from simulateur.report import write_report
    res = Simulation(_petite(3)).run()
    page, images, data = write_report(res, str(tmp_path), animation=False)
    assert (tmp_path / "rapport.html").exists()
    assert "series" in images and "historique" in data


def test_reproductible_entre_processus():
    """Même graine => même planète, quel que soit l'ordre de hachage de Python."""
    import os
    import subprocess
    import sys
    # planète océanique imposée : la chimie prébiotique tourne (sensible à l'ordre des sets)
    code = ("from tests.test_simulation import _petite\n"
            "from simulateur.simulation import Simulation\n"
            "s = Simulation(_petite(13, water_mass_fraction=6e-4))\n"
            "r = s.run()\n"
            "assert s.prebio.total_reactor_time > 0\n"
            "print(r.planet_name, len(r.chronicle.events), repr(round(float(r.history['T_mean'][-1]), 6)),"
            " sum(x.n_catalyzed for x in s.prebio.reactors), s.prebio.max_length,"
            " r.summary.get('apparition de la vie'))\n")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    outs = []
    for hs in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONPATH=root)
        outs.append(subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True,
                                   text=True, check=True).stdout)
    assert outs[0] == outs[1]


def test_phase_temps_reel_et_reprise(tmp_path):
    """La vie apparaît : la simulation passe en temps réel, puis reprend après sauvegarde."""
    import pickle
    from simulateur.report import write_report
    sim = Simulation(_petite(13, water_mass_fraction=6e-4, realtime_years=2))
    res = sim.run()
    rt = res.realtime
    assert rt is not None and abs(rt.years - 2.0) < 1e-9
    assert rt.history.n == 24                                  # pas d'un mois
    assert np.allclose(np.diff(rt.history["year"]), 1.0 / 12.0)
    # saisons : la température varie au fil des mois
    assert np.ptp(rt.history["T_max"]) > 0.5
    # la géologie s'est arrêtée à l'apparition de la vie
    assert res.end_time == sim.realtime.h["t"]
    page, images, data = write_report(res, str(tmp_path), animation=False)
    assert "temps_reel" in images and "historique_temps_reel" in data
    sim2 = pickle.loads(pickle.dumps(sim))
    res2 = sim2.continue_realtime(1)
    assert abs(res2.realtime.years - 3.0) < 1e-9 and res2.realtime.history.n == 36


def test_mode_vie_geologique():
    res = Simulation(_petite(13, water_mass_fraction=6e-4, realtime=False)).run()
    assert res.realtime is None
    assert res.end_time > 300.0

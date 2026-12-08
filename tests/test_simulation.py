"""Test de bout en bout : une petite simulation complète et reproductible."""

import numpy as np

from simulateur.config import make_config
from simulateur.simulation import Simulation


def _petite(seed=11, **over):
    params = dict(nlat=16, nlon=32, n_embryos=14, accretion_sim_years=300.0, max_time_myr=400.0, dt_myr=10.0,
                  dt_early_myr=5.0, climate_iterations=40, prebiotic_reactors=2, prebiotic_steps=4, max_strains=40,
                  verbose=False)
    params.update(over)
    return make_config("rapide", seed=seed, **params)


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
            "s = Simulation(_petite(13, water_mass_fraction=6e-4, max_steps=60))\n"
            "r = s.run()\n"
            "assert s.prebio.total_reactor_time > 0\n"
            "print(r.planet_name, len(r.chronicle.events), repr(round(float(r.history['T_mean'][-1]), 6)),"
            " sum(x.n_catalyzed for x in s.prebio.reactors), s.prebio.max_length,"
            " r.summary.get('apparition de la vie'), len(r.clock), repr(round(r.clock[-1][1], 9)))\n")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    outs = []
    for hs in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONPATH=root)
        outs.append(subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True,
                                   text=True, check=True).stdout)
    assert outs[0] == outs[1]


def test_horloge_adaptative_et_reprise(tmp_path):
    """La vie apparaît : le temps ralentit (jours, puis mois…) ; la simulation suspendue reprend."""
    import pickle
    from simulateur.report import write_report
    sim = Simulation(_petite(13, water_mass_fraction=6e-4, max_steps=60))
    res = sim.run()
    assert res.paused and res.summary["apparition de la vie"] != "jamais"
    reg = [c[2] for c in res.clock]
    dts = np.array([c[1] for c in res.clock])
    assert "G" in reg and "C" in reg and "B" in reg      # géologie, individus, populations
    assert dts.min() < 0.01 and dts.max() >= 1e6          # de quelques jours à des millions d'années
    assert sim.episode is not None or res.episodes
    page, images, data = write_report(res, str(tmp_path), animation=False)
    assert "horloge" in images and "historique_episodes" in data
    # reprise exacte après sauvegarde
    sim2 = pickle.loads(pickle.dumps(sim))
    sim3 = pickle.loads(pickle.dumps(sim))
    sim2.cfg.max_steps = sim3.cfg.max_steps = 25
    r2, r3 = sim2.run(), sim3.run()
    assert len(r2.clock) == len(res.clock) + 25
    assert r2.clock == r3.clock


def test_regime_stable_apres_episode():
    """Après l'apparition de la vie, l'épisode se termine et l'on revient aux pas géologiques."""
    sim = Simulation(_petite(13, water_mass_fraction=6e-4, max_time_myr=130.0))
    res = sim.run()
    assert res.episodes and res.episodes[0].cause == "apparition de la vie"
    assert res.episodes[0].end_reason
    assert "A" in [c[2] for c in res.clock]                # régime stable, mutations fixées

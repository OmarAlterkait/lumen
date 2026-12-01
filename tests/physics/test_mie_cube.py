"""Mie scattering at detector scale against Geant4 10.7.4, on a GPU.

A 10 m cube of a liquid (n 1.33, MIEHG 3 m, ABSLENGTH 20 m) closed by six 0.1 m sensor slabs of its index that
count every photon entering (tests/data/g4ref_mie_cube/<case>.gdml); a pencil beam along +x from (-3, 0.5, 0) m at
2.95 eV, so the light reaching the walls has scattered about three times. Cases mieA (g_f, g_b, ratio) = (0.6, 0.3,
0.7), the ring toy's A, and mieW (0.95, 0.3, 0.9), water-like. Per slab, the detected fraction and the mean arrival
time against g4ref's (tools/g4ref/mie_cube.py, reduced into cube.json: hits, sum t, sum t^2 per slab), lumen's
errors from its photons' moments, Geant4's binomial and the spread of its times: the largest |z| of the 12 rows
within the suites' Sidak threshold (``stats.z_limit``) and their chi2 above the suites' p-value.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import lumen
from lumen import sources
from lumen.compare import photons
from lumen.format.io import sha256_file
from lumen.format.sensorsets import SensorGroup
from lumen.recipe import Recipe
from lumen.tools.stats import ALPHA, SUITE_TESTS, z_limit
from lumen.units import HC

DATA = Path(__file__).resolve().parents[1] / "data" / "g4ref_mie_cube"
REF = json.loads((DATA / "cube.json").read_text())
N = 1 << 24
P_MIN = ALPHA / SUITE_TESTS
SLABS = ("px", "mx", "py", "my", "pz", "mz")


@pytest.mark.parametrize("case", ["mieA", "mieW"])
def test_a_detector_scale_mie_cube_against_geant4(tmp_path, case):
    ref = REF["cases"][case]
    gdml = DATA / f"{case}.gdml"
    assert sha256_file(gdml).removeprefix("sha256:") == ref["gdml_sha256"]
    # one group per slab: touching slabs of one group would be one region, crossed invisibly
    groups = tuple(SensorGroup(s, rule="any_entry", lv=f"volS_{s}", settings={"entry_efficiency": 1.0}) for s in SLABS)
    det = lumen.load(lumen.convert(gdml, tmp_path / f"{case}.lumen", recipe=Recipe(case, "volWorld", groups=groups)))
    pvs = [p.rstrip("/").split("/")[-2] for p in det.parts.optics.sensor_pvs]
    ns = len(pvs)
    diag = photons.Detected(ns, (-np.inf, np.inf))
    src = sources.Point(np.asarray(REF["source_mm"]) * 1e-3, n_photons=float(N), lam=HC / REF["energy_ev"],
                        direction=(1.0, 0.0, 0.0))  # fmt: skip
    light = lumen.simulate(det, src, samples=N, seed=11, diagnostics=(diag,))
    c = photons.detected(light, diag)
    cell = lambda k: np.asarray(light.diagnostics[k], np.float64).reshape(ns + 1, -1)[:ns, 0]  # noqa: E731
    q2, tw2, qtw2 = cell("Q2"), cell("Tw2"), cell("QTw2")
    n_g4 = ref["launched"]
    z = []
    for j, pv in enumerate(pvs):
        q, tw = float(c["Q"][j, 0]), float(c["Tw"][j, 0])
        vq, vtw = photons.variance(q2[j], q, N), photons.variance(tw2[j], tw, N)
        cov = N / (N - 1.0) * (0.5 * (qtw2[j] - q2[j] - tw2[j]) - q * tw / N)
        t = tw / q
        et = math.sqrt(max(vtw - 2 * t * cov + t * t * vq, 0.0)) / q
        g = ref["sensors"][pv]
        f_g, t_g = g["hits"] / n_g4, g["t_sum"] / g["hits"]
        et_g = math.sqrt(max(g["t2_sum"] / g["hits"] - t_g**2, 0.0) / g["hits"])
        z += [(q / N - f_g) / math.hypot(math.sqrt(max(vq, 0.0)) / N, math.sqrt(f_g * (1 - f_g) / n_g4)),
              (t - t_g) / math.hypot(et, et_g)]  # fmt: skip
        print(f"{case} {pv}: f {q / N:.6f} g4 {f_g:.6f} z {z[-2]:+.2f} | t {t:.4f} g4 {t_g:.4f} ns z {z[-1]:+.2f}")
    z = np.array(z)
    assert stats.chi2.sf(float(np.sum(z * z)), len(z)) > P_MIN and np.max(np.abs(z)) < z_limit(len(z)), z.round(2)

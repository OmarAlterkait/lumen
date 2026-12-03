"""The NEXT-like toy (tests/data/next_toy, written by tools/g4ref/next_toy.py) against Geant4, feature by feature.

One geometry at NEXT-100's scales: a metre-scale teflon light tube coated with 3 um of TPB whose inner face lies on
the active gas, a SiPM board whose teflon mask carries a 4 um TPB coating whose face lies on the gas through the mask
and the board, four SiPM windows with sensitive areas, and a PMT; the sensors are read by their own skin surfaces.
Its four cases switch on one kind of surface each, and every one of them is a feature NEXT-100 needs:

- ``plain``: the skin sensors alone (Geant4's InvokeSD: the volume entered detects);
- ``sigma1``: the mask's unified ground skin with sigma_alpha = 1 rad (above lumen 0.2's 0.707 rad);
- ``glisur``: the glisur ground dielectric_dielectric borders gas <-> TPB, which hold across coincident faces only;
- ``all``: every surface together, the end-to-end counts per sensor group;
- ``wls``: ``all`` with the coatings shifting the light (as NEXT's TPB does) and 1 um thick, and sensors blind to the
  unshifted light: only a navigator that resolves the coating sees anything, so this is the float32 limit end to end.

Each case's detected fractions per group, and on ``wls`` the arrival times per group (the charge check's two time tests:
the mean, and the distribution by Kolmogorov-Smirnov; TPB's 2 ns delay under the delta profile on both sides), are
compared with g4ref's on the same GDML (``tests/data/next_toy`` ``geant4.json``: Geant4 11.3.0, and 10.7.4 for ``wls``,
run again with g4ref's 0.2.3 speed rule; the toy reads no property whose two paths differ, so either release stands for
both). Every case is checked in float64, the two that do not touch the coatings in float32 as well, the end-to-end
counts of ``all`` at both precisions (its 3 um coating is 1.9 float32 bands where it sits, so float32 still tracks it),
and the float32 deficit of ``wls`` (47 % of the PMT light and 46 % of the SiPMs').
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from jax.experimental import enable_x64

from lumen.format import io

DATA = Path(__file__).resolve().parents[1] / "data" / "next_toy"
GEANT4 = json.loads((DATA / "geant4.json").read_text()) if (DATA / "geant4.json").exists() else {}
SOURCES = ((0.0, 0.0, 0.0), (0.0, 0.0, -0.55))  # m: in the active gas, and close to the SiPM board
ENERGY_EV = 2.95
SAMPLES = 1 << 18
GROUPS = ("pmt", "sipm")


def _detector(tmp, case, precision="float32"):
    """Convert one case of the toy and load it at ``precision``."""
    import lumen
    from lumen.format.sensorsets import SensorGroup
    from lumen.recipe import Recipe

    groups = (SensorGroup("pmt", rule="border_into", lv="PMT_PHOTOCATHODE"),
              SensorGroup("sipm", rule="border_into", lv="SIPM_SENSE"))  # fmt: skip
    out = tmp / f"next_toy_{case}_{precision}.lumen"
    path = lumen.convert(DATA / f"next_toy_{case}.gdml", out, recipe=Recipe(f"next_toy_{case}", "GAS", groups=groups),
                         overwrite=True)  # fmt: skip
    if precision == "float32" and io.read(path).precision == "float64":  # (load refuses it in float32)
        path = _float32_copy(path, tmp / f"next_toy_{case}_as_float32.lumen")
    return lumen.load(path, precision=precision)


def _float32_copy(path, out):
    """Return a copy of a float64 detector file written as float32: the float32 limit, measured on it."""
    import dataclasses
    import shutil

    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(path, out)  # (its sensor set)
    io.write_into(dataclasses.replace(io.read(path), precision="float32"), out)
    return out


PV_OF = {"pmt": "pmt_cath", "sipm": "sipm_sense"}  # the group's sensors: the physvol in their placed-volume path


def _fractions(det, seed=11, nodes=None):
    """Return {group: (fraction detected, its error)} of the toy's two point sources, each of one photon; with
    ``nodes`` (count, ns apart) also {group: the arrival times' moments and node histogram} (``photons.Detected``, the
    charge check's readout)."""
    import lumen
    from lumen import units
    from lumen.compare import photons
    from lumen.sources import Point

    pvs = det.sensor_table().name
    rows = {g: [i for i, pv in enumerate(pvs) if PV_OF[g] in pv] for g in GROUPS}
    assert all(rows[g] for g in GROUPS), (rows, pvs)
    group = np.full(len(pvs), -1)
    for k, g in enumerate(GROUPS):
        group[rows[g]] = k
    assert np.all(group >= 0), pvs
    times = nodes is not None
    diag = photons.Detected(len(pvs), (-np.inf, np.inf), tuple(int(k) for k in group), *nodes) if times else None
    tot = {g: (0.0, 0.0) for g in GROUPS}
    mom = {g: dict.fromkeys(("q", "tw", "var_q", "var_tw", "cov", "q2", "h"), 0.0) for g in GROUPS}
    for pos in SOURCES:
        light = lumen.simulate(det, Point(pos, n_photons=1.0, lam=units.wavelength_of(ENERGY_EV)),
                               samples=SAMPLES, seed=seed, diagnostics=(diag,) if times else ())  # fmt: skip
        a = np.asarray(light.arrivals, np.float64)
        e = np.asarray(light.arrivals_error, np.float64)
        d = photons.detected(light, diag) if times else None
        for k, g in enumerate(GROUPS):
            f, err = tot[g]
            tot[g] = (f + a[rows[g]].sum() / len(SOURCES),
                      math.hypot(err, np.sqrt((e[rows[g]] ** 2).sum()) / len(SOURCES)))  # fmt: skip
            if times:  # the sources' runs are independent and a photon ends in one sensor: the moments add
                for key, cell in (("q", "Q"), ("tw", "Tw"), ("var_q", "Q_var"), ("var_tw", "Tw_var"), ("cov", "cov"),
                                  ("q2", "Q2")):  # fmt: skip
                    mom[g][key] += float(d[cell][rows[g], 0].sum())
                mom[g]["h"] = mom[g]["h"] + d["H"][k, 0]
    return (tot, mom) if times else tot


def _agree(case, got, which=GROUPS):
    """Check each group's fraction against Geant4's, with both Monte Carlo errors."""
    ref = GEANT4[case]
    bad = []
    for g in which:
        f, e = got[g]
        err = math.hypot(e, ref[f"{g}_error"])
        if abs(f - ref[g]) > 3.0 * err:
            bad.append(
                f"{g}: lumen {f:.6g} +- {e:.3g}, Geant4 {ref[g]:.6g} +- {ref[f'{g}_error']:.3g} "
                f"(ratio {ref[g] / f if f else float('nan'):.4f}, {abs(f - ref[g]) / err:.1f} sigma)"
            )
    assert not bad, f"{case}: " + "; ".join(bad)


def _times_agree(case, mom):
    """Check each group's arrival times against Geant4's hits by the charge check's two time tests: the mean time
    (``stats.mean_time_test``, lumen's error from its photons' moments) and the distribution on the reference's nodes
    (``stats.times``, Kolmogorov-Smirnov with lumen's effective photons), each at the suites' level over the groups
    (``stats.z_limit``)."""
    from scipy.stats import norm

    from lumen.tools import stats

    ref = GEANT4[case]
    level = 2.0 * float(norm.sf(stats.z_limit(len(GROUPS))))
    bad, out = [], {}
    for g in GROUPS:
        m = mom[g]
        # mean_time_test reads the hits' count, mean and variance: a sample of the reference's exactly
        n, sd = ref[f"{g}_counts"], ref[f"{g}_t_sd"]
        t_ref = np.full(n, ref[f"{g}_t_mean"])
        t_ref[:2] += np.array([1.0, -1.0]) * sd * math.sqrt((n - 1) / 2.0)
        mt = stats.mean_time_test(m["q"], m["tw"], m["var_q"], m["var_tw"], m["cov"], t_ref, level)
        n_eff = float(stats.effective_count(m["q"], m["q2"]))
        tm = stats.times(np.asarray(m["h"]), np.asarray(ref[f"{g}_t_hist"]), ref["t_dt"], n_eff, level)
        out[g] = (mt, tm)
        print(
            f"{case} {g}: mean t lumen {mt['t_lumen']:.4f}, Geant4 {mt['t_ref']:.4f} +- {mt['dt_err']:.4f} ns "
            f"(z {mt['z']:.2f}); KS d {tm['ks_d']:.4g}, p {tm['ks_p']:.3g} (n_lumen {n_eff:.0f}), level {level:.3g}"
        )
        if mt["passed"] is not True or tm["ks_passed"] is not True:
            bad.append(f"{g}: mean t lumen {mt['t_lumen']:.4f}, Geant4 {mt['t_ref']:.4f} ns (z {mt['z']:.2f}); "
                       f"KS d {tm['ks_d']:.4g} p {tm['ks_p']:.3g} at level {level:.3g}")  # fmt: skip
    assert not bad, f"{case} times: " + "; ".join(bad)
    return out


def _check(case, det):
    """Check a case's counts against Geant4's, and on ``wls`` (its reference has the hits' times) its arrival times."""
    if "t_dt" not in GEANT4[case]:
        _agree(case, _fractions(det))
        return
    got, mom = _fractions(det, nodes=(GEANT4[case]["t_nodes"], GEANT4[case]["t_dt"]))
    _agree(case, got)
    _times_agree(case, mom)


needs_reference = pytest.mark.skipif(not GEANT4, reason="no Geant4 reference for the NEXT toy yet")


@pytest.mark.slow  # converts and simulates the toy: minutes on a CPU
@needs_reference
@pytest.mark.parametrize("case", ["plain", "sigma1"])
def test_the_skin_sensors_and_a_sigma_alpha_of_one_match_geant4_in_float32(tmp_path, case):
    """The cases that do not need the coatings: float32 tracks them as Geant4 does."""
    _check(case, _detector(tmp_path, case))


@pytest.mark.slow
@needs_reference
@pytest.mark.parametrize("case", ["plain", "sigma1", "glisur", "all", "wls"])
def test_every_case_matches_geant4_in_float64(tmp_path, case):
    """Every feature together, in float64: the glisur borders across the coatings' coincident faces too."""
    with enable_x64():
        _check(case, _detector(tmp_path, case, "float64"))


@pytest.mark.slow
@needs_reference
def test_the_same_counts_at_both_precisions_where_the_coating_is_thick_enough(tmp_path):
    """The end-to-end counts of ``all`` at float32 and float64.

    Its 3 um coating is 1.9 float32 bands where it sits (the band of a ray that started 0.5 m from the origin and
    travelled 1.2 m is 1.6 um), so float32 still tracks it: measured at 2^22 photons, Geant4 / lumen is 0.998 and
    1.008 at float32 and 0.997 and 1.010 at float64, and the two precisions agree to 0.1 %.
    """
    a = _fractions(_detector(tmp_path, "all"))
    with enable_x64():
        b = _fractions(_detector(tmp_path, "all", "float64"))
    for g in GROUPS:
        err = math.hypot(a[g][1], b[g][1])
        assert abs(a[g][0] - b[g][0]) <= 3.0 * err, (g, a[g], b[g])


@pytest.mark.slow
@needs_reference
def test_float32_loses_the_light_of_a_shifting_coating_and_float64_does_not(tmp_path):
    """The ``wls`` case is the float32 limit end to end, and the reason NEXT-100 needs float64.

    Its coating is 1 um (0.63 of float32's band where it sits) and shifts the light, and the sensors are blind to the
    unshifted light, so a photon counts only if the navigator put it inside the coating. Measured at this test's
    2^18 photons per source, Geant4 / lumen: in float64 0.985 at the PMT (1.1 sigma) and 0.991 at the SiPMs
    (0.2 sigma), so lumen agrees; in float32 1.887 (46 sigma) and 1.865 (14 sigma), so a float32 run loses 47 % of
    the PMT light and 46 % of the SiPMs' (docs/explanation/known-limits.md, "Thin layers"). Before the flush-film
    fix the same run gave 1.033 and 2.445: keeping the surface across a sub-band bulk event, which a flush film
    needs, costs the PMT light this coating never had and gives back some of the SiPMs'. float64's agreement is
    checked with the other cases (``test_every_case_matches_geant4_in_float64``); here the float32 deficit is the
    record.
    """
    ref = GEANT4["wls"]
    got = _fractions(_detector(tmp_path, "wls"))
    for g, least in (("pmt", 1.03), ("sipm", 1.5)):
        ratio = ref[g] / got[g][0]
        assert ratio > least, (g, got[g], ref[g], ratio)


@pytest.mark.slow
def test_a_run_counts_the_light_it_pushes_through_a_layer_it_does_not_resolve(tmp_path):
    """A photon between the two faces of the ``wls`` coating, closer than float32 resolves, takes zero-length steps
    until the stuck rule pushes it past both: the run counts that weight in ``health.pushed``.

    Measured at this test's 2^16 photons from the source by the SiPM board (start weight 1): float32 pushes 0.33,
    float64, which resolves the coating, none. Before the count a run did not say so.
    """
    import lumen
    from lumen import units
    from lumen.sources import Point

    def pushed(det):
        light = lumen.simulate(det, Point(SOURCES[1], n_photons=1.0, lam=units.wavelength_of(ENERGY_EV)),
                               samples=1 << 16, seed=11)  # fmt: skip
        return float(np.sum(np.asarray(light.health.pushed)))

    assert pushed(_detector(tmp_path, "wls")) > 0.2
    with enable_x64():
        assert pushed(_detector(tmp_path, "wls", "float64")) == 0.0

"""The moving-source method through lumen.simulate on the sphere toy: a point's position derivative in a scattering
medium, and the photoelectrons of a sensor whose acceptance reads the deposit's features (a collection efficiency over
the cathode angle, an acceptance over the incidence angle), against the finite difference of runs with the reference
held; and the occluding-edge term it omits by design (docs/explanation/position-derivatives.md)."""

import dataclasses
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from toys import N_WATER, A

import lumen
from lumen.build import build
from lumen.readout import detection
from lumen.tools.stats import z_limit
from lumen.transport import step

F32 = jnp.float32
N = 1 << 18


def _total(det, x, seed, reference=None):
    src = lumen.sources.Point(x, lam=400.0, n_photons=1.0)
    return lumen.simulate(
        det, src, src.parameters(det.params()), samples=N, seed=seed, reference=reference
    ).arrivals.sum()


def _agrees(slopes, truth, tol):
    """The seeds' slopes have the mean ``truth`` (a number, or the same seeds' differences: paired) within their error,
    and that error is below ``tol`` of it: a slope of any size would agree within a large enough error."""
    d, t = np.asarray(slopes) - np.asarray(truth), float(np.mean(truth))
    e = d.std(ddof=1) / math.sqrt(len(d))
    assert abs(d.mean()) < z_limit(df=len(d) - 1) * e, (d.mean(), e, t)
    assert e < tol * abs(t), (d.mean(), e, t)


def test_a_point_in_a_scattering_sphere_matches_the_held_reference_difference(toy):
    """Rayleigh scattering (0.5 m) and absorption (2 m): every vertex a scatter, the end on the cathode. The jvp agrees
    with the central difference of runs at the same seed with the reference held, paired per seed."""
    det = toy("sphere", r=0.0, absorption=2.0, rayleigh=0.5).det
    x0 = jnp.asarray([0.1, 0.0, 0.2], F32)
    ref = lumen.sources.Point(x0, lam=400.0, n_photons=1.0).parameters(det.params())
    e = jnp.asarray([0.0, 0.0, 1.0], F32)
    h = 1e-3
    ad = [float(jax.jvp(lambda x, s=seed: _total(det, x, s), (x0,), (e,))[1]) for seed in range(8)]
    fd = [float(_total(det, x0 + h * e, s, ref) - _total(det, x0 - h * e, s, ref)) / (2 * h) for s in range(8)]
    _agrees(ad, fd, 0.1)


FEATURES = {
    "ce": dict(qe=dict(band_edges_nm=[], values=[1.0]),
               ce=dict(theta_deg=[0, 45, 90, 135, 180], values=[1.0, 0.8, 0.5, 0.3, 0.1])),
    "cos_incidence": dict(qe=None, ce=None, acceptance=dict(cos_incidence=[0.0, 0.5, 1.0], wavelength_nm=[300.0, 500.0],
                                                            values=[[0.05, 0.05], [0.3, 0.3], [0.9, 0.9]])),
}  # fmt: skip


def _feature_sphere(det0, path, over):
    """The sphere toy's sensor read by lumen:sensor with ``over`` (its QE, CE, acceptance) and readout "pe"."""
    path.write_text(json.dumps(dict(
        schema="lumen-sensor-values/1", model="lumen:sensor", name="features", readout="pe",
        provenance=dict(source="tests/physics/test_moving.py", status="measured"), efficiency=1.0, t_offset_ns=0.0,
        tts=None, charge=None, gain=1.0, threshold=None, dark_rate_hz=0.0,
        frontend=dict(sampling_ns=1.0, unit="pe", window_ns=0.0, charge_step_pe=0.25, charge_max_pe=4.0),
    ) | over))  # fmt: skip
    g0 = det0.sensor_set.groups[0]
    sset = dataclasses.replace(det0.sensor_set, groups=(dataclasses.replace(g0, values=str(path), settings={}),))
    parts = build.build(det0.file, sset)
    return lumen.Detector(det0.name, det0.path, det0.file, sset, parts, det0.calibration,
                          build.parameters(det0.file, sset, parts))  # fmt: skip


@pytest.mark.parametrize("feature", list(FEATURES))
def test_a_feature_weighted_sensor_matches_the_held_reference_difference(toy, tmp_path_factory, feature):
    """The photoelectrons of a sensor whose acceptance reads the deposit's position (CE over the cathode angle) or
    direction and normal (an acceptance over the incidence angle): the features are read at the pinned end, as the
    deposit's weight is (read at the photon's own crossing, the CE's derivative was 65 % high), so the jvp agrees
    with the central difference of runs at the same seed with the reference held, paired per seed."""
    det = _feature_sphere(toy("sphere", r=0.0, absorption=2.0).det, tmp_path_factory.mktemp(feature) / "v.json",
                          FEATURES[feature])  # fmt: skip
    x0 = jnp.asarray([0.05, 0.0, 0.3], F32)
    e = jnp.asarray([0.0, 0.0, 1.0], F32)
    ref = lumen.sources.Point(x0, lam=400.0, n_photons=1.0).parameters(det.params())

    def pe(x, seed, reference=None):
        src = lumen.sources.Point(x, lam=400.0, n_photons=1.0)
        p = src.parameters(det.params())
        return detection.pe(lumen.simulate(det, src, p, samples=N, seed=seed, reference=reference), p).sum()

    h = 1e-2
    ad = [float(jax.jvp(lambda x, s=seed: pe(x, s), (x0,), (e,))[1]) for seed in range(8)]
    _agrees(ad, [float(pe(x0 + h * e, s, ref) - pe(x0 - h * e, s, ref)) / (2 * h) for s in range(8)], 0.02)


def _bent(x):
    """A 140 MeV muon of three pieces, 0.5 m off the sphere's axis (near it the bend moves the light by less than the
    runs' noise): x = (its start's z, the bend at its first joint)."""
    t = lumen.sources.RangeTable.of([20.0, 30.0, 60.0, 100.0, 200.0], [4.82, 3.74, 2.65, 2.26, 2.02], 1.0, 105.66)
    d = [jnp.stack([jnp.sin(a), jnp.zeros((), F32), jnp.cos(a)]) for a in (0.0 * x[1], x[1], x[1] + 0.2)]
    at = dict(start=jnp.stack([-0.5, 0.0, x[0]]), direction=jnp.stack(d))
    return lumen.sources.StoppingTrack("Liquid", t, t.threshold(N_WATER), **at, energy=140.0)


@pytest.mark.parametrize("column", [0, 1])
def test_a_bent_track_matches_the_held_reference_difference(toy, column):
    """The light a bent ``StoppingTrack`` leaves on the sphere, in its absorbing and scattering medium, against its
    start and the bend at its first joint: the jvp agrees with the held-reference difference."""
    det = toy("sphere", r=0.0, absorption=2.0, rayleigh=0.5).det
    x0, e = jnp.asarray([-0.1, 0.3], F32), jnp.eye(2, dtype=F32)[column]
    ref = _bent(x0).parameters(det.params())

    def light(x, seed, reference=None):
        src = _bent(x)
        run = lumen.simulate(det, src, src.parameters(det.params()), samples=N, seed=seed, reference=reference)
        return run.arrivals.sum()

    h = 1e-3
    ad = [float(jax.jvp(lambda x, s=seed: light(x, s), (x0,), (e,))[1]) for seed in range(8)]
    _agrees(ad, [float(light(x0 + h * e, s, ref) - light(x0 - h * e, s, ref)) / (2 * h) for s in range(8)], 0.15)


def _patch_light(x):
    """The share of an isotropic point's light on the unit cell's flush sensor (|x|, |y| < 0.25, z = 0.5)."""
    h, total = 0.5 - x[2], 0.0
    for sx in (1, -1):
        for sy in (1, -1):
            a, b = sx * 0.25 - x[0], sy * 0.25 - x[1]
            total += sx * sy * math.atan(a * b / (h * math.sqrt(a * a + b * b + h * h)))
    return total / (4 * math.pi)


@pytest.mark.parametrize("side", [0.01, 0.05, 1.0, 40.0])
def test_the_slope_is_right_in_a_cell_of_any_size(toy, side):
    """A sensor's rim 2 % of the cell's side from the point, in cells of 1 cm to 40 m: the taper's radius is a share of
    the detector's size (a fixed 5 cm left out 27 % of this slope at 1 m and all of it at 5 cm)."""
    det, u = toy("cell", side).det, np.array([0.23, 0.03, 0.48])
    e = np.array([1.0, 0.0, 0.0])
    x0, t = jnp.asarray(side * u, F32), jnp.asarray(e, F32)
    ad = side * np.asarray([float(jax.jvp(lambda x, s=seed: _total(det, x, s), (x0,), (t,))[1]) for seed in range(8)])
    _agrees(ad, (_patch_light(u + 1e-5 * e) - _patch_light(u - 1e-5 * e)) / 2e-5, 0.01)


def _omega(z0, half=0.1, zb=0.5):
    a, dd = 2 * half, (zb - half) - z0
    return 4 * math.asin(a * a / (a * a + 4 * dd * dd))


@pytest.mark.xfail(strict=True, reason="the occluding-edge (visibility) term is omitted by design (known limits)")
def test_a_shadowing_box_s_edge_term_is_omitted(toy):
    """A point under an opaque box: the light's derivative is almost all the shadow's edge moving on the cathode, which
    the method does not carry (measured: -0.146 per m against -0.520)."""
    det = toy("sphere", r=0.0, absorption=1e3, occluder=("box", 0.1, 0.5)).det
    z0 = 0.2
    ad = np.asarray([float(jax.jvp(lambda z, s=seed: _total(det, jnp.stack([F32(0.0), F32(0.0), z]), s),
                                   (F32(z0),), (F32(1.0),))[1]) for seed in range(8)])  # fmt: skip
    mu, w = np.polynomial.legendre.leggauss(400)
    root = np.sqrt(A**2 - z0**2 * (1 - mu**2))
    r = -z0 * mu + root
    absorbed = float(0.5 * np.sum(w * np.exp(-r / 1e3) * ((mu + z0 * (1 - mu**2) / root) / 1e3)))
    want = -(_omega(z0 + 1e-6) - _omega(z0 - 1e-6)) / 2e-6 / (4 * math.pi) + absorbed
    assert abs(ad.mean() - want) < z_limit(df=7) * ad.std(ddof=1) / math.sqrt(len(ad)), (ad.mean(), want)


def test_light_whose_derivative_is_left_out_is_counted(toy, monkeypatch):
    """Light whose beam widened past ``MAGNIFICATION`` keeps no position derivative further on, is counted in
    ``health.unheld``; a value run counts none. Here the bound is below straight light's 1, so all
    light past its first mirror reflection is left out: share R's of the detected light."""
    monkeypatch.setattr(step, "MAGNIFICATION", 0.5)
    r, n = 0.7, 11 << 10  # a photon count of this test's own: no compiled run of another bound is shared
    det = toy("sphere", r=r, absorption=1e4).det
    x0 = jnp.asarray([0.0, 0.0, 0.6], F32)

    def light(x):
        out = lumen.simulate(det, lumen.sources.Point(x, lam=400.0, n_photons=1.0), samples=n, seed=1)
        return out.arrivals, out.health.unheld

    assert float(np.sum(light(x0)[1])) == 0.0
    (arrivals, unheld), (slope, _) = jax.jvp(light, (x0,), (jnp.asarray([0.0, 0.0, 1.0], F32),))
    assert abs(float(np.sum(unheld)) / float(jnp.sum(arrivals)) - r) < 0.02  # 1 - R is direct light
    assert np.all(np.isfinite(np.asarray(slope)))

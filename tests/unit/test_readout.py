"""The readout after tracking against closed forms: charge = N eta, the cells, the time folds, the compound Poisson
charge, the expected waveform, sampled against expected, and the memory refusal."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import readout_toys as toys
from jax.experimental import enable_x64
from scipy import stats

from lumen import readout as rd
from lumen import run as runner
from lumen.readout import detection, events
from lumen.readout import grid as tg
from lumen.readout.detection import values
from lumen.rules.choices import TIME_SPREAD_REACH
from lumen.sensors import components as comp
from lumen.sensors import value_sets
from lumen.units import S_PER_NS


def _eta(m, v, ph):
    qe = np.interp(ph["lam"], m.axis("wavelength").knots, v["sensors/pmt/qe"])
    ce = np.interp(ph["hit"], m.axis("theta").knots, v["sensors/pmt/ce"])
    return ph["weight"] * v["sensors/pmt/efficiency"][ph["sensor"]] * qe * ce


def test_charge_is_n_eta():
    """pe = sum over photons of weight x efficiency x QE(lambda) x CE(theta), Geant4's linear interpolation; its error
    (at the value set's own values) is the photons' moment: sqrt(n / (n - 1) (sum eta^2 - (sum eta)^2 / n))."""
    m = toys.model()
    ph = toys.photons(2000, 3, seed=3)
    h = tg.from_photons(m, (0.0, 120.0), 3, ph, group="pmt")
    p = toys.params(m)
    eta0 = _eta(m, p, ph)
    n, s = len(ph["sensor"]), np.bincount(ph["sensor"], eta0, 3)
    want_err = np.sqrt(n / (n - 1) * (np.bincount(ph["sensor"], eta0**2, 3) - s * s / n))
    np.testing.assert_allclose(np.asarray(rd.pe_error(h)), want_err, rtol=1e-4)
    assert h.charge2.shape == h.charge.shape and np.all(np.asarray(h.charge2) >= 0)
    p["sensors/pmt/efficiency"] = np.asarray([0.9, 0.5, 0.7], np.float32)
    want = np.bincount(ph["sensor"], _eta(m, p, ph), 3)
    np.testing.assert_allclose(rd.pe(h, p), want, rtol=2e-6)


def test_the_moment_error_of_fewer_than_two_photons_is_nan():
    """One photon has no spread to estimate a sum's error from: NaN, not |s| (the formula at n = 2); from 2 photons
    on the unbiased estimate sqrt(n / (n - 1) (q2 - s^2 / n))."""
    q2, s = jnp.asarray([0.25, 0.0], jnp.float32), jnp.asarray([0.5, 0.0], jnp.float32)
    for n in (0, 1):
        assert np.all(np.isnan(np.asarray(tg.moment_error(q2, s, n)))) and tg.moment_error(q2, s, n).shape == (2,)
    np.testing.assert_allclose(tg.moment_error(jnp.asarray([0.5]), jnp.asarray([1.0]), 2), [0.0], atol=1e-7)
    np.testing.assert_allclose(tg.moment_error(jnp.asarray([1.0]), jnp.asarray([1.0]), 2), [1.0], rtol=1e-7)


def test_light_outside_the_time_grid_is_in_the_overflow_and_every_total():
    """No light is dropped: the same photons before, inside or after the time grid give the same charge, and the time
    histogram's total (nodes plus the early / late cells) is the same."""
    m = toys.model()
    gate = (0.0, 120.0)
    g = m.grid(gate)
    ph = toys.photons(400, 3, seed=5)
    inside = tg.from_photons(m, gate, 3, ph, group="pmt")

    def total(h):
        return float(np.asarray(h.time).sum() + np.asarray(h.late)[..., 0].sum() + np.asarray(h.early)[..., 0].sum())

    for t in (g.t0 - 50.0, g.t0 + g.dt * g.nt + 50.0):
        out = tg.from_photons(m, gate, 3, ph | dict(time=np.full(len(ph["time"]), t)), group="pmt")
        np.testing.assert_array_equal(np.asarray(out.charge), np.asarray(inside.charge))
        assert total(out) == pytest.approx(total(inside), rel=1e-5)


def test_a_time_past_the_grid_is_late_and_coarse_float32_times_are_refused():
    """A time far past the grid is late, never wrapped to an early index by the int32 cast (review7 F2 #6); times
    whose float32 steps are coarser than the time nodes (absolute times of 1e9 ns: 64 ns steps) are refused."""
    g = rd.Grid(t0=0.0, dt=0.5, nt=40)
    t = jnp.asarray([25.0, 3e9, -3e9, 1e12])
    dep = runner.Record(jnp.zeros(4, jnp.int32), jnp.ones(4), t, jnp.zeros(4))
    idx, w, _, ow = jax.vmap(lambda d: tg.time_cells(d, g))(dep)
    np.testing.assert_allclose(np.asarray(ow)[1:], [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], atol=1e-6)  # late, early
    assert np.all(np.asarray(idx)[1:] == -1)
    m = toys.model()
    ph = toys.photons(10, 3, seed=1)
    with pytest.raises(tg.GateError, match="relative to the event"):
        tg.from_photons(m, (1e9, 1e9 + 120.0), 3, ph | dict(time=ph["time"] + 1e9), group="pmt")


def test_time_cells_keep_moments():
    """The cubic time split keeps a deposit's mass, mean, second and third moments."""
    g = rd.Grid(t0=0.0, dt=0.5, nt=40)
    t = jnp.linspace(1.0, 18.0, 37)
    dep = runner.Record(jnp.zeros(37, jnp.int32), jnp.ones(37), t, jnp.zeros(37))
    idx, w, _, ow = jax.vmap(lambda d: tg.time_cells(d, g))(dep)
    tn = g.t0 + g.dt * (idx % g.nt)
    for k in range(4):
        np.testing.assert_allclose(jnp.sum(w * tn**k, -1), t**k, rtol=2e-5, atol=1e-5)
    np.testing.assert_allclose(ow, 0.0, atol=0.0)


def test_density_closed_form_tts():
    """A delta arrival: the density is the bin mass of the Gaussian TTS about the arrival plus the offset."""
    m = toys.model()
    gate = (0.0, 100.0)
    h = tg.from_photons(m, gate, 1, dict(sensor=np.zeros(1, int), lam=np.full(1, 400.0), pos=toys.AXIS,
                                        time=np.full(1, 21.3)), group="pmt")  # fmt: skip
    p = toys.params(m, 1)
    p["sensors/pmt/dark_rate"] = np.zeros(1, np.float32)
    d = rd.pe_density(h, p)
    e = gate[0] + d.dt * np.arange(d.rate.shape[1] + 1)
    s, t0 = 1.2, 21.3 + 5.0
    cdf = stats.norm.cdf(e, loc=t0, scale=s)
    want = float(rd.pe(h, p)[0]) * np.diff(cdf)
    np.testing.assert_allclose(d.rate[0], want, atol=2e-4 * want.max())


def test_emg_tts_closed_form():
    """The emg time spread's CDF is scipy's exponentially modified Gaussian."""
    x = jnp.linspace(-5.0, 20.0, 101)
    p = dict(sigma=jnp.float32(0.7), tau=jnp.float32(2.5), shift=jnp.float32(-0.2))
    got = comp.EMGTTS().cdf(p, x)
    np.testing.assert_allclose(got, stats.exponnorm.cdf(x, 2.5 / 0.7, loc=-0.2, scale=0.7), atol=2e-6)


def _window_charge(model, v, m):
    """Return the charge masses (Q, N) on ``charge_grid`` (linear order) of windows of 1 + Poisson(m) photoelectrons
    (Q,), before the threshold and noise: the SPE's transform times the compound Poisson sum's."""
    n, n_neg, _ = rd.hits.charge_grid(model)
    phi1 = jnp.fft.rfft(jnp.exp(rd.hits._log_spe(model, v, rd.hits._lattice(model))[0]))  # q = 0 at index 0
    phi = phi1[None, :] * jnp.exp(jnp.asarray(m)[:, None] * (phi1[None, :] - 1.0))
    return jnp.roll(jnp.fft.irfft(phi, n), n_neg, -1)


def test_a_windows_charge_is_one_photoelectron_plus_a_compound_poisson_sum():
    """Q of a window of 1 + Poisson(m) photoelectrons (it opens at one): mass 1, mean (1 + m) m1, variance
    (m2 - m1^2) + m m2; a Gaussian SPE in closed form."""
    m = toys.model(threshold=None)
    p = toys.params(m)
    v = values(rd.Histograms(charge=None, model=m, group="pmt"), p)
    mu = jnp.asarray([0.0, 0.3, 2.0, 7.5])
    qpdf = _window_charge(m, v, mu)
    q = rd.hits.charge_grid(m)[2]
    m1, m2 = (float(x) for x in m.charge.moments(v["charge"]))
    np.testing.assert_allclose(qpdf.sum(-1), 1.0, rtol=1e-5)
    mean = (qpdf * q).sum(-1)
    np.testing.assert_allclose(mean, (1 + mu) * m1, rtol=2e-4)
    var = (m2 - m1 * m1) + mu * m2
    np.testing.assert_allclose((qpdf * q**2).sum(-1), var + ((1 + mu) * m1) ** 2, rtol=2e-3)
    g = toys.model(threshold=None, charge=dict(form="gauss_exp", sigma_pe=0.35, fraction=0.0, tau_pe=0.5))
    vg = values(rd.Histograms(charge=None, model=g, group="pmt"), toys.params(g))
    qg = _window_charge(g, vg, mu)
    n = np.arange(1, 60)
    pois = stats.poisson.pmf(n[None, :] - 1, np.asarray(mu)[:, None])
    dq = g.charge_step
    want = (
        pois[:, :, None]
        * (
            stats.norm.cdf(q + dq / 2, n[:, None], 0.35 * np.sqrt(n[:, None]))
            - stats.norm.cdf(q - dq / 2, n[:, None], 0.35 * np.sqrt(n[:, None]))
        )[None]
    ).sum(1)
    np.testing.assert_allclose(qg, want, atol=5e-6)
    # no threshold: a window of j photoelectrons is not recorded when its charge plus the noise is <= 0, in closed form
    # down to 1e-20 (relative precision, not 1 - recorded's)
    miss, scale = (np.asarray(x, np.float64)[:10] for x in rd.hits._unrecorded(g, vg))
    j, noise = np.arange(1, 11), float(vg["frontend"]["charge_noise"])
    want = stats.norm.cdf(-j / np.sqrt(0.35**2 * j + noise**2))
    np.testing.assert_allclose(miss * np.exp(scale), want, rtol=0.04)  # the lattice's cell width


def test_expected_waveform_delta_arrival():
    """One sensor, light at a single time: mean = baseline + gain mu m1 <h>(t - t_arrival - T) for a 0.8 ns TTS."""
    m = toys.model(tts=dict(form="gaussian", sigma_ns=0.8))
    ph = dict(sensor=np.zeros(1, int), lam=np.full(1, 400.0), pos=toys.AXIS, time=np.full(1, 30.0),
              weight=np.full(1, 50.0))  # fmt: skip
    h = tg.from_photons(m, (0.0, 100.0), 1, ph, group="pmt")
    p = toys.params(m, 1)
    p["sensors/pmt/dark_rate"] = np.zeros(1, np.float32)
    w = rd.expected_waveform(h, p)
    mu = float(rd.pe(h, p)[0])
    t = w.t0 + w.dt * np.arange(w.mean.shape[1])
    # the pulse of a photoelectron at T ~ N(35, 0.8): average the bigauss over that spread numerically
    u = np.linspace(-6, 6, 4001) * 0.8
    gw = stats.norm.pdf(u, 0, 0.8) * (u[1] - u[0])
    d = t[:, None] - 35.0 - u[None, :] - 6.0
    shape = np.where(d < 0, np.exp(-0.5 * (d / 1.5) ** 2), np.exp(-0.5 * (d / 4.0) ** 2))
    want = 100.0 - 20.0 * mu * (shape * gw).sum(-1)
    np.testing.assert_allclose(w.mean[0], want, atol=2e-3 * 20 * mu)
    assert np.all(w.variance >= 1.5**2 - 1e-3)  # FFT round-off of the shot-noise term


def test_sampled_against_expected():
    """The mean and variance of sampled waveforms and the hit probability agree with the expectation."""
    m = toys.model(tts=dict(form="gaussian", sigma_ns=1.0))
    h = toys.hist(m, n=300, n_sensors=3, t0=30.0, spread=3.0)
    p = toys.params(m)
    w = rd.expected_waveform(h, p)
    eh = rd.expected_hits(h, p)
    evs = [rd.sample(h, p, seed=s) for s in range(500)]
    wf = np.stack([e.waveforms for e in evs])
    z = (wf.mean(0) - np.asarray(w.mean)) / np.sqrt(np.asarray(w.variance) / len(evs))
    assert np.abs(z).max() < 5.0 and abs(z.mean()) < 0.2
    np.testing.assert_allclose(wf.var(0).mean(), np.asarray(w.variance).mean(), rtol=0.08)
    hit = np.stack([np.bincount(np.asarray(e.hits.sensor), minlength=3) > 0 for e in evs]).mean(0)
    np.testing.assert_allclose(hit, eh.p_hit, atol=4.0 * np.sqrt(0.25 / len(evs)))


def test_sampled_times_follow_the_density_inside_a_bin(monkeypatch):
    """A sampled photoelectron's place in its time bin follows the expected light inside the bin (it was uniform, which
    moved a fitted time): the mean place, weighted by each bin's expected mean place minus 1/2, against the density
    built here in float64 on 64 cells per bin, on an onset sharper than the light's own spread, dark counts included."""
    m = toys.model(tts=dict(form="gaussian", sigma_ns=1.0), t_offset_ns=5.0, dark_rate_hz=1e5)
    h = toys.hist(m, n=400, n_sensors=1, t0=30.0, spread=0.3)
    h = dataclasses.replace(h, **{k: getattr(h, k) * 1e4 for k in ("time", "charge", "early", "late")})
    p = toys.params(m, 1)
    seen = {}
    real = events.electronics

    def electronics(model, v, sensor, t, *a):  # the photoelectrons' times; the electronics of a few of them
        seen["t"] = t
        return real(model, v, sensor[:10], t[:10], *a)

    monkeypatch.setattr(events, "electronics", electronics)
    rd.sample(h, p, seed=5)
    g, cells = h.grid, 64
    x = (seen["t"] - h.gate[0]) / g.dt
    b = np.minimum(x.astype(int), int(detection.n_bins(h)[0]) - 1)
    masses = np.asarray(detection.masses(h, detection.values(h, p))[0], np.float64)[0]
    nodes = g.t0 + g.dt * np.arange(g.nt) + 5.0
    edges = h.gate[0] + g.dt * np.arange((b.max() + 1) * cells + 1) / cells
    cdf = sum(q * stats.norm.cdf(edges - t) for q, t in zip(masses, nodes, strict=True) if q)
    light = np.diff(cdf + 1e5 * S_PER_NS * edges).reshape(-1, cells)
    mean = light @ ((np.arange(cells) + 0.5) / cells) / light.sum(-1)  # each bin's expected mean place
    w = mean[b] - 0.5
    got, want = np.mean(w * (x - b - 0.5)), np.mean(w * w)
    err = np.std(w * (x - b - 0.5)) / math.sqrt(len(b))
    assert want > 20.0 * err, "the bins' slopes are resolved: uniform places (a mean of 0) would fail"
    assert abs(got - want) < 4.0 * err, (got, want, err)


def test_hits_nll_runs_and_prefers_truth():
    """The hit likelihood is finite and lower at the true transit offset than 3 ns away; a sampled event's hits are
    the hit list it takes, as they come."""
    m = toys.model()
    h = toys.hist(m, n=600, n_sensors=3, t0=30.0, spread=1.0)
    p = toys.params(m)
    ev = rd.sample(h, p, seed=4)
    data = ev.hits
    assert isinstance(data, rd.Hits) and data.hit.shape == (3,)

    def nll(off):
        q = dict(p)
        q["sensors/pmt/t_offset"] = jnp.full(3, off, jnp.float32)
        return rd.hits_nll(rd.expected_hits(h, q), data)

    assert np.isfinite(nll(5.0)) and nll(5.0) < nll(8.0)


def test_the_readout_has_no_photon_to_photoelectron_draw():
    """``photoelectrons`` (arrivals to photoelectrons) had no caller and broke on sensors past the highest id given."""
    assert not hasattr(rd, "photoelectrons") and "photoelectrons" not in rd.__all__


def test_chunks():
    assert tg.photon_chunks(10, 4) == [(0, 4), (4, 4), (8, 2)]


def test_sensor_cells_are_the_cells_the_readout_fills():
    """The memory plan counts exactly the readout's histogram outputs: the charge cells and their moment, one time
    histogram and its four overflow cells per sensor"""
    from lumen.readout import fill

    m = toys.model()
    g = m.grid((0.0, 120.0))
    lay = fill.HistogramLayout(5, g)
    out = fill.readout((lay,)).outputs()
    cells = sum(out[k][0] for k in ("charge:0", "charge2:0", "time:0", "over_q:0", "over_qt:0"))
    assert out["time:0"][0] == 5 * g.nt
    assert 5 * fill.sensor_cells(lay) == cells


def test_a_value_outside_its_declared_range_is_refused_at_load():
    """The time grid is built for the ranges: a value set's own value outside its declared range is refused, naming
    the key; a width's range is derived ([r, 1 / r] x its value, rules.choices.TIME_SPREAD_REACH), never declared"""
    with pytest.raises(value_sets.SensorValuesError, match="t_offset"):
        toys.model(t_offset_ns=-1.0)
    with pytest.raises(value_sets.SensorValuesError, match="derived, not declared"):
        toys.model(ranges={**toys.toy_set()["ranges"], "tts/sigma": [0.5, 4.0]})
    m = toys.model(tts=dict(form="gaussian", sigma_ns=0.5))
    assert m.ranges["tts/sigma"] == (0.5 * TIME_SPREAD_REACH, 0.5 / TIME_SPREAD_REACH)


def _fill_time(h, grid, ph):
    """Return h with its time histogram refilled from photons ``ph`` on ``grid`` (as tracking fills it)."""
    dep = runner.Record(jnp.asarray(ph["sensor"], jnp.int32), jnp.ones(len(ph["lam"])), jnp.asarray(ph["time"]),
                        jnp.asarray(ph["lam"]))  # fmt: skip
    ti, tw, oi, ow = (np.asarray(a) for a in jax.vmap(lambda d: tg.time_cells(d, grid))(dep))
    s = h.charge.shape[0]
    w = np.asarray(ph["weight"])[:, None]
    time, over = np.zeros(s * grid.nt), np.zeros((2 * s, 2))
    np.add.at(time, ti[ti >= 0], (w * tw)[ti >= 0])
    for c, val in ((0, w * ow), (1, w * ow * np.asarray(ph["time"])[:, None])):
        np.add.at(over[:, c], oi[oi >= 0], val[oi >= 0])
    over = over.reshape(s, 2, 2)
    return dataclasses.replace(h, time=jnp.asarray(time.reshape(s, grid.nt)), late=jnp.asarray(over[:, 0]),
                               early=jnp.asarray(over[:, 1]), grid=grid)  # fmt: skip


def test_time_grid_accuracy_against_a_fine_reference():
    """At the declared minimum time spread the grid's density is within the cubic split's bound of a grid 8 times
    finer, for light at single instants (the worst case): chi^2 per photoelectron <= (9/16)^2 (1/4)^8 / 24 = 2.0e-7
    (``lumen.readout.grid.node_spacing``). The hit likelihood's error is not this bound alone: its no-record integral
    Lambda_r is a midpoint rule in the node masses (docs/explanation/known-limits.md), so an event's NLL is not checked
    against it."""
    m = toys.model(tts=dict(form="gaussian", sigma_ns=0.8))
    gate = (0.0, 100.0)
    ph = toys.photons(400, 20, t0=0.0, seed=5)
    ph["time"] = np.random.default_rng(6).uniform(20.0, 70.0, 400)  # deltas at every phase between nodes
    ph["weight"] = ph["weight"] * 5.0
    h = tg.from_photons(m, gate, 20, ph, group="pmt")
    g = h.grid
    fine = dataclasses.replace(g, dt=g.dt / 8, nt=8 * (g.nt - 1) + 1)
    p = toys.params(m, 20)
    p["sensors/pmt/dark_rate"] = np.zeros(20, np.float32)
    with enable_x64():
        h64, hf = (jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), x)
                   for x in (_fill_time(h, g, ph), _fill_time(h, fine, ph)))  # fmt: skip
        p64 = {k: jnp.asarray(v, jnp.float64) for k, v in p.items()}
        rc = np.asarray(rd.pe_density(h64, p64).rate)
        rf = np.asarray(rd.pe_density(hf, p64).rate).reshape(20, rc.shape[1], 8).sum(-1)
        on = rf > 1e-9 * rf.max()
        d = np.sum((rc - rf)[on] ** 2 / rf[on]) / rf.sum()
        assert 1e-12 < d < 2.0e-7, d


def _no_record(e, rows, a, b, at_end=False):
    from lumen.readout.detection import spread

    H = rd.hits
    op = H._openings(e, H._miss_table(e.hist.model, e.values))
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    return H._no_record(e, op, rows, f32(a), f32(b), *spread(e.hist, e.values), at_end=at_end)


def test_no_window_recorded_without_a_window_length_is_the_recorded_share_of_the_light():
    """With W = 0 every window holds one photoelectron: -log P = r Lambda over any interval, also one holding no node
    light (light reaching it only through the time spread)."""
    from lumen.readout.detection import spread

    m = toys.model(tts=dict(form="gaussian", sigma_ns=0.8))
    ph = toys.photons(400, 20, t0=0.0, seed=5)
    ph["time"] = np.random.default_rng(6).uniform(20.0, 70.0, 400)
    h = tg.from_photons(m, (0.0, 100.0), 20, ph, group="pmt")
    p = toys.params(m, 20)
    p["sensors/pmt/frontend/window"] = np.zeros_like(p["sensors/pmt/frontend/window"])
    e = rd.expected_hits(h, p)
    a, b = np.sort(np.random.default_rng(0).uniform(0.0, 100.0, (2, 20 * 500)), 0).astype(np.float32)
    rows = jnp.repeat(jnp.arange(20), 500)
    T0 = jnp.asarray(e.values["t_offset"])[rows]
    lam = rd.hits._mass(rd.hits._rows(e, rows), T0, jnp.asarray(a), jnp.asarray(b), *spread(h, e.values))
    lam = np.asarray(lam + rd.hits._dark(e, rows, jnp.asarray(a), jnp.asarray(b)))
    np.testing.assert_allclose(np.asarray(_no_record(e, rows, a, b)), lam * float(e.recorded[0]), rtol=1e-5, atol=1e-6)


def test_a_window_not_recorded_holds_its_length():
    """The probability of no recorded hit, and of none before a time with no window open, equal the electronics' own
    frequencies (a window of 30 ns, half of the single photoelectrons not recorded, light in two flashes)."""
    from lumen.readout.detection import density, values
    from lumen.readout.events import _windows

    fe = dict(toys.toy_set()["frontend"], window_ns=30.0)
    m = toys.model(frontend=fe, threshold=dict(form="table", charge_pe=[0.0, 1.5, 3.0], accept=[0.0, 0.6, 1.0]))
    ph = toys.photons(60, 1, t0=0.0, seed=3)
    ph["time"] = np.r_[np.full(30, 20.0), np.full(30, 62.0)] + np.random.default_rng(1).normal(0.0, 6.0, 60)
    h = tg.from_photons(m, (0.0, 120.0), 1, ph, group="pmt")
    p = toys.params(m, 1)
    p["sensors/pmt/efficiency"] = p["sensors/pmt/efficiency"] * 0.2
    e = rd.expected_hits(h, p)
    rho = np.maximum(np.asarray(density(h, values(h, p), dark=True), np.float64)[0], 0.0)
    n, tau = 200_000, np.array([45.0, 60.0, 85.0, 110.0])
    rng = np.random.default_rng(2)
    k, b = np.nonzero(c := rng.poisson(rho, (n, len(rho))))
    k, b = np.repeat(k, c[k, b]), np.repeat(b, c[k, b])
    t = (b + rng.random(len(b))) * h.grid.dt
    ws, wt, wq = _windows(k, t, m.charge.sample(rng, {x: np.asarray(y) for x, y in e.values["charge"].items()}, len(t)),
                          30.0)  # fmt: skip
    acc = np.asarray(m.threshold.accept(e.values["threshold"], jnp.asarray(wq)))
    rec = (rng.random(len(wq)) < acc) & (wq + rng.normal(0.0, 0.05, len(wq)) > 0.0)
    got = [np.bincount(ws[rec], minlength=n) == 0]
    for x in tau:  # no window recorded before x, none open at x
        open_ = (wt < x) & (wt + 30.0 >= x)
        got.append(np.bincount(ws[(rec & (wt < x)) | open_], minlength=n) == 0)
    f = np.array([g.mean() for g in got])
    want = np.exp(-np.r_[_no_record(e, jnp.zeros(1, int), [0.0], [120.0], True), _no_record(
        e, jnp.zeros(4, int), np.zeros(4), tau)])  # fmt: skip
    assert np.all(np.abs(f - want) < 4.0 * np.sqrt(want * (1 - want) / n)), (f, want)
    np.testing.assert_allclose(float(e.p_hit[0]), 1.0 - want[0], rtol=1e-5)


@pytest.mark.parametrize("order", [1, pytest.param(2, marks=pytest.mark.slow)])  # 2: minutes and 3 GB to compile
def test_the_gap_before_a_hit_at_an_onset_has_its_finite_differences(order):
    """A hit just before a sharp onset, where the cubic split's node masses are negative and cancel the light and dark
    counts of the gap: the likelihood's first and second derivatives in the light's time and strength equal its
    differences."""
    m = toys.model(tts=dict(form="gaussian", sigma_ns=0.8), t_offset_ns=0.0, dark_rate_hz=1e3)
    p = toys.params(m, 1)
    with enable_x64():
        p = {k: jnp.asarray(v, jnp.float64) for k, v in p.items()}
        ph = toys.photons(200, 1, t0=50.0, seed=5)
        h = tg.from_photons(m, (0.0, 100.0), 1, ph, group="pmt")
        h = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), h)

        def nll(x, t):
            q = {**p, "sensors/pmt/t_offset": jnp.full(1, x[0]), "sensors/pmt/efficiency": jnp.full(1, jnp.exp(x[1]))}
            return rd.hits_nll(rd.expected_hits(h, q), dataclasses.replace(one, t=jnp.reshape(t, 1)))

        one = rd.Hits.from_list([0], [50.0], [1.0], 1)
        grad = jax.grad(nll)
        f, df, rtol, atol = (nll, grad, 2e-6, 5e-5) if order == 1 else (grad, jax.jacfwd(grad), 1e-5, 5e-4)
        f, df = jax.jit(f), jax.jit(df)
        for t in np.linspace(47.0, 52.0, 11):
            want = df(jnp.zeros(2), t)
            for i in range(2):  # five points: the charge term's tilt moves a value by its rounding (1e-8)
                d = jnp.zeros(2).at[i].set(4e-3)
                diff = (8 * (f(d, t) - f(-d, t)) - (f(2 * d, t) - f(-2 * d, t))) / (12 * 4e-3)
                np.testing.assert_allclose(diff, want[i], rtol=rtol, atol=atol)


def test_the_grid_does_not_depend_on_values():
    """The time grid comes from the value set's ranges and the gate, never the values a run is given: calibrating a
    value keeps it. The width's range is the set's own width times [r, 1 / r] (TIME_SPREAD_REACH)"""
    g = toys.model().grid((0.0, 100.0))
    assert toys.model(t_offset_ns=9.0).grid((0.0, 100.0)) == g
    assert toys.model(tts=dict(form="gaussian", sigma_ns=3.0)).grid((0.0, 100.0)) != g  # another set's width
    nodes = int(np.ceil(2.0 / (1.2 * TIME_SPREAD_REACH / 4) - 1e-9))
    assert g.dt == 2.0 / nodes  # the narrowest spread / 4, a whole number of nodes per 2 ns sample


def test_density_sums_to_the_pe_at_the_declared_minimum_spread():
    """At the declared minimum time spread (the grid's finest) the density over the gate sums to the photoelectrons"""
    m = toys.model(tts=dict(form="gaussian", sigma_ns=0.8))
    h = tg.from_photons(m, (0.0, 100.0), 1, dict(sensor=np.zeros(1, int), lam=np.full(1, 400.0), pos=toys.AXIS,
                                                 time=np.full(1, 41.3)), group="pmt")  # fmt: skip
    p = toys.params(m, 1)
    p["sensors/pmt/dark_rate"] = np.zeros(1, np.float32)
    np.testing.assert_allclose(float(rd.pe_density(h, p).rate.sum()), float(rd.pe(h, p)[0]), rtol=1e-4)


@pytest.mark.parametrize("split", ["cubic", "linear"])
def test_a_delay_table_bin_is_integrated_exactly_against_the_split_weights(split):
    """No sub-points: each uniform bin's taps sum to 1 and carry its mean exactly, at any node spacing against the
    bins; the cubic split also its variance (it reproduces moments up to the third), the linear split's taps are never
    negative (it reproduces the mean, and adds g (1 - g) dt^2 to the variance)."""
    from lumen.sensors.components import DelayTable

    tab = DelayTable((0.0, 1.0, 2.5, 4.0, 7.3))
    for dt in (0.3, 0.25, 1.0, 1.7):
        off0, ntap, rows, cols, wts = tab.taps(dt, split)
        m = np.zeros((ntap, len(tab.edges) - 1))
        np.add.at(m, (rows, cols), wts)
        t = (off0 + np.arange(m.shape[0])) * dt
        e = np.asarray(tab.edges)
        np.testing.assert_allclose(m.sum(0), 1.0, atol=1e-12)
        np.testing.assert_allclose(t @ m, 0.5 * (e[1:] + e[:-1]), atol=1e-12)
        if split == "cubic":
            np.testing.assert_allclose((t * t) @ m, (0.5 * (e[1:] + e[:-1])) ** 2 + np.diff(e) ** 2 / 12, atol=1e-11)
        else:
            assert wts.min() >= 0.0


TABLE = dict(form="table", edges_ns=[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
             pdf=[0.064, 0.30, 0.25, 0.15, 0.10, 0.06, 0.04, 0.036])  # fmt: skip


def test_each_time_spread_states_its_split_and_spacing():
    """A smooth spread (Gaussian, EMG) keeps the cubic split at sigma / 4; a table (uniform within bins) gets the
    linear split at a sixteenth of its narrowest bin, its delay taps split alike."""
    for tts in (toys.toy_set()["tts"], dict(form="emg", sigma_ns=0.8, tau_ns=2.0, shift_ns=0.0)):
        m = toys.model(tts=tts, readout="hits")
        g = m.grid((0.0, 120.0))
        assert (g.split, g.dt) == ("cubic", m.ranges["tts/sigma"][0] / 4)
    delay = dict(form="table", edges_ns=[0.0, 1.0, 2.0, 4.0], pdf=[0.5, 0.3, 0.2])
    m = toys.model(tts=TABLE, delay=delay, readout="hits")
    g = m.grid((0.0, 120.0))
    assert (g.split, g.dt) == ("linear", 1.0 / 16)
    assert m.delay.taps(g.dt, g.split)[4].min() >= 0.0


def test_a_smooth_spread_s_time_cells_are_the_cubic_lagrange_weights_bitwise():
    """The cubic split is unchanged for a smooth spread: the time cells of times at every phase are the four-node
    Lagrange weights, formed as before, bit for bit."""
    g = toys.model().grid((0.0, 120.0))
    t = jnp.asarray(np.random.default_rng(0).uniform(10.0, 100.0, 4096), jnp.float32)
    w = tg._time_weights(g, t)
    x = jnp.clip((t - g.t0) / g.dt, -4.0, g.nt + 4.0)
    j = jnp.floor(x)
    f = x - j
    want = [-f * (f - 1.0) * (f - 2.0) / 6.0, (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0,
            -(f + 1.0) * f * (f - 2.0) / 2.0, (f + 1.0) * f * (f - 1.0) / 6.0]  # fmt: skip
    assert len(w) == 4
    for o, ((n, wi), wa) in enumerate(zip(w, want, strict=True)):
        assert np.array_equal(np.asarray(n), np.asarray(j).astype(np.int32) + o - 1)
        assert np.array_equal(np.asarray(wi), np.asarray(wa))


def _table_light(m, n=20000, n_sensors=4, seed=0):
    """Light at one instant (a flash near the sensors): the case where a split that overshoots a step goes negative."""
    return tg.from_photons(m, (0.0, 120.0), n_sensors, toys.photons(n, n_sensors, t0=40.0, spread=0.02, seed=seed),
                           group="pmt")  # fmt: skip


def test_a_table_spread_s_expected_density_is_never_negative_and_it_samples():
    """A table spread's light at one instant: the node masses are never negative, the density only by its rounding,
    and ``sample`` draws an event (the cubic split overshot each step into negative node mass, and sample refused)."""
    m = toys.model(tts=TABLE, delay=dict(form="table", edges_ns=[0.0, 1.0, 2.0, 4.0], pdf=[0.5, 0.3, 0.2]))
    h = _table_light(m)
    p = toys.params(m, n_sensors=4)
    ev = rd.sample(h, p, seed=1)
    assert ev.pe.sum() > 0 and len(ev.hits.t) > 0
    assert float(jnp.min(h.time)) >= 0.0


def test_sample_refuses_a_density_negative_beyond_its_rounding():
    """A negative node mass far beyond the convolutions' rounding (``density_rounding``) is a defect, refused."""
    m = toys.model()
    h = toys.hist(m, n=400, n_sensors=3)
    bad = dataclasses.replace(h, time=h.time.at[1, h.grid.nt // 2].add(-0.5 * float(jnp.max(h.time[1]))))
    with pytest.raises(ValueError, match="negative beyond its floating-point rounding"):
        rd.sample(bad, toys.params(m), seed=1)
    rd.sample(h, toys.params(m), seed=1)  # the same light unchanged samples


def test_a_table_group_s_hit_likelihood_converges_at_its_node_spacing(monkeypatch):
    """The hit likelihood of a table group's event of light at one instant at its node spacing (a sixteenth of a bin)
    is within 1 of its value on nodes four times finer. The likelihood reads the intensity at each hit's time, and a
    node grid moves each step of the intensity by up to a node spacing, so the error falls as the spacing (at one node
    per bin it was off by 132)."""
    m = toys.model(tts=TABLE, readout="hits")
    n_s = 8
    ph = toys.photons(6000, n_s, t0=40.0, spread=0.02, seed=4)
    rng = np.random.default_rng(5)  # the event: photoelectrons drawn from the spread itself, no grid
    e, pdf = np.asarray(TABLE["edges_ns"]), np.asarray(TABLE["pdf"])
    i = rng.choice(len(pdf), size=len(ph["time"]), p=pdf / pdf.sum())
    t = ph["time"] + e[i] + rng.random(len(i)) * np.diff(e)[i] + 5.0  # + the toy's t_offset
    p = toys.params(m, n_sensors=n_s)
    h = tg.from_photons(m, (0.0, 120.0), n_s, ph, group="pmt")
    data = rd.electronics(m, values(h, p), ph["sensor"], t, rng, n_s, (0.0, 120.0)).hits

    def nll():
        return float(rd.hits_nll(rd.expected_hits(tg.from_photons(m, (0.0, 120.0), n_s, ph, group="pmt"), p), data))

    at = nll()
    monkeypatch.setattr(tg, "NODES_PER_SIGMA", 4 * tg.NODES_PER_SIGMA)
    fine = nll()
    assert abs(at - fine) <= 1.0, (at, fine)


@pytest.mark.parametrize("gate", [(100.0, 100.0), (500.0, 0.0), (0.0, float("inf"))])
def test_a_timed_grid_refuses_a_gate_that_reads_no_light(gate):
    with pytest.raises(ValueError, match="readout gate"):
        toys.model().grid(gate)


def test_the_time_weight_is_one_path_for_values_and_tracers():
    """The time histogram's weight per charge cell is the same, bitwise, at concrete values and traced (a run at a
    value and the primal of its derivative weigh the time histogram alike): QE x CE, two tables."""
    m = toys.model()
    v = m.split(toys.params(m), "pmt")
    assert len(m.tables) >= 2
    concrete = np.asarray(m.acceptance(v))
    traced = np.asarray(jax.jit(lambda x: m.acceptance(x))(v))
    assert concrete.dtype == np.float32 and np.array_equal(concrete, traced)


def test_sensor_ids_outside_the_group_are_refused():
    """A sensor id outside [0, S) is refused where it enters: a photon list, a hit list, given photoelectrons."""
    m = toys.model()
    ph = toys.photons(50, 3, seed=1)
    with pytest.raises(ValueError, match=r"sensor ids are integers in \[0, 2\)"):
        tg.from_photons(m, (0.0, 120.0), 2, ph, group="pmt")
    with pytest.raises(ValueError, match="must be finite"):
        tg.from_photons(
            m, (0.0, 120.0), 3, dict(ph, time=np.where(np.arange(50) == 3, np.nan, ph["time"])), group="pmt"
        )
    with pytest.raises(ValueError, match="sensor ids"):
        rd.Hits.from_list([0, -1], [1.0, 2.0], [1.0, 1.0], 3)
    v = values(tg.from_photons(m, (0.0, 120.0), 3, ph, group="pmt"), toys.params(m))
    with pytest.raises(ValueError, match="sensor ids"):
        rd.electronics(m, v, [0, 3], [1.0, 2.0], np.random.default_rng(0), 3)


def test_hits_of_another_group_size_are_refused():
    """hits_nll refuses a hit list made for another number of sensors (JAX would clamp its rows silently)."""
    m = toys.model()
    h = tg.from_photons(m, (0.0, 120.0), 3, toys.photons(200, 3, seed=2), group="pmt")
    eh = rd.expected_hits(h, toys.params(m))
    with pytest.raises(ValueError, match="hits_nll: the hits are of 4 sensors"):
        rd.hits_nll(eh, rd.Hits.from_list([0], [10.0], [1.0], 4))


def test_pe_of_a_light_is_every_sensor_s_and_the_public_names():
    """``pe`` of Histograms is its group's; of a Light, every sensor of the detector in the arrivals' order: each
    group's at its sensors (``Histograms.sensors``), 0 at a sensor of no modelled group. ``lumen`` names neither
    ``surfaces`` nor ``Speed``, and ``dir(lumen)`` lists the lazy names."""
    import lumen
    from lumen.api import Light

    m = toys.model()
    p = toys.params(m)
    h = tg.from_photons(m, (0.0, 120.0), 3, toys.photons(500, 3, seed=4), group="pmt")
    a, b = (dataclasses.replace(h, sensors=s) for s in ((4, 0, 2), (1, 3, 5)))  # two groups of one value set
    light = Light(arrivals=np.zeros(7), arrivals_error=None, mean_arrival_time=None, health=None,
                  groups={"near": a, "far": b})  # fmt: skip
    q = np.asarray(rd.pe(h, p))
    want = np.zeros(7)
    want[[4, 0, 2]] += q
    want[[1, 3, 5]] += q
    np.testing.assert_allclose(np.asarray(rd.pe(light, p)), want, rtol=1e-6)
    assert "surfaces" not in lumen.__all__ and "Speed" not in lumen.__all__ and not hasattr(lumen, "Speed")
    assert {"Controls", "compare", "diagnostics", "sensors", "tools"} <= set(dir(lumen))


@pytest.mark.parametrize("form", ["gaussian", "emg", "table"])
def test_a_fitted_time_spread_recovers_the_true_one(form):
    """hits_nll's time term is the spread's density: fitted to hits drawn from the true spread (one hit per sensor at
    the spread's quantiles: the infinite-data limit), the width (a table's location) is the likelihood's minimum.

    It was the mass of a 1 ns box about the hit, whose fit narrows the spread by the box: a 0.6 ns Gaussian or emg
    width came back 0.525 (sqrt(0.6^2 - 1/12)), and this table's location 0.08 ns late.
    """
    t0, off, n = 20.0, 5.0, 400
    u = (np.arange(n) + 0.5) / n
    fe = dict(toys.toy_set()["frontend"], window_ns=0.0)  # one photoelectron per window: only the time term moves
    if form == "table":
        edges, pdf = [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], [0.05, 0.4, 0.25, 0.12, 0.08, 0.05, 0.03, 0.02]
        tts, key, true, step = dict(form="table", edges_ns=edges, pdf=pdf), "t_offset", off, 0.02
        lag = np.interp(u, np.r_[0.0, np.cumsum(pdf)] / sum(pdf), edges)
    else:
        tts = dict(form="gaussian", sigma_ns=0.6) if form == "gaussian" else dict(form="emg", sigma_ns=0.6, tau_ns=2.0,
                                                                                  shift_ns=0.0)  # fmt: skip
        key, true, step = "tts/sigma", 0.6, 0.025
        lag = stats.norm.ppf(u, scale=0.6) if form == "gaussian" else stats.exponnorm.ppf(u, 2.0 / 0.6, scale=0.6)
    m = toys.model(tts=tts, frontend=fe, time_walk=None)
    ph = dict(sensor=np.arange(n), lam=np.full(n, 400.0), pos=np.repeat(toys.AXIS, n, 0), time=np.full(n, t0))
    h = tg.from_photons(m, (0.0, 60.0), n, ph, group="pmt")
    p = toys.params(m, n)
    p["sensors/pmt/dark_rate"] = np.zeros(n, np.float32)  # a dark floor would pull the width in
    data = rd.Hits.from_list(np.arange(n), t0 + off + lag, np.ones(n), n)

    def nll(x):
        q = dict(p)
        q[f"sensors/pmt/{key}"] = np.full_like(p[f"sensors/pmt/{key}"], x)
        return float(rd.hits_nll(rd.expected_hits(h, q), data))

    at = nll(true)
    assert at < nll(true - step) and at < nll(true + step)


def test_every_readout_refuses_an_event_split_light_and_names_light_event():
    """A light of simulate(..., events=E) holds a charge histogram per event: each readout refuses it with the remedy
    (light.event(e)) instead of failing in an einsum; one event's light reads out."""
    import types

    m = toys.model()
    h = toys.hist(m, n=200)
    p = toys.params(m)
    two = dataclasses.replace(h, charge=jnp.stack([h.charge, h.charge]))
    light = types.SimpleNamespace(arrivals=np.zeros((2, 3), np.float32), groups={"pmt": two})
    readouts = [lambda x: rd.pe(x, p), lambda x: rd.expected_hits(x, p), lambda x: rd.expected_waveform(x, p),
                lambda x: rd.pe_density(x, p), lambda x: rd.sample(x, p, seed=0)]  # fmt: skip
    for f in [*readouts, lambda x: rd.pe(light, p)]:
        with pytest.raises(ValueError, match=r"light\.event\(e\)"):
            f(two)
    for f in readouts:
        f(h)


def test_the_waveform_variance_is_above_the_noise_where_no_light_arrives():
    """The pulse folds of the density are non-negative (their FFT round-off is not): the variance is at least the
    noise's, so waveform_nll is finite at a small noise; a waveform readout needs a noise > 0 (refused at load)."""
    fe = dict(toys.toy_set()["frontend"], noise=1e-3)
    m = toys.model(frontend=fe)
    h = toys.hist(m, n=4000, t0=30.0, spread=2.0)
    w = rd.expected_waveform(h, toys.params(m))
    assert float(jnp.min(w.variance)) >= 0.999e-6
    assert np.isfinite(float(rd.waveform_nll(w, w.mean)))
    with pytest.raises(value_sets.SensorValuesError, match="frontend/noise > 0"):
        toys.model(frontend=dict(fe, noise=0.0))
    assert toys.model(readout="hits", frontend=dict(fe, noise=0.0)).readout == "hits"  # no waveform: no noise needed


def test_expected_hits_of_a_pe_readout_is_refused_by_name():
    """A value set with readout 'pe' (photoelectrons only: no time, charge or frontend) has no hits: expected_hits
    says so, as pe_density and expected_waveform do, not a KeyError from the missing frontend."""
    m = toys.model(readout="pe", tts=None, charge=None, threshold=None, time_walk=None, pulse=None, gain=1.0,
                   dark_rate_hz=0.0, frontend=dict(sampling_ns=1.0, unit="pe", window_ns=0.0, charge_step_pe=0.25,
                                                   charge_max_pe=4.0))  # fmt: skip
    h = toys.hist(m, n=200)
    p = toys.params(m)
    assert float(rd.pe(h, p).sum()) > 0
    with pytest.raises(ValueError, match=r"readout 'pe'.*no hits"):
        rd.expected_hits(h, p)


@pytest.mark.parametrize("q", [1e-39, 1e-35, 4e-35, 1.0])
def test_a_tiny_overflow_cell_keeps_timed_derivatives_finite(q):
    """An overflow cell holding only a cubic split's tiny signed share of a deposit (q ~ 1e-35) made the quotient rule's
    1 / q^2 infinite in float32 and every bin of its sensor NaN (SBND, 43 % of the runs). The density and the expected
    hits read it by ``detection.at_mean_time``: their derivatives are finite, for a tangent of the cell's own size and
    for a large one off its mean time; the density's value is the plain formula's."""
    m = toys.model(readout="hits")
    h = tg.from_photons(m, (0.0, 120.0), 3, toys.photons(500, t0=40.0, spread=5.0), group="pmt")
    p = {f"sensors/pmt/{k}": x for k, x in m.values.items()}
    v = values(h, p)
    late = jnp.zeros_like(h.late).at[0].set(jnp.asarray([q, q * 60.0], jnp.float32))
    large = jnp.zeros_like(h.late).at[0].set(jnp.asarray([100.0, 100.0 * 160.0], jnp.float32))
    for f in (lambda c: detection.density(c, v), lambda c: rd.expected_hits(c, p).p_hit):
        for tangent in (late, large):
            y, dy = jax.jvp(lambda c, f=f: f(dataclasses.replace(h, late=c)), (late,), (tangent,))
            assert bool(jnp.all(jnp.isfinite(y))) and bool(jnp.all(jnp.isfinite(dy)))
    alone = dataclasses.replace(h, time=jnp.zeros_like(h.time), late=late, early=jnp.zeros_like(h.early))
    F = detection.spread(h, v)[0]
    edges = h.gate[0] + h.grid.dt * jnp.arange(detection.n_bins(h)[0] + 1) - jnp.ravel(v["t_offset"])[0]
    want = q * float(detection.time_scale(h, v)[0]) * jnp.diff(F((edges - 60.0)[None, :]))[0]
    np.testing.assert_allclose(np.asarray(detection.density(alone, v))[0], np.asarray(want), rtol=1e-4, atol=1e-6 * q)


def test_the_shared_quotient_has_a_finite_tangent_at_tiny_mass():
    """``safe.quotient`` (the mean time, the pe scale, the mean arrival time): value n / d, tangent (dn - r dd) / d,
    finite where the quotient rule squares a tiny d to 0, and equal to it elsewhere."""
    from lumen._core.safe import quotient

    r, dr = jax.jvp(quotient, (jnp.float32(3e-35), jnp.float32(1e-35)), (jnp.float32(2e-35), jnp.float32(1e-35)))
    assert float(r) == pytest.approx(3.0, rel=1e-6)
    assert float(dr) == pytest.approx((2e-35 - 3 * 1e-35) / 1e-35, rel=1e-4)
    r0, dr0 = jax.jvp(quotient, (jnp.float32(5.0), jnp.float32(0.0)), (jnp.float32(2.0), jnp.float32(1.0)))
    assert float(r0) == 5.0 and float(dr0) == 2.0  # n, dn where d is 0
    for n, d, dn, dd in ((3.0, 2.0, 0.5, -0.25), (1e3, 7.0, 2.0, 3.0)):
        _, a = jax.jvp(quotient, (jnp.float32(n), jnp.float32(d)), (jnp.float32(dn), jnp.float32(dd)))
        assert float(a) == pytest.approx(dn / d - n * dd / d**2, rel=1e-6)


def test_the_masses_at_the_run_s_values_are_linear_and_exact_at_zero_mass():
    """At the values the run weighted its time histogram by (``Histograms.acceptance``) the time scale is the
    efficiency exactly (R = 1, ``detection.time_scale``), so the masses are linear in the tallies: a sensor of zero
    light whose deposits carry a tangent gets efficiency x the time histogram's tangent (no 0 / 0; val: the
    pe / total form lost 23 % of d pe / dE at 2^12), and reverse mode works (grad = jvp). After tracking, a uniformly
    scaled table is exact: the masses' total is pe."""
    from lumen.readout import detection as D  # noqa: N812

    m = toys.model(readout="hits")
    h = tg.from_photons(m, (0.0, 120.0), 3, toys.photons(500, t0=40.0, spread=5.0), group="pmt")
    p = {f"sensors/pmt/{k}": x for k, x in m.values.items()}
    v = values(h, p)
    eff = np.broadcast_to(np.asarray(v["efficiency"], np.float32), (3,))
    np.testing.assert_array_equal(np.asarray(D.time_scale(h, v)), eff)
    z = dataclasses.replace(h, charge=h.charge.at[0].set(0.0), time=h.time.at[0].set(0.0), late=h.late.at[0].set(0.0),
                            early=h.early.at[0].set(0.0))  # fmt: skip
    tan = dataclasses.replace(z, charge=jnp.ones_like(h.charge), time=jnp.ones_like(h.time),
                              late=jnp.zeros_like(h.late), early=jnp.zeros_like(h.early))  # fmt: skip
    (H, _, _), (dH, _, _) = jax.jvp(lambda x: D.masses(x, v), (z,), (tan,))
    assert float(jnp.abs(H[0]).max()) == 0.0
    np.testing.assert_allclose(np.asarray(dH[0]), eff[0] * np.ones(h.time.shape[1:]), rtol=1e-6)

    def f(th, fn):
        hh = dataclasses.replace(h, time=h.time * th, late=h.late * th, charge=h.charge * th)
        return jnp.sum(fn(hh, v)[0] if fn is D.masses else fn(hh, v))

    for fn in (D.masses, D.density):
        g = jax.grad(f)(jnp.float32(1.0), fn)
        _, d = jax.jvp(lambda t, fn=fn: f(t, fn), (jnp.float32(1.0),), (jnp.float32(1.0),))
        assert float(g) == pytest.approx(float(d), rel=1e-5)
    qe = dict(v, qe=jnp.asarray(v["qe"]) * 1.3)
    H2, late2, early2 = D.masses(h, qe)
    tot = H2.sum(-1) + late2[:, 0] + early2[:, 0]
    np.testing.assert_allclose(np.asarray(tot), np.asarray(D.expected_pe(h, qe)), rtol=1e-5)


def test_an_overflow_cell_is_linear_in_its_tangents():
    """``detection.at_mean_time``: q G(qt / q) with the exact derivative of an ordinary cell, linear in the tangents
    (reverse mode: grad = jvp), 0 with derivative 0 at a cell of zero light (the limit there, dq G(dqt / dq), is a
    ratio of tangents), and 0 where the mean time is past float32's range (light beyond every bin)."""
    from lumen.readout import detection as D  # noqa: N812

    def g(t):
        return jnp.stack([jnp.exp(-t / 10.0), t], -1)

    q, qt, dq, dqt = (jnp.full(1, x, jnp.float32) for x in (2.0, 12.0, 0.5, 4.0))
    y, dy = jax.jvp(lambda a, b: D.at_mean_time(a, b, g), (q, qt), (dq, dqt))
    y0, ref = jax.jvp(lambda a, b: a[:, None] * g(b / a), (q, qt), (dq, dqt))
    np.testing.assert_allclose(np.asarray(y), np.asarray(y0), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(dy), np.asarray(ref), rtol=1e-5)
    gq, gqt = jax.grad(lambda a, b: jnp.sum(D.at_mean_time(a, b, g)), argnums=(0, 1))(q, qt)
    assert float(gq[0] * dq[0] + gqt[0] * dqt[0]) == pytest.approx(float(jnp.sum(dy)), rel=1e-5)
    z = jnp.zeros(1, jnp.float32)
    y, dy = jax.jvp(lambda a, b: D.at_mean_time(a, b, g), (z, z), (jnp.full(1, 2.0), jnp.full(1, 14.0)))
    assert float(jnp.abs(y).max()) == 0.0 and float(jnp.abs(dy).max()) == 0.0
    y, dy = jax.jvp(lambda a, b: D.at_mean_time(a, b, g), (jnp.full(1, 1e-38), jnp.full(1, 1e3)),
                    (jnp.full(1, 1.0), jnp.full(1, 1.0)))  # fmt: skip
    assert bool(jnp.all(jnp.isfinite(y))) and bool(jnp.all(jnp.isfinite(dy))) and float(jnp.abs(y).max()) == 0.0

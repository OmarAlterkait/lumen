"""lumen.tools: named keys as a vector, the Fisher information, the fit, the losses and the scans, on a closed-form
model over a toy detector's parameters (no photon loop), and one fit through simulate.

The closed-form model: expected counts mu_i = A_i R^a_i exp(-L_i / ABS_k(i)) (1 + c_i sigma_alpha), from the toy's
REFLECTIVITY table (R, two knots), ABSLENGTH table and sigma_alpha, plus per-sensor efficiencies (the nuisances)."""

import importlib

import jax.numpy as jnp
import numpy as np
import pytest
from test_api import INSIDE, converted  # noqa: F401 -- the toy detector, converted once

import lumen
from lumen import tools
from lumen.format.calibrations import Table
from lumen.tools.fit import TRUTH_SEEDS

R, ABS, SA = "surfaces/Liner/REFLECTIVITY", "materials/Water/ABSLENGTH", "surfaces/Liner/sigma_alpha"
RI = "materials/Water/RINDEX"
AMP = jnp.asarray([400.0, 900.0, 250.0, 1300.0, 700.0, 520.0], jnp.float32)  # six bins
POW = jnp.asarray([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 3.0], [0.5, 0.5], [0.0, 0.0]], jnp.float32)
DIST = jnp.asarray([1.0, 2.0, 0.5, 1.5, 3.0, 2.5], jnp.float32)
KNOT = jnp.asarray([0, 1, 0, 1, 0, 1])  # the ABSLENGTH knot each bin's path is in


def model(p, seed=0):  # no Monte Carlo: both runs are the same
    r, a = p[R].value, p[ABS].value
    return AMP * jnp.prod(r**POW, axis=1) * jnp.exp(-DIST / a[KNOT]) * (1.0 + 3.0 * p[SA] * (1.0 + POW[:, 1]))


@pytest.fixture(scope="module")
def p0(converted):  # noqa: F811
    return lumen.load(converted).params()


def test_a_space_is_its_keys_values_transformed_by_their_range(p0):
    s = tools.Space(p0, [R, ABS, SA])
    assert s.sizes == (2, 2, 1) and [s.transform(k) for k in (R, ABS, SA)] == ["logit", "log", "logit"]
    assert tools.Space(p0, [RI]).transform(RI) == "log" and p0.info(RI).range == (1.0, np.inf)
    assert p0.info(R).range == (0.0, 1.0) and p0.info(ABS).range == (0.0, np.inf)
    (lo, hi), x, r = p0.info(SA).range, s.vector(), np.asarray(p0[R].value, np.float64)
    np.testing.assert_allclose(x[:2], np.log(r / (1.0 - r)))
    np.testing.assert_allclose(x[2:4], np.log(p0[ABS].value)) and np.testing.assert_allclose(x[4], np.log(
        (p0[SA] - lo) / (hi - p0[SA])))  # fmt: skip
    back = s.params(x + np.r_[0.1, 0.0, 0.2, 0.0, 0.05])
    assert isinstance(back[R], Table) and np.array_equal(back[R].energy, p0[R].energy)
    np.testing.assert_allclose(back[R].value[0], 1.0 / (1.0 + np.exp(-(x[0] + 0.1))), rtol=1e-6)
    np.testing.assert_allclose(back[ABS].value[0], p0[ABS].value[0] * np.exp(0.2), rtol=1e-6)
    np.testing.assert_allclose(back[SA], lo + (hi - lo) / (1.0 + np.exp(-(x[4] + 0.05))), rtol=1e-6)
    np.testing.assert_allclose(s.vector(back), x + np.r_[0.1, 0.0, 0.2, 0.0, 0.05], rtol=1e-5)


def test_a_two_sided_range_is_never_left_and_a_fit_refuses_what_a_run_would_count_invalid(p0):
    """A key with two finite ends is varied in the logit of its place in the range: no step leaves it (in log, a
    REFLECTIVITY of 0.9 one step of 0.2 up is 1.1), a value at an end is refused; the standard error is the logit's
    times dv/dx = (v - lo) (hi - v) / (hi - lo). A fit refuses a vector outside a key's range (a key varied as its
    value, or a factor) and counts or derivatives that are not finite, rather than going on from them."""
    s = tools.Space(p0, [R])
    far = s.values(s.vector() + 20.0)[R]
    assert np.all((far > 0.0) & (far <= 1.0)) and np.all(np.isfinite(far))
    assert np.all(np.asarray(s.params(s.vector() + 0.2)[R].value) < 1.0)
    x = s.vector()
    r = np.asarray(p0[R].value, np.float64)
    np.testing.assert_allclose(s.sigma(np.diag([0.01, 0.04]), x)[R], [0.1, 0.2] * r * (1.0 - r), rtol=1e-12)
    with pytest.raises(ValueError, match="at an end of its range"):
        s.vector(p0.set(R, Table(p0[R].energy, np.array([1.0, 0.8]))))
    factor = tools.Space(p0, factors=[R])
    with pytest.raises(ValueError, match=r"outside the declared range of \['surfaces/Liner/REFLECTIVITY'\]"):
        tools.jacobian(model, factor, np.r_[np.nan])  # a vector no transform maps inside
    sqrt1 = lambda p, seed=0: AMP[:2] * jnp.sqrt(0.85 - p[R].value)  # noqa: E731 -- NaN above 0.85
    with pytest.raises(ValueError, match="not finite"):
        tools.fit(sqrt1, s, np.ones(2), steps=2)


def test_a_factor_takes_the_range_its_key_implies_and_the_rule_of_any_key(p0):
    """A factor f keeps every entry f b of its key inside the key's [lo, hi]: an entry b > 0 bounds it to [lo / b,
    hi / b], an entry b < 0 to [hi / b, lo / b], an entry 0 not at all, and f > 0. Then it is varied as any key with
    that range: logit for two finite ends, the log of its distance from one (lumen 0.2.3 took every factor in log, so a
    REFLECTIVITY factor stepped past 1 and the fit raised: the SBND notebook 04 toys at 1e6 photons)."""
    from lumen.tools.space import factor_range

    assert factor_range(np.array([0.9, 0.8]), 0.0, 1.0) == (0.0, pytest.approx(1 / 0.9))
    assert factor_range(np.array([0.5, 0.0, -0.25]), -1.0, 1.0) == (0.0, pytest.approx(2.0))
    assert factor_range(np.array([2.0, 4.0]), 1.0, np.inf) == (pytest.approx(0.5), np.inf)
    assert factor_range(np.array([-2.0, -4.0]), -np.inf, -1.0) == (pytest.approx(0.5), np.inf)
    assert factor_range(np.array([0.0, 0.0]), 0.0, 1.0) == (0.0, np.inf)
    s = tools.Space(p0, factors=[R, ABS, RI])
    assert [s.transform(k) for k in (R, ABS, RI)] == ["logit", "log", "log"]
    assert s.range(R) == (0.0, pytest.approx(1 / 0.9)) and s.range(ABS) == (0.0, np.inf)
    assert s.range(RI) == (pytest.approx(1 / 1.33), np.inf)
    np.testing.assert_allclose(s.vector(), [np.log(1.0 / (1 / 0.9 - 1.0)), 0.0, np.log(1.0 - 1 / 1.33)], rtol=1e-6)
    assert s.values(s.vector()) == pytest.approx({R: 1.0, ABS: 1.0, RI: 1.0})
    np.testing.assert_allclose(s.vector(s.params(s.vector() + 0.3)), s.vector() + 0.3, rtol=1e-5)
    far = s.params(s.vector() + np.r_[30.0, 0.0, -30.0])
    assert np.all(np.asarray(far[R].value) <= 1.0) and np.all(np.asarray(far[RI].value) >= 1.0)
    assert s.entry(R, 1.05) == pytest.approx(np.log(1.05 / (1 / 0.9 - 1.05)))


def test_a_one_sided_range_is_varied_in_the_log_of_the_distance_from_its_end(p0):
    """[lo, inf) enters as log(v - lo) and (-inf, hi] as log(hi - v), as [0, inf) entered in log: a RINDEX ([1, inf))
    was varied as its value, so a fit whose data want it below 1 stepped there and raised (lumen 0.2.3). It now walks
    toward 1, never past it, and says it sits at the end, with no symmetric error for the key."""
    s = tools.Space(p0, [RI])

    def lin(p, seed=0):
        return AMP[:3] * (p[RI].value - 0.95)

    data = np.asarray(AMP[:3], np.float64) * (0.97 - 0.95)  # the counts of n = 0.97, below the range
    res = tools.fit(lin, s, data, steps=200)
    assert np.all(s.values(res.x)[RI] >= 1.0) and res.at_bound == (RI,), res.reason
    assert np.all(np.isnan(res.sigma[RI])) and "range" in res.reason
    n = np.asarray(p0[RI].value, np.float64)
    assert s.transform(RI) == "log" and s.range(RI) == (1.0, np.inf)
    np.testing.assert_allclose(s.vector(), np.log(n - 1.0))
    assert np.all(np.asarray(s.params(s.vector() - 30.0)[RI].value) >= 1.0)


def test_a_factor_fit_stays_in_range_and_says_when_it_sits_at_the_end(p0):
    """Data that want the REFLECTIVITY above 1 (its factor 1.2, past 1 / 0.9): the fit stays inside, ends against
    the factor's upper end and says so (``at_bound``, no symmetric error for that key, the others' kept); lumen 0.2.3
    raised a ValueError mid-fit. Poisson toys of a factor near its end all fit (they raised in lumen 0.2.3)."""
    s = tools.Space(p0, [SA], factors=[R])
    r, a = 1.2 * np.asarray(p0[R].value, np.float64), np.asarray(p0[ABS].value, np.float64)
    pw, amp, dist = np.asarray(POW, np.float64), np.asarray(AMP, np.float64), np.asarray(DIST, np.float64)
    data = amp * np.prod(r**pw, 1) * np.exp(-dist / a[np.asarray(KNOT)]) * (1 + 3 * p0[SA] * (1 + pw[:, 1]))
    res = tools.fit(model, s, data, steps=200)
    assert 0.0 < s.values(res.x)[R] <= 1 / 0.9 and res.at_bound == (R,), res.reason
    assert np.isnan(res.sigma[R]) and np.isfinite(res.sigma[SA]) and "range" in res.reason
    dim = lambda p, seed=0: 0.5 * model(p)  # noqa: E731 -- faint: the toys' errors reach the end
    truth = np.r_[s.vector()[0], s.entry(R, 1.08)]
    cov = tools.coverage(dim, s, truth, toys=20, seed=3, steps=20)
    assert np.all(np.isfinite(cov.fits)) and np.all(s.values(f)[R] < 1 / 0.9 for f in cov.fits)


def test_the_jacobian_is_one_forward_derivative_per_entry(p0):
    import jax

    s = tools.Space(p0, [R, ABS, SA])
    x = s.vector()
    J, mu = tools.jacobian(model, s, x)
    want = np.asarray(jax.jacfwd(lambda v: model(s.params(v)))(jnp.asarray(x, jnp.float32)))
    assert J.shape == (6, 5) and np.allclose(J, want, rtol=1e-5) and np.allclose(mu, np.asarray(model(p0)), rtol=1e-6)


def test_the_fit_recovers_the_values_its_data_were_made_at(p0):
    s = tools.Space(p0, [R, SA])
    truth = s.vector() + np.r_[-0.15, 0.1, 0.04]
    data = np.asarray(model(s.params(truth)), np.float64)  # the expectation: no noise, an exact optimum
    res = tools.fit(model, s, data, steps=50)
    np.testing.assert_allclose(res.x, truth, atol=1e-3)  # the model runs in float32
    assert res.history and res.nll <= 1e-6 * data.sum()  # at the fit (history: where each step starts)
    # the covariance is the inverse Fisher information at the fit; its standard errors in the keys' own units
    F = tools.fisher(model, s, res.x)
    np.testing.assert_allclose(res.cov, np.linalg.inv(F), rtol=1e-3)
    assert set(res.sigma) == {R, SA} and np.shape(res.sigma[R]) == (2,) and res.sigma[SA] > 0


def test_a_fit_runs_its_model_once_per_vector_and_seed(p0, monkeypatch):
    """A fit never runs the same Jacobian twice: it ran the last vector's two seeds again for its result (6 of the 36
    model runs of a notebook 04 toy on SBND, each a 2^20-sample simulate); with a key held, the held key's columns are
    run once more at the end, for the whole vector's covariance."""
    fm = importlib.import_module("lumen.tools.fit")  # the module (lumen.tools.fit is the function)
    s = tools.Space(p0, [R, SA])
    data = np.asarray(model(s.params(s.vector() + np.r_[-0.15, 0.1, 0.04])), np.float64)
    runs, jac = [], fm._jacobian

    def counted(model, space, x, seed=0, entries=None):
        every = range(len(x)) if entries is None else entries  # None: every entry
        runs.append((np.asarray(x, np.float64).tobytes(), seed, tuple(int(i) for i in every)))
        return jac(model, space, x, seed, entries)

    monkeypatch.setattr(fm, "_jacobian", counted)
    for fixed in ((), (SA,)):
        runs.clear()
        res = tools.fit(model, s, data, steps=50, fixed=fixed)
        assert res.converged and len(runs) == len(set(runs)), (fixed, len(runs), len(set(runs)))
        assert len({r[0] for r in runs}) >= len(res.path)  # every vector of the path was run


def test_eliminating_a_nuisance_is_the_schur_complement(p0):
    s = tools.Space(p0, [R, ABS, SA])
    x = s.vector()
    full = tools.fisher(model, s, x)
    reduced = tools.fisher(model, s, x, per_sensor=(ABS,))
    keep = [0, 1, 4]
    # the marginal covariance of the kept entries is the inverse of the Schur complement
    np.testing.assert_allclose(np.linalg.inv(reduced), np.linalg.pinv(full)[np.ix_(keep, keep)], rtol=1e-3)
    with pytest.raises(ValueError, match="not keys of the space"):
        tools.fisher(model, s, x, per_sensor=("sensors/pmt/entry_efficiency",))


def test_the_losses():
    mu, n = jnp.asarray([2.0, 5.0, 0.5]), jnp.asarray([2.0, 5.0, 0.0])
    assert float(tools.poisson_nll(mu, n)) == pytest.approx(0.5)  # 0 where n = mu; mu where n = 0


def test_a_scan_gives_the_loss_its_derivatives_and_their_differences(p0):
    s = tools.Space(p0, [R, ABS, SA])
    data = np.asarray(model(p0), np.float64) * 1.05

    def loss(p):
        return tools.poisson_nll(model(p), data)

    one = tools.scan(loss, s, {SA: np.linspace(0.05, 0.3, 201)})
    assert one.loss.shape == (201,) and one.grad.shape == (1, 201)
    scale = np.max(np.abs(one.grad))  # the central difference's truncation (h^2 / 6 times the third derivative)
    np.testing.assert_allclose(one.grad[0, 1:-1], one.numerical_grad[0, 1:-1], atol=2e-3 * scale)
    spike = "sensors/pmt/entry_efficiency"  # the model does not read it: its derivative is 0
    inside = p0.set(spike, 0.95)  # in [0, 1]: varied in logit, inside its ends
    two = tools.scan(loss, tools.Space(inside, [R, SA, spike]), {SA: [0.1, 0.2, 0.3], spike: [0.5, 0.9]})
    assert two.loss.shape == (3, 2) and two.grad.shape == (2, 3, 2) and np.all(two.grad[1] == 0.0)
    with pytest.raises(ValueError, match="single-number key"):
        tools.scan(loss, s, {R: [0.1, 0.2]})


@pytest.mark.slow  # minutes on 4 CPUs (measured 2.5-9.5 min on roma, 4 workers)
def test_a_fit_through_simulate_recovers_the_reflectivity(converted):  # noqa: F811
    det = lumen.load(converted)
    src = lumen.sources.Point(INSIDE, n_photons=1e4, lam=400.0)
    s = tools.Space(det.params(), factors=[R])

    def light(p, seed):
        return lumen.simulate(det, src, p, samples=4096, seed=seed, backend="xla").arrivals

    truth = np.r_[s.entry(R, 0.8)]
    data = np.mean([np.asarray(light(s.params(truth), 10 + i), np.float64) for i in range(4)], 0)  # other seeds
    res = tools.fit(light, s, data, steps=30)
    f, sigma = s.values(res.x)[R], res.sigma[R]  # the factor and its error
    assert res.converged and res.rank == 1, res.reason
    assert abs(f - 0.8) < 4 * sigma and sigma < 0.08  # no Poisson noise in the data: well inside it (10 % of 0.8)


def test_a_factor_key_is_one_number_on_its_whole_value(p0):
    s = tools.Space(p0, [SA], factors=[ABS])
    assert s.keys == (SA, ABS) and s.sizes == (1, 1) and s.log(ABS)
    np.testing.assert_allclose(s.vector()[1], 0.0, atol=1e-12)  # factor 1 at the space's own values
    back = s.params(np.r_[s.vector()[0], np.log(1.25)])
    np.testing.assert_allclose(back[ABS].value, 1.25 * np.asarray(p0[ABS].value), rtol=1e-6)
    np.testing.assert_allclose(s.vector(back)[1], np.log(1.25), rtol=1e-6)
    assert s.values(np.r_[0.2, np.log(1.25)])[ABS] == pytest.approx(1.25)
    assert s.sigma(np.diag([0.0, 0.01]), np.r_[0.0, np.log(2.0)])[ABS] == pytest.approx(0.2)  # at x: 2 x 0.1
    with pytest.raises(ValueError, match="positive factor"):
        s.vector(p0.set(ABS, Table(p0[ABS].energy, np.asarray(p0[ABS].value) * [1.0, 2.0])))


def test_first_and_second_order_reach_the_same_fit_and_record_their_paths(p0):
    s = tools.Space(p0, [SA], factors=[R, ABS])
    truth = s.vector() + np.r_[0.04, -0.1, 0.15]
    data = np.asarray(model(s.params(truth)), np.float64)
    second = tools.fit(model, s, data, steps=50)
    first = tools.descend(model, s, data, steps=400, lr=0.02)
    for r in (first, second):  # each by its own convergence criterion (the Newton decrement), then to one tolerance
        assert r.converged, r.reason
        np.testing.assert_allclose(r.x, truth, atol=1e-3)
    for r in (first, second):
        assert np.array_equal(r.path[0], s.vector()) and np.array_equal(r.path[-1], r.x)
        assert len(r.path) == len(r.history) + 1 and r.nll == pytest.approx(float(tools.poisson_nll(
            np.asarray(model(r.params)), data)), rel=1e-5, abs=1e-6)  # fmt: skip
    held = tools.fit(model, s, data, steps=50, fixed=(R,))
    assert held.x[1] == s.vector()[1] and held.nll > second.nll
    with pytest.raises(ValueError, match="fixed keys"):
        tools.fit(model, s, data, fixed=("sensors/pmt/entry_efficiency",))


def test_the_profile_is_lowest_at_the_fit_and_toys_cover_the_truth(p0):
    s = tools.Space(p0, [SA], factors=[R])
    truth = s.vector() + np.r_[0.03, -0.1]
    rng = np.random.default_rng(3)
    data = rng.poisson(50.0 * np.asarray(model(s.params(truth)), np.float64))
    m50 = lambda p, seed=0: 50.0 * model(p)  # noqa: E731 -- brighter, so the likelihood is close to Gaussian
    res = tools.fit(m50, s, data, steps=50)
    vals = res.sigma[R] * np.linspace(-2, 2, 9) + s.values(res.x)[R]
    pr = tools.profile(m50, s, data, R, vals, x0=res.x, steps=20)
    assert np.argmin(pr.nll) == 4 and pr.nll[4] == pytest.approx(res.nll, abs=3e-3)  # float32 sums
    np.testing.assert_allclose(pr.nll[[0, 8]] - pr.nll[4], 2.0, rtol=0.25)  # 2 sigma: a rise of 2
    cov = tools.coverage(m50, s, truth, toys=40, seed=5, steps=20)
    assert cov.pulls.shape == (40, 2) and np.all(np.abs(cov.pulls.mean(0)) < 0.6)
    assert np.all((cov.covered > 0.45) & (cov.covered < 0.9))


def test_coverage_fits_each_toy_from_the_space_and_counts_only_converged_fits(p0):
    """Each toy's fit starts at the space's own vector, as a fit of data does, and only a fit that converged with
    finite errors gives a pull: lumen 0.2.3 started every fit at the truth and counted a fit that never moved, or one
    with an undetermined direction (sigma inf, pull 0), as covered."""
    s = tools.Space(p0, [SA], factors=[R])
    truth = s.vector() + np.r_[0.03, -0.1]
    m50 = lambda p, seed=0: 50.0 * model(p)  # noqa: E731
    still = tools.coverage(m50, s, truth, toys=3, seed=1, steps=0)
    assert np.array_equal(still.fits, np.tile(s.vector(), (3, 1)))
    assert not still.converged.any() and still.pulls.shape == (0, 2)
    flat = tools.Space(p0, [SA, RI])  # the model reads no RINDEX: an undetermined direction, infinite error
    cov = tools.coverage(m50, flat, flat.vector(), toys=2, steps=20)
    assert not np.all(np.isfinite(cov.sigma)) and not cov.converged.any() and cov.pulls.shape[0] == 0


def test_the_plots_draw(p0, tmp_path):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from lumen.tools import plot

    s = tools.Space(p0, [SA], factors=[R])
    truth = s.vector() + np.r_[0.02, -0.1]
    data = np.asarray(model(s.params(truth)), np.float64)
    loss = lambda p: tools.poisson_nll(model(p), data)  # noqa: E731
    fits = {"first": tools.descend(model, s, data, steps=5), "second": tools.fit(model, s, data, steps=5)}
    grid = tools.scan(loss, s, {SA: np.linspace(0.05, 0.3, 4), R: np.linspace(0.8, 1.05, 5)})
    figs = [plot.scan(grid, space=s, truth=truth, paths=fits), plot.scan(tools.scan(loss, s, {SA: [0.1, 0.2, 0.3]})),
            plot.convergence(s, fits, truth), plot.errors(s, fits, truth, fits["second"].cov),
            plot.profile(tools.profile(model, s, data, SA, [0.1, 0.2], steps=2), fit=fits["second"], space=s),
            plot.pulls(tools.coverage(model, s, truth, toys=3, steps=2), s)]  # fmt: skip
    pos = np.random.default_rng(0).normal(size=(50, 3))
    figs.append(plot.display(pos, np.arange(50.0), log=True).figure)
    figs.append(plot.event(pos, np.arange(50.0) + 1, np.linspace(0, 10, 50)))
    for i, f in enumerate(figs):
        f.savefig(tmp_path / f"{i}.png")


def test_a_fit_reports_convergence_a_singular_information_and_leaves_dark_cells_out(p0):
    """No silent ends: a fit stopped short says so; an information singular along a direction (only the mean of the
    two REFLECTIVITY knots enters) gives its rank and infinite variance on the entries it reaches, not a pseudo-inverse;
    a cell with counts where the model makes no light has no Poisson likelihood and is left out of the sum, counted in
    ``dropped``, not refused."""
    s = tools.Space(p0, [SA], factors=[R])
    truth = s.vector() + np.r_[0.03, -0.1]
    data = np.asarray(model(s.params(truth)), np.float64)
    short = tools.fit(model, s, data, steps=1)
    assert not short.converged and "1 steps taken" in short.reason and short.rank == 2
    full = tools.fit(model, s, data, steps=50)
    assert full.converged and full.rank == 2 and np.all(np.isfinite(full.cov)), full.reason
    s2 = tools.Space(p0, [R, SA])

    def mean_knots(p, seed=0):
        r = jnp.mean(p[R].value)
        return AMP * r ** POW[:, 0] * (1.0 + 3.0 * p[SA] * (1.0 + POW[:, 1]))

    res = tools.fit(mean_knots, s2, np.asarray(mean_knots(s2.params(s2.vector())), np.float64), steps=5)
    assert res.rank == 2 and np.all(np.isinf(np.diag(res.cov)[:2])) and np.isfinite(res.cov[2, 2])
    assert np.all(np.isinf(res.sigma[R])) and np.isfinite(res.sigma[SA])
    dark = tools.fit(lambda p, seed: jnp.concatenate([model(p), jnp.zeros(1)]), s, np.r_[data, 3.0], steps=50)
    assert dark.dropped == 1 and np.isfinite(dark.nll) and dark.converged, dark.reason
    np.testing.assert_allclose(dark.x, full.x, atol=1e-6)  # the dark cell carries nothing: the same fit
    assert dark.nll == pytest.approx(full.nll, rel=1e-6, abs=1e-9) and full.dropped == 0
    assert tools.descend(model, s, data, steps=2).dropped == 0


def test_toy_data_is_the_mean_of_other_seeds_drawn(p0):
    """``toy_counts`` is the mean of ``TRUTH_SEEDS`` runs at ``seed`` .. ``seed + TRUTH_SEEDS - 1``, Poisson drawn with
    ``seed``: the recipe ``coverage`` fits toys from, so data never come from a seed the fit runs at."""
    s = tools.Space(p0, [SA], factors=[R])
    x = s.vector() + np.r_[0.02, -0.1]
    n = tools.toy_counts(model, s, x, seed=11)  # model ignores the seed: the mean is the model itself
    mu = np.asarray(model(s.params(x)), np.float64)
    assert np.array_equal(n, np.random.default_rng(11).poisson(mu))
    assert np.array_equal(n, tools.toy_counts(model, s, x, seed=11))
    assert not np.array_equal(n, tools.toy_counts(model, s, x, seed=12))
    seen = []

    def watched(p, seed):
        seen.append(int(seed))
        return model(p)

    assert tools.toy_counts(watched, s, x, seed=30).shape == mu.shape
    assert seen == list(range(30, 30 + TRUTH_SEEDS))


CELLS = 4000  # faint cells, 4 counts each: the sum of a run's relative variances over them is what biases a fit on it


def _noisy(p, seed):
    """A Monte Carlo model: the cells' light A R^a exp(-L / ABS) from 15 photons each, the same photons at every value
    (their weights are the values'), so mu and its derivative are noisy together."""
    r = np.random.default_rng(int(seed))
    i = np.arange(CELLS)[:, None]
    paths = jnp.asarray((1.0 + 3.0 * (i % 2)) * r.exponential(1.0, (CELLS, 15)), jnp.float32)  # m: near and far cells
    bounces = jnp.asarray(r.poisson(0.5 + 1.5 * (i // 2 % 2), (CELLS, 15)), jnp.float32)
    amp, scale = jnp.asarray(4.0, jnp.float32), p[R].value[0] ** bounces * jnp.exp(-paths / p[ABS].value[0])
    return amp * jnp.mean(scale, axis=1)


def test_a_fit_to_a_monte_carlo_model_is_unbiased_and_its_errors_cover(p0):
    """Every toy at its own seeds; the truth is the mean of other seeds. One run for both factors of each product
    (equal arrays a, b) is biased and over-confident: the second half shows the test sees it."""
    s = tools.Space(p0, factors=[R, ABS])
    truth = np.r_[s.entry(R, np.exp(-0.1)), s.entry(ABS, np.exp(0.1))]
    mu = np.mean([np.asarray(_noisy(s.params(truth), 900 + i), np.float64) for i in range(8)], 0)
    kind = np.arange(CELLS) % 4  # the cells of one kind expect the same light
    mu = np.array([mu[kind == j].mean() for j in range(4)])[kind]
    rng = np.random.default_rng(1)
    new, old = [], []
    for k in range(12):
        n = rng.poisson(mu)
        new.append(tools.fit(_noisy, s, n, truth, seeds=(2 * k, 2 * k + 1)))
        old.append(tools.fit(lambda p, seed, k=k: _noisy(p, 2 * k), s, n, truth))
    assert all(r.converged for r in new), [r.reason for r in new]
    pulls = np.stack([(r.x - truth) / np.sqrt(np.diag(r.cov)) for r in new])
    assert np.all(np.abs(pulls.mean(0)) < 4 * pulls.std(0, ddof=1) / np.sqrt(12)), pulls.mean(0)
    assert np.all(pulls.std(0, ddof=1) < 2.0), pulls.std(0, ddof=1)
    worst = np.stack([(r.x - truth) / np.sqrt(np.diag(r.cov)) for r in old])
    assert np.max(np.abs(worst.mean(0))) > 2.0, worst.mean(0)


def test_two_equal_seeds_are_refused(p0):
    with pytest.raises(ValueError, match="two independent runs"):
        tools.fit(model, tools.Space(p0, [SA]), np.ones(6), seeds=(3, 3))


def test_the_pulls_plot_reads_each_scalar_key_s_own_column():
    """A vector key (3 entries) ahead of a scalar key: the scalar's pulls are column 3, not column 0 (the panel showed
    the vector's first entry under the scalar's name, and its coverage)."""
    from types import SimpleNamespace

    import matplotlib as mpl

    mpl.use("Agg")
    from lumen.tools import plot

    t = 40
    pulls = np.zeros((t, 4))
    pulls[:, 3] = 3.5  # the scalar key's fits, all 3.5 sigma off
    cov = SimpleNamespace(pulls=pulls, covered=np.array([1.0, 1.0, 1.0, 0.0]))
    space = SimpleNamespace(keys=("qe_per_sensor", "abs_length"), sizes=(3, 1),
                            slice={"qe_per_sensor": slice(0, 3), "abs_length": slice(3, 4)}.get)  # fmt: skip
    fig = plot.pulls(cov, space)
    (ax,) = fig.axes
    assert ax.get_title().startswith("abs_length\ncovered 0.00")
    heights = [p.get_height() for p in ax.patches]
    centre = [p.get_x() + p.get_width() / 2 for p in ax.patches]
    assert centre[int(np.argmax(heights))] > 3.0  # the bar of the 3.5 sigma pulls

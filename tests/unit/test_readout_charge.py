"""The hit likelihood's charge density f(q | m) against a float64 direct sum of the lattice model: windows of
1 + Poisson(m) photoelectrons, each the SPE's masses on the charge lattice, the noise's discrete Gaussian, a linear
read; no grid top, no switch to a Gaussian, a tail that falls, and its derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import readout_toys as toys
from scipy import special, stats

from lumen import readout as rd
from lumen.sensors import SensorValuesError

TABLE = dict(form="table", edges_pe=list(np.linspace(-0.5, 3.0, 15)),
             pdf=list(np.r_[0.2, 1, 3, 6, 9, 8, 6, 4, 2.5, 1.5, 1, 0.5, 0.3, 0.1]))  # fmt: skip
GAUSS_EXP = dict(form="gauss_exp", sigma_pe=0.3, fraction=0.2, tau_pe=0.4)
CROSSTALK = 0.15  # the probability a photoelectron counts as two


def _expected(charge, **frontend):
    fe = dict(toys.toy_set()["frontend"], **frontend)
    m = toys.model(threshold=None, charge=charge, frontend=fe)
    return rd.expected_hits(toys.hist(m, n=50, n_sensors=1, t0=30.0, spread=1.0), toys.params(m))


def _bins(dist, a, b, mid):
    """Float64 masses of a scipy distribution on the bins [a, b], each from its own side of ``mid``."""
    return np.where(a > mid, dist.sf(a) - dist.sf(b), dist.cdf(b) - dist.cdf(a))


def _parts(p):
    """Float64 (w, peak, sigma, tau) and S * S's three parts, scipy's, of a Gaussian-plus-exponential SPE."""
    s, w, tau = (float(p[k]) for k in ("sigma", "fraction", "tau"))
    mu = (1.0 - w * tau) / (1.0 - w)
    two = (stats.norm(2.0 * mu, np.sqrt(2.0) * s), stats.exponnorm(tau / s, mu, s), stats.gamma(2.0, scale=tau))
    return (w, mu, s, tau), two, ((1.0 - w) ** 2, 2.0 * w * (1.0 - w), w * w)


def _masses(charge, p, lo, hi, dq):
    """Float64 SPE masses on the cells k dq, k = lo .. hi - 1 (each from its own side of the peak): (1 - x) S +
    x (S * S), x the cross-talk (S * S a table's masses convolved, gauss_exp's closed form, scipy's parts)."""
    a = (np.arange(lo, hi) - 0.5) * dq
    b = a + dq
    x = float(p.get("crosstalk", 0.0))
    if charge["form"] == "table":
        t, w = np.asarray(charge["edges_pe"]), np.asarray(p["pdf"], np.float64)
        w = w / w.sum() / np.diff(t)
        one = np.sum(np.clip(np.minimum(b[:, None], t[1:]) - np.maximum(a[:, None], t[:-1]), 0.0, None) * w, -1)
        return (1.0 - x) * one + x * np.convolve(one, one)[-lo : -lo + hi - lo]  # cell k of the fold: k - 2 lo
    (f, peak, s, tau), two, wt = _parts(p)
    za, zb = (a - peak) / s, (b - peak) / s
    g = np.where(za > 0.0, stats.norm.sf(za) - stats.norm.sf(zb), stats.norm.cdf(zb) - stats.norm.cdf(za))
    e = np.exp(-np.maximum(a, 0.0) / tau) * -np.expm1(-(np.maximum(b, 0.0) - np.maximum(a, 0.0)) / tau)
    one = (1.0 - f) * g + f * e
    if x == 0.0:
        return one
    return (1.0 - x) * one + x * sum(wk * _bins(d, a, b, d.mean()) for wk, d in zip(wt, two, strict=True))


def _density(charge, p, q):
    """Float64 density (1 / pe) of the SPE with cross-talk at q: a table's S * S the sum over bin pairs of the
    trapezoids of two uniform charges; gauss_exp's scipy's parts."""
    x = float(p.get("crosstalk", 0.0))
    if charge["form"] == "table":
        t, w = np.asarray(charge["edges_pe"]), np.asarray(p["pdf"], np.float64) / np.sum(p["pdf"])
        a, b, width = t[:-1], t[1:], np.diff(t)
        k = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(w) - 1)
        one = np.where((q >= t[0]) & (q < t[-1]), w[k] / width[k], 0.0)
        qq = np.asarray(q)[:, None, None]
        over = np.minimum(b[:, None], qq - a[None, :]) - np.maximum(a[:, None], qq - b[None, :])  # (q, i, j)
        pair = w[:, None] * w[None, :] / (width[:, None] * width[None, :])
        return (1.0 - x) * one + x * np.sum(np.clip(over, 0.0, None) * pair, (-1, -2))
    (f, peak, s, tau), two, wt = _parts(p)
    one = (1.0 - f) * stats.norm.pdf(q, peak, s) + f * stats.expon.pdf(q, scale=tau)
    return (1.0 - x) * one + x * sum(wk * d.pdf(q) for wk, d in zip(wt, two, strict=True))


def _reference(e, charge, q, m, p=None):
    """log f(q | m), float64: the lattice model summed directly (no transform, no lattice top; the noise the
    discrete Gaussian to its float32 eps point, normalised there)."""
    model, v = e.hist.model, e.values
    p = {k: np.asarray(x, np.float64) for k, x in (p or v["charge"]).items()}
    dq, sig = model.charge_step, float(v["frontend"]["charge_noise"])
    k_lo = -rd.hits.charge_grid(model)[1]  # the lattice's reach below 0
    k_hi = int(np.ceil((max(q) + 10.0) / dq))  # 10 pe of folds that a negative charge brings down
    spe = _masses(charge, p, k_lo, k_hi, dq)
    n_max = int(m + 12 * np.sqrt(m) + 30 + 1.2 * max(q))  # past the photoelectrons a far charge takes
    lw, conv = np.full(k_hi - k_lo, -np.inf), spe.copy()  # log of the windows; the n-fold masses from k_lo
    with np.errstate(divide="ignore"):
        for n in range(1, n_max + 1):
            lw = np.logaddexp(lw, stats.poisson.logpmf(n - 1, m) + np.log(conv[: k_hi - k_lo]))
            conv = np.convolve(conv[: k_hi - k_lo], spe)[-k_lo:]  # the next fold, its first cell at k_lo again
        r = int(np.ceil(np.sqrt(2.0 * np.log(1.0 / np.finfo(np.float32).eps)) * sig / dq))  # to its eps32 point
        lk = -0.5 * (np.arange(-r, r + 1) * dq / sig) ** 2 if sig > 0.0 else np.zeros(1)  # noise 0: a point mass
        lk -= special.logsumexp(lk)
        pad = np.r_[np.full(r, -np.inf), lw, np.full(r, -np.inf)]
        noisy = special.logsumexp(np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1) + lk[::-1], -1)
        # recorded when the measured charge q is above 0 (every q here): the lattice point at 0 is read for q in (0, dq)
        j = np.floor(np.asarray(q) / dq).astype(int)
        fr = np.asarray(q) / dq - j
        two = np.stack([noisy[j - k_lo] + np.log(1 - fr), noisy[j + 1 - k_lo] + np.log(fr)])
        return special.logsumexp(two, 0) - np.log(dq)


def _logf(e, q, m):
    q = jnp.asarray(q, jnp.float32)
    return np.asarray(rd.hits._charge_logp(e, q, jnp.full(q.shape, m, jnp.float32)), np.float64)


def test_a_charge_above_the_grid_top_is_its_density_not_the_top_s():
    """v0.2.3 read a charge above the charge grid's top (here 60 pe) at the top: log f there was the top's,
    whatever q. It is now read on the lattice modulo its length, the window tilted to q."""
    e = _expected(TABLE)
    q = np.array([20.0, 61.0, 70.0, 100.0, 150.0])
    for m in (0.5, 3.0):
        np.testing.assert_allclose(_logf(e, q, m), _reference(e, TABLE, q, m), rtol=1e-4, atol=2e-3)


def test_the_charge_density_has_no_step_in_m():
    """v0.2.3 switched to one Gaussian at 1 + m = charge_max_pe / 2 (m = 15 here): log f stepped across it. Now one
    evaluation for every m: across m = 15 log f moves as the direct sum does."""
    e = _expected(TABLE)
    q = np.array([2.0, 10.0, 17.0, 25.0, 40.0])
    lo, hi = 15.0 - 1e-3, 15.0 + 1e-3
    got = _logf(e, q, hi) - _logf(e, q, lo)
    want = _reference(e, TABLE, q, hi) - _reference(e, TABLE, q, lo)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-3)


def test_the_charge_tail_falls():
    """Past the window's last maximum log f falls at every step (v0.2.3: the transform's round-off, then the grid's
    top, left it level or rising), and stays the direct sum's."""
    e = _expected(TABLE)
    for m in (0.01, 0.5, 3.0):
        q = np.linspace(1.5 * (1 + m) + 4.0, 120.0, 400)
        got = _logf(e, q, m)
        assert np.all(np.isfinite(got)) and np.all(np.diff(got) < 0.0), m
        np.testing.assert_allclose(got, _reference(e, TABLE, q, m), rtol=1e-4, atol=2e-3)


def test_the_charge_density_is_the_lattice_model_within_its_bound():
    """Over the windows' range and far into their tails, |log f - the direct sum| is within the per-hit bound
    ``_charge`` returns (aliasing, round-off), which is finite over each window's bulk (a worst case: Chernoff on
    the images, the FFT's norm bound); past a window of one's support and the noise's reach (m = 0) f is 0, as the
    direct sum's."""
    e = _expected(TABLE, charge_max_pe=128.0)  # a lattice of 256 pe: it holds the windows' bulk to m = 40
    q = np.r_[np.linspace(0.05, 5.0, 60), np.linspace(5.0, 150.0, 120)]
    for m in (0.0, 0.01, 0.5, 3.0, 15.0, 40.0):
        qj = jnp.asarray(q, jnp.float32)
        got, err = (np.asarray(a, np.float64) for a in rd.hits._charge_logp(e, qj, jnp.full(q.shape, m), True))
        want = _reference(e, TABLE, q, m)
        ok = np.isfinite(got)
        assert np.array_equal(ok, np.isfinite(want)), m
        assert np.all(np.abs(got - want)[ok] <= err[ok]), (m, np.max(np.abs(got - want)[ok] - err[ok]))
        m1, m2 = (float(x) for x in e.hist.model.charge.moments(e.values["charge"]))
        held = ok & (np.abs(q - (1 + m) * m1) <= 6.0 * np.sqrt((m2 - m1 * m1) + m * m2))  # the window's bulk
        assert np.all(np.isfinite(err[held])), m


def test_a_single_photoelectron_far_above_the_lattice_is_the_spe_s_density():
    """A window that holds one photoelectron (m = 0: a sensor without a window) reads the SPE's own masses at q,
    however far above the lattice (a form without bounded support; v0.2.3 read the grid's top)."""
    e = _expected(GAUSS_EXP)
    q = np.array([0.5, 1.0, 3.0, 61.0, 200.0])
    np.testing.assert_allclose(_logf(e, q, 0.0), _reference(e, GAUSS_EXP, q, 0.0), rtol=1e-5)


def test_a_gaussian_spe_without_its_exponential_part_keeps_its_far_density():
    """An SBND-like SPE: a narrow Gaussian (0.099 pe), fraction 0, no noise, on a 0.25 pe lattice, a window of one
    (m = 0). v0.2.3 and the lattice read smeared it (a linear read between 0.25 pe masses: an effective width of
    0.159 pe), and the masses were -inf above about 2.4 pe (the exponential part, of weight 0, set the scale the
    Gaussian underflowed against). With no noise the window of one is the SPE's own density at q: log f is the
    Gaussian's (float64) out to 30 widths, and its derivatives in sigma and in the fraction (at 0) the closed form's,
    d/dsigma = (z^2 - 1) / sigma and d/dw = e^(le - lg) - 1 (within float32's range)."""
    sigma, tau = 0.099, 1.0
    sbnd = dict(form="gauss_exp", sigma_pe=sigma, fraction=0.0, tau_pe=tau)
    e = _expected(sbnd, charge_step_pe=0.25, charge_max_pe=64.0, charge_noise_pe=0.0)
    q = np.array([0.5, 0.9, 1.0, 1.05, 1.3, 2.0, 3.0, 4.0])
    z = (q - 1.0) / sigma
    lg = stats.norm.logpdf(z) - np.log(sigma)
    got = _logf(e, q, 0.0)
    np.testing.assert_allclose(got, lg, rtol=2e-6, atol=2e-6)
    v = e.values
    want = {"sigma": (z * z - 1.0) / sigma, "fraction": np.exp(-q / tau - np.log(tau) - lg) - 1.0}
    for k in ("sigma", "fraction"):

        def f(val, k=k):
            ee = e.__class__(**{**e.__dict__, "values": dict(v, charge=dict(v["charge"], **{k: val}))})
            return rd.hits._charge_logp(ee, jnp.asarray(q, jnp.float32), jnp.zeros(len(q)))

        got = np.asarray(jax.jacfwd(f)(jnp.asarray(v["charge"][k], jnp.float32)), np.float64)
        rep = want[k] < np.finfo(np.float32).max / 2  # d/dw at 3 and 4 pe (e^178, e^359) is past float32's range
        np.testing.assert_allclose(got[rep], want[k][rep], rtol=1e-4, atol=1e-4, err_msg=k)
        assert np.all(got[~rep] >= np.finfo(np.float32).max / 2), k


def test_a_table_spe_without_noise_is_its_bin_density():
    """An ANNIE-like window of one: a table SPE, no noise, m = 0. The lattice read interpolated between bin masses
    (up to 0.66 nats off on ANNIE's table); log f is now the table's piecewise-constant density at q, and its
    derivative in a bin's value the closed form's (1 / pdf_k at q in bin k, less 1 / sum pdf)."""
    e = _expected(TABLE, charge_noise_pe=0.0)
    edges, pdf = np.asarray(TABLE["edges_pe"]), np.asarray(TABLE["pdf"], np.float64)
    q = np.array([-0.4, 0.1, 0.33, 0.77, 1.2, 2.0, 2.9])
    k = np.searchsorted(edges, q, side="right") - 1
    dens = pdf / pdf.sum() / np.diff(edges)
    want = np.where(q > 0.0, np.log(dens[k]), -np.inf)
    np.testing.assert_allclose(_logf(e, q, 0.0), want, rtol=2e-6, atol=2e-6)
    v = e.values

    def f(val):
        ee = e.__class__(**{**e.__dict__, "values": dict(v, charge=dict(v["charge"], pdf=val))})
        return rd.hits._charge_logp(ee, jnp.asarray(q[q > 0], jnp.float32), jnp.zeros(int((q > 0).sum())))

    got = np.asarray(jax.jacfwd(f)(jnp.asarray(v["charge"]["pdf"], jnp.float32)), np.float64)
    jac = -np.ones((int((q > 0).sum()), len(pdf))) / pdf.sum()
    jac[np.arange(len(jac)), k[q > 0]] += 1.0 / pdf[k[q > 0]]
    np.testing.assert_allclose(got, jac, rtol=1e-4, atol=1e-6)


def test_a_charge_table_the_lattice_does_not_hold_is_refused():
    """The windows of 2 or more photoelectrons are SPE masses on the lattice: a table past charge_max_pe would be cut
    there, and is refused at load."""
    with pytest.raises(SensorValuesError, match="charge_max_pe"):
        toys.model(charge=dict(TABLE, edges_pe=list(np.linspace(-0.5, 40.0, 15))))


def test_charge_density_gradients_match_the_direct_sum():
    """d log f / dm and d log f / d(the SPE's values) against central differences of the float64 direct sum, for a
    table and a Gaussian-plus-exponential SPE."""
    qs = np.array([0.4, 1.0, 2.5, 6.0, 14.0, 30.0])
    for charge in (TABLE, GAUSS_EXP):
        e = _expected(charge)
        v = e.values
        for m in (0.0, 0.5, 4.0):
            # m = 0: the table's support; a Gaussian-plus-exponential SPE is cut at the lattice's top in the windows
            # of 2 or more (docs/explanation/known-limits.md): its charges well below it
            q = qs[qs < 3.0] if m == 0.0 and charge["form"] == "table" else qs if charge is TABLE else qs[qs < 7.0]
            f = lambda mm: rd.hits._charge_logp(e, jnp.asarray(q, jnp.float32), mm * jnp.ones(len(q)))  # noqa: E731
            got = np.asarray(jax.jacfwd(f)(jnp.float32(m)), np.float64)
            h = 1e-4
            ref = lambda mm: _reference(e, charge, q, mm)  # noqa: E731
            want = ((ref(m + h) - ref(m - h)) / (2 * h) if m > 0.0  # m = 0: one-sided, second order
                    else (4 * ref(h) - 3 * ref(0.0) - ref(2 * h)) / (2 * h))  # fmt: skip
            np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-4)
            keys = ["pdf"] if charge["form"] == "table" else ["sigma", "fraction", "tau"]
            for k in keys:
                p0 = {kk: np.asarray(x, np.float64) for kk, x in v["charge"].items()}

                def g(val, k=k, m=m):
                    vv = dict(v, charge=dict(v["charge"], **{k: val}))
                    ee = e.__class__(**{**e.__dict__, "values": vv})
                    return rd.hits._charge_logp(ee, jnp.asarray(q, jnp.float32), jnp.full(len(q), m))

                got = np.asarray(jax.jacfwd(g)(jnp.asarray(v["charge"][k], jnp.float32)), np.float64)
                x0 = p0[k]
                d = np.zeros_like(x0).ravel()
                want = []
                for i in range(max(1, d.size)):
                    step = 1e-4 * max(1.0, abs(float(x0.ravel()[i])))
                    hi, lo = x0.copy().ravel(), x0.copy().ravel()
                    hi[i] += step
                    lo[i] -= step
                    up = _reference(e, charge, q, m, {**p0, k: hi.reshape(x0.shape)})
                    dn = _reference(e, charge, q, m, {**p0, k: lo.reshape(x0.shape)})
                    want.append((up - dn) / (2 * step))
                want = np.stack(want, -1).reshape(got.shape)
                np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-4, err_msg=f"{charge['form']} {k} m={m}")


def _with(e, **charge):
    """The expected hits ``e`` with the SPE's values changed."""
    v = e.values
    return e.__class__(**{**e.__dict__, "values": dict(v, charge=dict(v["charge"], **charge))})


def _fd(ref, x, h=1e-4):
    """A float64 derivative in x: central, or at x = 0 (the range's end) one-sided, second order."""
    if x > 0.0:
        return (ref(x + h) - ref(x - h)) / (2 * h)
    return (4 * ref(h) - 3 * ref(0.0) - ref(2 * h)) / (2 * h)


def test_cross_talk_is_one_or_two_spe_charges_on_the_lattice():
    """With cross-talk x a photoelectron counts as two with probability x: the SPE is (1 - x) S + x (S * S) (a
    table's S * S its lattice masses convolved, gauss_exp's in closed form). log f is the float64 direct sum's within
    its per-hit bound, for both forms (v0.2.3 has no cross-talk: the field is refused)."""
    for charge, top in ((dict(TABLE, crosstalk=CROSSTALK), 40.0), (dict(GAUSS_EXP, crosstalk=CROSSTALK), 7.0)):
        e = _expected(charge)
        q = np.linspace(0.05, top, 90)  # gauss_exp: below the lattice's cut (docs/explanation/known-limits.md)
        for m in (0.0, 0.5, 4.0):
            qj = jnp.asarray(q, jnp.float32)
            got, err = (np.asarray(a, np.float64) for a in rd.hits._charge_logp(e, qj, jnp.full(q.shape, m), True))
            want = _reference(e, charge, q, m)
            ok = np.isfinite(got)
            assert np.array_equal(ok, np.isfinite(want)), (charge["form"], m)
            over = np.max((np.abs(got - want) - err)[ok])
            assert np.all(np.abs(got - want)[ok] <= err[ok]), (charge["form"], m, over)
            assert np.max(np.abs(got - want)[ok]) < 1e-3, (charge["form"], m)


def test_cross_talk_without_noise_is_the_density_of_one_or_two_spe_charges():
    """No noise, a window of one: f is (1 - x) S(q) + x (S * S)(q) at q itself, against float64 closed forms (a
    table: the trapezoids of two uniform charges over the bin pairs; gauss_exp: scipy's normal, exponentially
    modified normal and Gamma(2))."""
    for charge, top in ((dict(TABLE, crosstalk=CROSSTALK), 6.0), (dict(GAUSS_EXP, crosstalk=CROSSTALK), 8.0)):
        e = _expected(charge, charge_noise_pe=0.0)
        q = np.linspace(0.02, top, 211)
        want = np.log(_density(charge, {k: np.asarray(x) for k, x in e.values["charge"].items()}, q))
        np.testing.assert_allclose(_logf(e, q, 0.0), want, rtol=1e-5, atol=1e-5, err_msg=charge["form"])


def test_cross_talk_derivative_matches_the_direct_sum():
    """d log f / dx, the cross-talk, against differences of the float64 direct sum (the lattice, m = 0, 0.5, 4) and
    of the closed-form density (no noise), at x = 0 (one-sided) and x > 0, for both forms."""
    q = np.array([0.4, 1.0, 1.9, 2.5, 4.0, 6.0])
    for charge in (TABLE, GAUSS_EXP):
        for x0 in (0.0, CROSSTALK):
            c = dict(charge, crosstalk=x0)
            e = _expected(c)
            for m in (0.0, 0.5, 4.0):
                f = lambda xx, m=m: rd.hits._charge_logp(_with(e, crosstalk=xx), jnp.asarray(q, jnp.float32),  # noqa: E731
                                                         jnp.full(len(q), m))  # fmt: skip
                got = np.asarray(jax.jacfwd(f)(jnp.float32(x0)), np.float64)
                p0 = {k: np.asarray(v, np.float64) for k, v in e.values["charge"].items()}
                want = _fd(lambda xx, m=m: _reference(e, c, q, m, {**p0, "crosstalk": xx}), x0)
                on = np.isfinite(want)  # x = 0, m = 0: past S's support f is 0 (lumen's derivative of log 0 is 0)
                assert np.all(np.isfinite(got)), (charge["form"], x0, m)
                np.testing.assert_allclose(
                    got[on], want[on], rtol=2e-3, atol=2e-4, err_msg=f"{charge['form']} {x0} {m}"
                )
            e0 = _expected(c, charge_noise_pe=0.0)
            p0 = {k: np.asarray(v, np.float64) for k, v in e0.values["charge"].items()}
            f = lambda xx: rd.hits._charge_logp(_with(e0, crosstalk=xx), jnp.asarray(q, jnp.float32),  # noqa: E731
                                                jnp.zeros(len(q)))  # fmt: skip
            got = np.asarray(jax.jacfwd(f)(jnp.float32(x0)), np.float64)
            one, two = (_density(c, {**p0, "crosstalk": xx}, q) for xx in (0.0, 1.0))
            f0 = (1 - x0) * one + x0 * two
            on = f0 > 0.0  # where f is 0 lumen's derivative of log 0 is 0
            assert np.all(np.isfinite(got)), (charge["form"], x0)
            np.testing.assert_allclose(got[on], ((two - one) / np.where(on, f0, 1.0))[on], rtol=1e-4, atol=1e-5)


def test_cross_talk_sampled_charge_and_moments():
    """A sampled photoelectron's charge with cross-talk x has mean (1 + x) m1 and mean square (1 + x) m2 + 2 x m1^2
    (m1, m2: S's), the moments the waveform readout uses."""
    rng = np.random.default_rng(7)
    n = 400_000
    for charge in (TABLE, GAUSS_EXP):
        model = toys.model(charge=dict(charge, crosstalk=CROSSTALK))
        v = {k[7:]: np.asarray(x, np.float64) for k, x in model.values.items() if k.startswith("charge/")}
        m1, m2 = (float(a) for a in model.charge.moments({**v, "crosstalk": 0.0}))
        mean, square = (float(a) for a in model.charge.moments(v))
        np.testing.assert_allclose([mean, square], [(1 + CROSSTALK) * m1, (1 + CROSSTALK) * m2 + 2 * CROSSTALK * m1**2],
                                   rtol=1e-6)  # fmt: skip
        draw = model.charge.sample(rng, v, n)
        se = np.sqrt((square - mean**2) / n)
        assert abs(draw.mean() - mean) < 5.0 * se, (charge["form"], draw.mean(), mean, se)
        assert abs(np.mean(draw**2) - square) < 5.0 * np.std(draw**2) / np.sqrt(n), charge["form"]


def test_no_cross_talk_is_the_spe_bit_for_bit():
    """A value set without ``crosstalk`` has it fixed at 0 (its range [0, 0]), and then the masses, the density and
    the moments, and their derivatives, are S's own bit for bit; the draws are S's own, with no extra random
    numbers; and the hit likelihood is that of a set giving cross-talk 0 (free in [0, 1]: S * S's support held)."""
    for charge in (TABLE, GAUSS_EXP):
        model = toys.model(charge=charge)
        assert model.values["charge/crosstalk"] == 0.0
        comp = model.charge
        p = {k[7:]: jnp.asarray(x, jnp.float32) for k, x in model.values.items() if k.startswith("charge/")}
        edges = (np.arange(-128, 1024) - 0.5) / 32
        q = jnp.linspace(-1.0, 12.0, 301)
        log_pmf = lambda pp, x, comp=comp: comp.mix(pp, *comp.log_pmf_parts(pp, x))  # noqa: E731
        log_pdf = lambda pp, x, comp=comp: comp.mix(pp, *comp.log_pdf_parts(pp, x))  # noqa: E731
        for k in (k for k in p if k != "crosstalk"):
            for new, old in ((log_pmf, comp._log_pmf), (log_pdf, comp._log_pdf)):
                x = edges if new is log_pmf else q
                at = lambda f, val, k=k, x=x: f({**p, k: val}, x)  # noqa: E731
                assert np.array_equal(at(new, p[k]), at(old, p[k]), equal_nan=True), (charge["form"], k)
                j_new, j_old = (jax.jacfwd(lambda val, f=f: at(f, val))(p[k]) for f in (new, old))
                assert np.array_equal(j_new, j_old, equal_nan=True), (charge["form"], k, "derivative")
        assert all(np.array_equal(a, b) for a, b in zip(comp.moments(p), comp._moments(p), strict=True))
        pn = {k: np.asarray(x, np.float64) for k, x in p.items()}
        r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
        assert np.array_equal(comp.sample(r1, pn, 1000), comp._sample(r2, pn, 1000))
        assert r1.random() == r2.random()
        assert model.range("charge/crosstalk") == (0.0, 0.0)
        e, e0 = _expected(charge), _expected(dict(charge, crosstalk=0.0))
        assert e0.hist.model.range("charge/crosstalk") == (0.0, 1.0)
        qh = jnp.asarray(np.linspace(0.05, 30.0, 200), jnp.float32)
        for m in (0.0, 0.5, 4.0):
            mm = jnp.full(qh.shape, m)
            same = np.array_equal(rd.hits._charge_logp(e, qh, mm), rd.hits._charge_logp(e0, qh, mm))
            assert same, (charge["form"], m)


def test_a_table_whose_cross_talk_reaches_below_the_lattice_s_negative_end_extends_it():
    """A table from -2.5 pe with cross-talk reaches -5 pe (two of its charges): the lattice reaches it below 0 (not
    refused, not folded to the top), and log f is the direct sum's within its bound."""
    charge = dict(TABLE, edges_pe=list(np.linspace(-2.5, 3.0, 15)), crosstalk=CROSSTALK)
    e = _expected(charge)
    assert rd.hits.charge_grid(e.hist.model)[1] * e.hist.model.charge_step >= 5.0
    q = np.linspace(0.05, 20.0, 60)
    for m in (0.0, 0.5, 4.0):
        qj = jnp.asarray(q, jnp.float32)
        got, err = (np.asarray(a, np.float64) for a in rd.hits._charge_logp(e, qj, jnp.full(q.shape, m), True))
        want = _reference(e, charge, q, m)
        ok = np.isfinite(got)
        assert np.array_equal(ok, np.isfinite(want)), m
        assert np.all(np.abs(got - want)[ok] <= err[ok]), m


POLY = dict(form="poly", coefficients=[-0.1, 0.9, 0.3], offset_pe=0.1, limit_pe=0.8)  # it jumps to 1 at its limit
KNOTS = dict(form="table", charge_pe=[0.0, 0.2, 0.5, 1.0], accept=[0.02, 0.1, 0.8, 0.98])
UNEVEN = dict(form="table", edges_pe=[-0.71, -0.2, 0.13, 0.5, 0.61, 1.4, 3.3], pdf=[0.3, 1, 2, 5, 4, 1],
              crosstalk=CROSSTALK)  # fmt: skip
SPES = dict(table=TABLE, uneven=UNEVEN, gauss_exp=dict(GAUSS_EXP, crosstalk=CROSSTALK),
            gauss=dict(form="gauss_exp", sigma_pe=0.418, fraction=0.0, tau_pe=1.0))  # fmt: skip


def _unrecorded_one(charge, p, threshold, noise):
    """Float64 P(one photoelectron is not recorded): scipy's densities by Gauss-Legendre between every break."""
    if charge["form"] == "table":
        t = np.asarray(charge["edges_pe"])
        cut = [t, np.add.outer(t, t).ravel()]
    else:
        _, mu, s, tau = _parts(p)[0]
        cut = [mu + s * np.arange(-9, 10), 2.0 * mu + 1.5 * s * np.arange(-9, 10), tau * np.r_[0, 1:60:2]]
    cut += [[0.0], noise * np.arange(-8, 9)]
    acc = lambda q: 1.0  # noqa: E731
    if threshold is not None and threshold["form"] == "table":
        knots = np.asarray(threshold["charge_pe"])
        acc = lambda q: np.interp(q, knots, threshold["accept"])  # noqa: E731
        cut.append(knots)
    elif threshold is not None:
        c, off, lim = np.asarray(threshold["coefficients"])[::-1], threshold["offset_pe"], threshold["limit_pe"]
        acc = lambda q: np.where(q + off < lim, np.clip(np.polyval(c, q + off), 0.0, 1.0), 1.0)  # noqa: E731
        cut += [[lim - off], np.roots(c).real - off, np.roots(c - np.r_[0, 0, 1.0]).real - off]
    e = np.unique(np.concatenate(cut))
    x, w = np.polynomial.legendre.leggauss(16)
    q = (e[:-1, None] + np.diff(e)[:, None] * 0.5 * (x + 1.0)).ravel()
    above = stats.norm.cdf(q / noise) if noise > 0.0 else q > 0.0
    return float(np.sum((np.diff(e)[:, None] * 0.5 * w).ravel() * _density(charge, p, q) * (1.0 - acc(q) * above)))


@pytest.mark.parametrize("noise", [0.0, 0.05])
@pytest.mark.parametrize("threshold", [None, KNOTS, POLY], ids=["none", "knots", "poly"])
@pytest.mark.parametrize("spe", list(SPES))
def test_one_photoelectron_is_recorded_with_its_exact_probability(spe, threshold, noise):
    """r_1 is the integral of the SPE's density times the acceptance and P(q + noise > 0), whatever the charge lattice's
    step (here 0.25 pe: v0.2.5 dropped the whole cell centred on q = 0, 1 % of a PMT's photoelectrons on SBND), and its
    derivatives are that integral's, in the threshold's limit too (a jump)."""
    charge = SPES[spe]
    fe = dict(toys.toy_set()["frontend"], charge_step_pe=0.25, charge_noise_pe=noise)
    m = toys.model(threshold=threshold, charge=charge, frontend=fe)
    p0 = {k: np.asarray(x, np.float32) for k, x in m.defaults("pmt", 1).items()}
    strip = lambda k: k.split("/")[-1]  # noqa: E731

    def want(p):
        c = {strip(k): np.asarray(x, np.float64) for k, x in p.items() if k.split("/")[-2] == "charge"}
        t = None if threshold is None else dict(threshold)
        if threshold is POLY:
            t.update(offset_pe=float(p["sensors/pmt/threshold/offset"]),
                     limit_pe=float(p["sensors/pmt/threshold/limit"]),
                     coefficients=np.asarray(p["sensors/pmt/threshold/coefficients"], np.float64))  # fmt: skip
        return _unrecorded_one(charge, c, t, float(p["sensors/pmt/frontend/charge_noise"]))

    f = lambda p: 1.0 - rd.hits._unrecorded_one(m, m.split(p, "pmt"))  # noqa: E731
    r, g = jax.jit(jax.value_and_grad(f))({k: jnp.asarray(x) for k, x in p0.items()})
    assert float(r) == pytest.approx(1.0 - want(p0), abs=3e-7)
    keys = ["sigma", "tau", "crosstalk", "pdf", "offset", "limit", "coefficients"] + ["charge_noise"] * (noise > 0.0)
    for k in (k for k in p0 if strip(k) in keys and p0[k].flat[0] != 0.0):  # a table's first entry
        h = 1e-3 * abs(float(p0[k].flat[0]))

        def at(s, k=k, h=h):
            x = p0[k].astype(np.float64)
            x.flat[0] += s * h
            return want({**p0, k: x})

        fd = -(8.0 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12.0 * h)
        assert float(np.asarray(g[k]).flat[0]) == pytest.approx(fd, rel=1e-4, abs=2e-5), k


def test_the_charge_density_s_total_is_the_recorded_probability():
    """The density of a recorded window's charge integrates over q > 0 to the probability that the window is recorded,
    to second order in the lattice's step: just above 0 it reads the lattice's point at 0 (v0.2.5 dropped it: the
    density fell to 0 there, a first-order loss, 5e-3 at 0.05 pe)."""
    off = {}
    for step in (0.05, 0.025):
        e = _expected(TABLE, charge_step_pe=step, charge_noise_pe=0.1)
        dq = e.hist.model.charge_step
        q = (np.arange(0, round(20.0 / dq)) + 0.5) * dq  # linear between lattice points: the midpoint rule is exact
        miss, scale = (np.asarray(x, np.float64) for x in rd.hits._unrecorded(e.hist.model, e.values))
        n = np.arange(1, 25)
        for m in (0.0, 0.7):
            want = 1.0 - np.sum(stats.poisson.pmf(n - 1, m) * (miss * np.exp(scale))[n - 1])
            off[step, m] = np.exp(_logf(e, q, m)).sum() * dq - want
            near = np.exp(_logf(e, [0.01 * dq, 0.99 * dq], m))
            assert near[0] == pytest.approx(near[1], rel=0.2)
    for m in (0.0, 0.7):
        assert abs(off[0.025, m]) < 1.5e-4
        assert off[0.05, m] / off[0.025, m] == pytest.approx(4.0, rel=0.1)


@pytest.mark.parametrize("spe", ["gauss", "uneven"])
def test_the_electronics_record_one_photoelectron_as_often_as_the_likelihood_says(spe):
    """``electronics`` on photoelectrons alone in their windows records a share r_1 of them."""
    fe = dict(toys.toy_set()["frontend"], charge_step_pe=0.25, charge_noise_pe=0.0, window_ns=0.0)
    m = toys.model(threshold=None, charge=SPES[spe], frontend=fe, time_walk=None)
    n = 1_000_000
    v = m.split({k: np.asarray(x) for k, x in m.defaults("pmt", 1).items()}, "pmt")
    ev = rd.electronics(m, v, np.arange(n), np.zeros(n), np.random.default_rng(1), n)  # one a sensor
    r = float(rd.hits.recorded(m, m.split(toys.params(m, 1), "pmt"))[0])
    assert abs(len(ev.hits.t) / n - r) < 4.0 * np.sqrt(r * (1.0 - r) / n)

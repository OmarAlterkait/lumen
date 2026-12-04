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


def _expected(charge, **frontend):
    fe = dict(toys.toy_set()["frontend"], **frontend)
    m = toys.model(threshold=None, charge=charge, frontend=fe)
    return rd.expected_hits(toys.hist(m, n=50, n_sensors=1, t0=30.0, spread=1.0), toys.params(m))


def _masses(charge, p, lo, hi, dq):
    """Float64 SPE masses on the cells k dq, k = lo .. hi - 1 (each from its own side of the peak)."""
    a = (np.arange(lo, hi) - 0.5) * dq
    b = a + dq
    if charge["form"] == "table":
        t, w = np.asarray(charge["edges_pe"]), np.asarray(p["pdf"], np.float64)
        w = w / w.sum() / np.diff(t)
        return np.sum(np.clip(np.minimum(b[:, None], t[1:]) - np.maximum(a[:, None], t[:-1]), 0.0, None) * w, -1)
    s, f, tau = (float(p[k]) for k in ("sigma", "fraction", "tau"))
    peak = (1.0 - f * tau) / (1.0 - f)
    za, zb = (a - peak) / s, (b - peak) / s
    g = np.where(za > 0.0, stats.norm.sf(za) - stats.norm.sf(zb), stats.norm.cdf(zb) - stats.norm.cdf(za))
    e = np.exp(-np.maximum(a, 0.0) / tau) * -np.expm1(-(np.maximum(b, 0.0) - np.maximum(a, 0.0)) / tau)
    return (1.0 - f) * g + f * e


def _reference(e, charge, q, m, p=None):
    """log f(q | m), float64: the lattice model summed directly (no transform, no lattice top; the noise the
    discrete Gaussian to its float32 eps point, normalised there)."""
    model, v = e.hist.model, e.values
    p = {k: np.asarray(x, np.float64) for k, x in (p or v["charge"]).items()}
    dq, sig = model.charge_step, float(v["frontend"]["charge_noise"])
    k_lo = -int(np.ceil(rd.hits.Q_NEGATIVE / dq))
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
        noisy[np.arange(k_lo, k_hi) <= 0] = -np.inf  # recorded when the measured charge is above 0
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

"""Hit-level readout: the expected hits of a sensor's integration windows and the likelihood of a measured hit list.

The electronics (``lumen.readout.events``): a sensor's photoelectrons form a Poisson process of intensity rho(t) (the
light's node masses through the time spread and transit offset, plus the dark rate over the gate). A window opens at a
photoelectron when none is open and integrates the photoelectrons in [t, t + W] (W the front end's ``window``, 0: each
photoelectron its own window); the threshold accepts it with probability A(Q); the measured charge is Q + noise,
recorded when positive, times ``charge_scale``; the hit time is the window's first photoelectron plus the time walk at
the measured charge.

The likelihood of a sensor's hits (t_k, q_k), k = 1..K in time order, with tau_k = t_k - walk shift(q_k):

    L = prod_k [ rho~(tau_k)  f(q_k | m_k)  exp(-Lambda_r(e_{k-1}, tau_k)) ]  exp(-Lambda_r(e_K, g1))

- rho~ the intensity (photoelectrons per ns: the node masses through the time spread's density, widened by the walk's
  spread at q_k, plus the dark rate);
- m_k = Lambda(tau_k, tau_k + W), the expected other photoelectrons in the window: the window holds 1 + Poisson(m_k)
  photoelectrons, so its measured charge has the density f(q | m) of that compound sum (SPE charges, the threshold,
  the noise, q > 0), whose total r(m) is the probability the window is recorded;
- e_k = tau_k + W the end of window k (e_0 = g0, the gate's start; g1 its end); between windows no recorded window
  opens: Lambda_r(a, b) = int_a^b rho(t) r(m(t)) dt, the recorded windows' opening intensity.

It is exact when every window is recorded (r = 1) and when W = 0 (a window not recorded holds no time); otherwise an
unrecorded window's W is taken as free time (its blocking is neglected: a window below threshold followed within W by
more light). A sensor with no hit has exp(-Lambda_r(g0, g1)). Lambda is exact (node masses through the time spread's
CDF); r(m(t)) is averaged over each interval on the time nodes, so Lambda_r is exact wherever r is constant.

Charge: f(q | m) on the static charge lattice (``charge_grid``: the SPE's masses on its cells, the threshold, the noise
as a discrete Gaussian, a linear read between lattice points), evaluated at each hit's q only. The window of one
photoelectron is the SPE's masses read directly; the windows of 2 or more are one transform per hit, exponentially
tilted to the saddle point at q (an identity for every tilt: exact in m and the SPE values), read at q mod L, the
lattice's length. No grid top and no switch: a charge or an m whose tilted window is wider than the lattice holds
shows in ``hits_charge_error``'s bound.

The light of each sensor (and of each hit) is its own: both run per block of sensors, and of hits
(``detection.rows_map``), so no step holds the whole group's node-by-node intermediates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lumen.readout.detection import (
    CELL_BYTES,
    expected_pe,
    histograms,
    masses,
    masses_row_bytes,
    rows_map,
    spread,
    values,
)
from lumen.readout.grid import check_sensors
from lumen.rules.choices import M_GRID_POINTS, Q_NEGATIVE
from lumen.units import S_PER_NS, TWO_PI

FLOOR = 1e-30  # a float32 log(0) guard: inert wherever the dark rate (or the light) is above 0
# float32 arrays of the time nodes one sensor's (one hit's) light holds: the recorded share's cumulative sums and the
# windows' light through the spread's CDF and survival function (``_record_share``, ``_lambda_r``, ``_mass``)
SENSOR_ARRAYS = 32
HIT_ARRAYS = 96
CHARGE_ARRAYS = 16  # float32 arrays of the charge lattice one hit's charge density holds (its transform, read, bound)


# ------------------------------------------------------------------------------------------------ the hit list
@dataclass(frozen=True)
class Hits:
    """Measured hits, sorted by sensor then time: ``sensor``, ``t`` (ns) and ``q`` (measured units) (K,) each; per
    hit ``prev`` (its sensor's previous hit, -1 for the first) and ``last`` (it is its sensor's last); ``hit`` (S,)
    whether each sensor has a hit."""  # noqa: D205, D209

    sensor: Any
    t: Any
    q: Any
    prev: Any
    last: Any
    hit: Any

    @classmethod
    def from_list(cls, sensor, t, q, n_sensors: int) -> Hits:
        """Return the hits of a hit list (sensor ids, times in ns, charges), every hit kept."""
        sensor, t, q = (np.asarray(a) for a in (sensor, t, q))
        check_sensors(sensor, n_sensors, "Hits.from_list")
        order = np.lexsort((t, sensor))
        s, tt, qq = sensor[order].astype(np.int32), t[order].astype(np.float32), q[order].astype(np.float32)
        same = np.r_[False, s[1:] == s[:-1]]
        prev = np.where(same, np.arange(len(s)) - 1, -1).astype(np.int32)
        last = np.r_[s[1:] != s[:-1], True] if len(s) else np.zeros(0, bool)
        hit = np.zeros(n_sensors, bool)
        hit[s] = True
        return cls(*(jnp.asarray(a) for a in (s, tt, qq, prev, last, hit)))


@dataclass(frozen=True)
class ExpectedHits:
    """Per sensor: ``pe``, ``mu`` (every photoelectron of the light, whatever its time, plus the dark ones over the
    gate) and ``p_hit`` (the probability of at
    least one recorded hit); ``recorded`` (J,), the
    probability a window of j = 1..J photoelectrons is recorded; and what the likelihood needs (node masses, overflow
    cells, the values, the histograms).
    """  # noqa: D205

    pe: Any
    mu: Any
    p_hit: Any
    recorded: Any
    nodes: Any
    late: Any
    early: Any
    values: Any
    hist: Any


jax.tree_util.register_dataclass(Hits, data_fields=["sensor", "t", "q", "prev", "last", "hit"], meta_fields=[])
_EXPECTED = ["pe", "mu", "p_hit", "recorded", "nodes", "late", "early", "values", "hist"]
jax.tree_util.register_dataclass(ExpectedHits, data_fields=_EXPECTED, meta_fields=[])


def charge_grid(model):
    """Return (N, n_neg, q (N,)): the static charge grid in pe, in linear order (n_neg bins below 0)."""
    lo = model.charge_support()[0]  # below 0: Q_NEGATIVE, or the SPE's own reach where it is further (a table's)
    neg = max(Q_NEGATIVE, -lo) if np.isfinite(lo) else Q_NEGATIVE
    n_neg = int(math.ceil(neg / model.charge_step))
    n = 1 << int(math.ceil(math.log2((model.charge_max + neg) / model.charge_step)))
    return n, n_neg, (np.arange(n) - n_neg) * model.charge_step


def _spe(model, v):
    """Return the SPE charge masses on the grid, q = 0 at index 0 (circular), and the grid's (n, n_neg, q)."""
    n, n_neg, q = charge_grid(model)
    dq = model.charge_step
    edges = np.r_[q - 0.5 * dq, q[-1] + 0.5 * dq]
    return jnp.roll(model.charge.pmf(v["charge"], edges), -n_neg), (n, n_neg, q)


def window_charge(model, v, m):
    """Return (charge masses (Q, N) on ``charge_grid``, linear order) of windows of 1 + Poisson(m) photoelectrons (Q,),
    before the threshold and noise."""  # noqa: D205, D209
    spe, (n, n_neg, _) = _spe(model, v)
    phi1 = jnp.fft.rfft(spe)
    phi = phi1[None, :] * jnp.exp(jnp.asarray(m)[:, None] * (phi1[None, :] - 1.0))
    return jnp.roll(jnp.fft.irfft(phi, n), n_neg, -1)


def _digitise(model, v, phi, grid):
    """Return the recorded windows' measured-charge masses (..., N) (linear order) of charge transforms ``phi``."""
    n, n_neg, q = grid
    qpdf = jnp.roll(jnp.fft.irfft(phi, n), n_neg, -1)
    acc = model.threshold.accept(v["threshold"], jnp.asarray(q, jnp.float32)) if model.threshold is not None else 1.0
    w = TWO_PI * jnp.fft.rfftfreq(n, model.charge_step)
    noisy = jnp.fft.irfft(jnp.fft.rfft(jnp.roll(qpdf * acc, -n_neg, -1)) * jnp.exp(-0.5 * (v["frontend"][
        "charge_noise"] * w) ** 2), n)  # fmt: skip
    return jnp.roll(noisy, n_neg, -1) * jnp.asarray(q > 0.0, jnp.float32)


def recorded(model, v):
    """Return (J,) the probability that a window of j = 1..J photoelectrons is recorded (J the grid's range in pe)."""
    spe, grid = _spe(model, v)
    phi1 = jnp.fft.rfft(spe)
    j = jnp.arange(1, int(model.charge_max) + 1, dtype=jnp.float32)
    return _digitise(model, v, phi1[None, :] ** j[:, None], grid).sum(-1)


def record_probability(rec, m):
    """Return r(m): the probability that a window of 1 + Poisson(m) photoelectrons is recorded (``recorded`` rec)."""
    J = rec.shape[-1]
    n = jnp.arange(J, dtype=jnp.float32)
    m = jnp.asarray(m)[..., None]
    logp = n * jnp.log(jnp.maximum(m, FLOOR)) - m - jax.lax.lgamma(n + 1.0)
    p = jnp.where(n == 0, jnp.exp(-m), jnp.exp(logp))
    return jnp.sum(p * rec, -1) + jnp.maximum(1.0 - p.sum(-1), 0.0) * rec[-1]


# ------------------------------------------------------------------------------------------------ the charge density
EPS32 = float(np.finfo(np.float32).eps)
# a Gaussian falls to eps32 of its peak at this many widths: sqrt(2 ln(1/eps32)) (derived, not chosen)
Z_EPS = math.sqrt(2.0 * math.log(1.0 / EPS32))
# half of float32's exponent range: the tilt is kept to e^(theta x) within it over the read points
EXP_HALF = 0.5 * math.log(float(np.finfo(np.float32).max))
_F32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class _Lattice:
    """The static charge lattice of a group's model (``charge_grid``), in circular order: index i is the charge
    i step (mod L = N step); the SPE's support (the cells its masses can reach), the noise's reach in cells (from the
    value set's ``frontend/charge_noise``: the kernel's eps32 point), the tilt's bound, the saddle's bisection steps
    (theta to 1/L), and whether the SPE's support is bounded (a table, which the lattice holds: ``value_sets``)."""  # noqa: D205, D209

    n: int
    step: float
    x: Any
    sup: Any
    reach: int
    theta_max: float
    steps: int
    bounded: bool


def _lattice(model) -> _Lattice:
    n, n_neg, _ = charge_grid(model)
    dq = model.charge_step
    i = np.arange(n)
    x = np.where(i < n - n_neg, i, i - n) * dq
    lo, hi = model.charge_support()
    sup = np.nonzero((x + 0.5 * dq > lo) & (x - 0.5 * dq < hi))[0]
    reach = int(math.ceil(Z_EPS * float(model.values.get("frontend/charge_noise", 0.0)) / dq))
    theta_max = EXP_HALF / ((reach + 1) * dq)
    steps = int(math.ceil(math.log2(2.0 * theta_max * n * dq))) + 1
    return _Lattice(n, dq, x, sup, reach, theta_max, steps, bool(np.isfinite(hi)))


def _log_spe(model, v, lat: _Lattice):
    """Return the SPE's log masses on the lattice's cells (circular order), each mass formed directly, and its parts
    (S's, S * S's: the cross-talk's)."""  # noqa: D205, D209
    n, n_neg, q = charge_grid(model)
    edges = np.r_[q - 0.5 * lat.step, q[-1] + 0.5 * lat.step]
    one, two = (jnp.roll(a, -n_neg) for a in model.charge.log_pmf_parts(v["charge"], edges))
    return model.charge.mix(v["charge"], one, two), (one, two)


def _zero_mass_slope(lmix, e1, e2, x):
    """Return 0, with the derivative in the cross-talk x of a mass that is 0 at this x: (e2 - e1), the parts' masses
    (S's, S * S's) in the same scale, where the mixture's log ``lmix`` is -inf (past S's support at x = 0), whose
    log carries none (float32's largest where past it); elsewhere the log carries it."""  # noqa: D205, D209
    d = jnp.clip(jnp.where(jnp.isfinite(lmix), 0.0, e2 - e1), -_F32_MAX, _F32_MAX)
    return (x - jax.lax.stop_gradient(x)) * d


def _log_expm1(lam):
    """log(e^lam - 1) for lam >= 0 (-inf at 0), without overflow."""
    big = lam > 1.0
    return jnp.where(big, lam + jnp.log1p(-jnp.exp(-jnp.where(big, lam, 1.0))),
                     jnp.log(jnp.expm1(jnp.where(big, 1.0, lam))))  # fmt: skip


def _expm1c(z):
    """e^z - 1 of a complex z, without cancellation."""
    x, y = jnp.real(z), jnp.imag(z)
    return (jnp.expm1(x) * jnp.cos(y) - 2.0 * jnp.sin(0.5 * y) ** 2) + 1j * jnp.exp(x) * jnp.sin(y)


def _cgf(lp, x, theta, m):
    """Return (K(theta), K'(theta)) per window: K = log sum_x R(x) e^(theta x), R the windows of 2 or more
    photoelectrons (R's transform: M e^-m (e^(m M) - 1), M the SPE's moment generating function)."""  # noqa: D205, D209
    a = lp[None, :] + theta[:, None] * x[None, :]
    log_mgf = jax.scipy.special.logsumexp(a, -1)
    mean = jnp.sum(jnp.exp(a - log_mgf[:, None]) * x[None, :], -1)
    lam = m * jnp.exp(log_mgf)
    # d/dtheta log(e^lam - 1) = lam' e^lam / (e^lam - 1), lam' = lam * mean
    share = jnp.where(lam > EPS32, lam / -jnp.expm1(-jnp.maximum(lam, EPS32)), 1.0)
    return log_mgf - m + _log_expm1(lam), mean * (1.0 + share)


def _saddle(lp, x, y, m, lo, hi, steps: int):  # noqa: PLR0913
    """Return theta in [lo, hi] with K'(theta) = y (bisection: K is convex)."""

    def body(_, ab):
        a, b = ab
        c = 0.5 * (a + b)
        below = _cgf(lp, x, c, m)[1] < y
        return jnp.where(below, c, a), jnp.where(below, b, c)

    a, b = jax.lax.fori_loop(0, steps, body, (lo, hi))
    return 0.5 * (a + b)


def _tilt_range(lp, x, lat: _Lattice):
    """Return the tilts (lo, hi) that keep the SPE's moment generating function M within half of float32's exponent
    range (log M <= EXP_HALF, an interval about 0: log M is convex and 0 at 0), within the read's bound theta_max."""  # noqa: D205, D209

    def edge(sgn):
        def body(_, ab):
            a, b = ab  # a: inside, b: outside or the bound
            c = 0.5 * (a + b)
            inside = jax.scipy.special.logsumexp(lp + c * x) <= EXP_HALF
            return jnp.where(inside, c, a), jnp.where(inside, b, c)

        return jax.lax.fori_loop(0, lat.steps, body, (jnp.float32(0.0), jnp.float32(sgn * lat.theta_max)))[0]

    return edge(-1.0), edge(1.0)


def _tilted(lp, x, theta, m, n: int, parts=None):
    """Return the windows of 2 or more photoelectrons tilted by theta, per window: log M (the SPE's moment generating
    function at theta), the tilted SPE w, the rate lambda, R's tilted normalised masses r (folded modulo L) and
    e^lambda - 1 = e^c em1."""  # noqa: D205, D209
    sg = jax.lax.stop_gradient
    # the tilted SPE w = p e^(theta x) / M, the rate lambda = m M; R's tilted transform psi (e^(lambda psi) - 1) /
    # (e^lambda - 1): two equal forms, one for lambda <= 1 (no cancellation), one above (no overflow)
    a = lp[None, :] + theta[:, None] * x[None, :]
    log_mgf = jax.scipy.special.logsumexp(a, -1)
    if parts is not None:  # the cells of mass 0 at this cross-talk: their derivative in it, in M and in w
        (one, two), xt = parts
        e1, e2 = (sg(jnp.exp(b[None, :] + theta[:, None] * x[None, :] - log_mgf[:, None])) for b in (one, two))
        log_mgf = log_mgf + jnp.sum(_zero_mass_slope(a, e1, e2, xt), -1)
    w = jnp.exp(a - log_mgf[:, None])
    if parts is not None:
        w = w + _zero_mass_slope(a, e1, e2, xt)
    psi = jnp.fft.rfft(w, n)
    lam = m * jnp.exp(jnp.where(m > 0.0, log_mgf, sg(log_mgf)))  # at m = 0 lambda (0) does not depend on M
    small = (lam <= 1.0)[:, None]
    l1 = jnp.where(small, lam[:, None], 1.0)
    l2 = jnp.where(small, 1.0, lam[:, None])
    ratio = jnp.where(small, jnp.exp(-l1) * _expm1c(l1 * psi) / -jnp.expm1(-jnp.where(l1 > 0.0, l1, 1.0)),
                      (jnp.exp(l2 * (psi - 1.0)) - jnp.exp(-l2)) / -jnp.expm1(-l2))  # fmt: skip
    ratio = jnp.where(small & (l1 == 0.0), psi, ratio)  # the lambda -> 0 limit (m = 0: R is 0 through e^lambda - 1)
    r = jnp.fft.irfft(psi * ratio, n)  # R's tilted, normalised masses, folded modulo L
    # e^lambda - 1 = e^c em1, c = lambda above 1 (outside the derivative), so that em1 <= 1
    big = lam > 1.0
    c = sg(jnp.where(big, lam, 0.0))
    em1 = jnp.where(big, jnp.exp(lam - c) - jnp.exp(-c), jnp.expm1(jnp.where(big, 0.0, lam)))
    return log_mgf, w, lam, r, c, em1


def _read_terms(l_one, l_two, rd, em1, lk_b, idx, l_q):  # noqa: PLR0913
    """Return the read's scale and its terms per window, read point and kernel point (scaled by e^-top): the window
    of one, e^(l_one) times the kernel, or (no noise) e^(l_q) at q itself; the windows of 2 or more, e^(l_two) em1 r
    times the kernel, R's weight in the exponent (no term overflows against another; at m = 0, em1 = 0, R is 0 but
    not its derivative in m)."""  # noqa: D205, D209
    sg = jax.lax.stop_gradient
    wr = em1[:, None] * rd  # R's weight in the read (0 at m = 0), in the exponent: no term overflows against another
    ok = wr > 0.0
    l_r = jnp.where(ok, l_two + jnp.log(jnp.where(ok, wr, 1.0)), -jnp.inf)
    cand = jnp.maximum(sg(l_one), sg(l_r))
    cand = cand[:, idx] + lk_b[None]
    top = jnp.maximum(jnp.max(jnp.where(jnp.isfinite(cand), cand, -jnp.inf), (-2, -1)), sg(l_q))
    top = jnp.where(jnp.isfinite(top), top, 0.0)
    t1 = jnp.exp(jnp.where(jnp.isfinite(l_one), l_one, -jnp.inf)[:, idx] + lk_b[None] - top[:, None, None])
    t2 = jnp.exp(l_r[:, idx] + lk_b[None] - top[:, None, None])
    # at m = 0 (em1 = 0) R is 0 but not its derivative in m: em1' e^(l_two) rd, where that is within float32's range
    g = jnp.exp(jnp.where(rd > 0.0, l_two + jnp.log(jnp.where(rd > 0.0, rd, 1.0)), -jnp.inf)[:, idx] + lk_b[None]
                - top[:, None, None])  # fmt: skip
    d_em1 = (em1 - sg(em1))[:, None, None]
    t2 = jnp.where((em1 > 0.0)[:, None, None], t2, jnp.where(jnp.isfinite(g), d_em1 * sg(g), 0.0))
    return top, t1, t2, jnp.exp(l_q - top)


def _window_of_one(model, v, lat: _Lattice, q, m, xd, ci, lp, parts, accept):  # noqa: PLR0913
    """Return the window of one photoelectron: its log masses at the read points and their parts (S's, S * S's), and
    with no noise its log density at q and parts (-inf otherwise)."""  # noqa: D205, D209
    x, n, dq = jnp.asarray(lat.x, jnp.float32), lat.n, lat.step
    if lat.reach == 0:  # no noise (its convolution the identity): the window of one is the SPE's density at q itself
        lp1 = jnp.full(xd.shape, -jnp.inf, jnp.float32)
        p1 = (lp1, lp1)
        a_q = accept(q)
        rec = (q > 0.0) & (a_q > 0.0)  # recorded when positive
        rest = lambda lq: jnp.where(rec, lq + math.log(dq) - m + jnp.log(jnp.where(rec, a_q, 1.0)), -jnp.inf)  # noqa: E731
        pq = model.charge.log_pdf_parts(v["charge"], q)
        l_q, pq = rest(model.charge.mix(v["charge"], *pq)), tuple(rest(b) for b in pq)
    elif lat.bounded:  # the window of one: the SPE's masses at the read points (a table's lie on the lattice)
        on = (xd > x.min() - 0.5 * dq) & (xd < x.min() + (n - 0.5) * dq)
        lp1, l_q = jnp.where(on, lp[ci], -jnp.inf), jnp.full(q.shape, -jnp.inf, jnp.float32)
        p1, pq = tuple(jnp.where(on, b[ci], -jnp.inf) for b in parts), (l_q, l_q)
    else:
        p1 = model.charge.log_pmf_parts(v["charge"], jnp.concatenate([xd, xd[:, -1:] + dq], -1) - 0.5 * dq)
        lp1 = model.charge.mix(v["charge"], *p1)
        l_q = jnp.full(q.shape, -jnp.inf, jnp.float32)
        pq = (l_q, l_q)
    return lp1, p1, l_q, pq


def _charge(model, v, q, m, with_bound: bool = False):
    """Return log f(q | m) per window (and, with_bound, a bound on its error in nats): the density (pe) of a recorded
    window of 1 + Poisson(m) photoelectrons at measured charge q (pe) (the module docstring, "Charge").

    f(q) is v0.2's lattice model: masses on the charge lattice through the threshold, the noise and a linear read
    between lattice points. Windows of 2 or more photoelectrons are one transform per window, exponentially tilted
    (e^(theta x), theta the saddle point at q, outside the derivative: the identity holds for every theta), so that
    q sits at the tilted window's centre, where float32 keeps its relative precision; it is read at q mod L. The
    window of one photoelectron is the SPE's masses read directly, or with no noise (a reach of 0) the SPE's own
    density at q (the noise's convolution is then the identity: no lattice is needed). Only the lattice points
    within the noise's reach of q are read."""  # noqa: D205, D209
    lat = _lattice(model)
    sg = jax.lax.stop_gradient
    n, dq = lat.n, lat.step
    x = jnp.asarray(lat.x, jnp.float32)
    lp, parts = _log_spe(model, v, lat)
    xt = v["charge"]["crosstalk"]
    xs, lps = x[lat.sup], lp[lat.sup]
    t_lo, t_hi = (jnp.full(q.shape, t, jnp.float32) for t in _tilt_range(sg(lps), xs, lat))
    theta = sg(_saddle(sg(lps), xs, q, sg(m), t_lo, t_hi, lat.steps))
    # a bounded SPE (a table) has cells of mass 0, past its support at cross-talk 0: their derivative in it
    log_mgf, w, lam, r, c, em1 = _tilted(lp, x, theta, m, n, (parts, xt) if lat.bounded else None)
    # the read: lattice points j - reach .. j + 1 + reach around the linear read's two points j, j + 1
    j = jnp.floor(q / dq).astype(jnp.int32)
    d = jnp.arange(-lat.reach, lat.reach + 2)
    xd = (j[:, None] + d[None, :]).astype(jnp.float32) * dq
    ci = jnp.mod(j[:, None] + d[None, :], n)
    rd = jnp.take_along_axis(r, ci, -1)
    accept = (lambda y: model.threshold.accept(v["threshold"], y)) if model.threshold is not None else jnp.ones_like
    lp1, p1, l_q, pq = _window_of_one(model, v, lat, q, m, xd, ci, lp, parts, accept)
    acc = accept(xd)
    # the noise on the lattice: the discrete Gaussian over its reach, normalised there (a point mass at noise 0)
    sig = v["frontend"]["charge_noise"]
    on_s = sig > 0.0
    dk = jnp.arange(-lat.reach, lat.reach + 1, dtype=jnp.float32) * dq
    gk = jnp.where(on_s, -0.5 * (dk / jnp.where(on_s, sig, 1.0)) ** 2, jnp.where(dk == 0.0, 0.0, -jnp.inf))
    lk = gk - jax.scipy.special.logsumexp(gk)
    # the measured charge's lattice point b (j, j + 1) takes the true charge's points b - reach .. b + reach
    fr = (q / dq - j)[:, None]
    wb = jnp.concatenate([1.0 - fr, fr], -1) * (xd[:, lat.reach : lat.reach + 2] > 0.0)  # recorded when positive
    k2 = 2 * lat.reach + 1
    idx = np.arange(2)[:, None] + np.arange(k2)[None, :]  # (2, k2) columns of the read points
    lk_b = jnp.broadcast_to(lk[::-1], (2, k2))  # point b + t - reach is reached with the kernel at -(t - reach)
    # log terms: window 1, e^-m p1; windows of 2 or more, M e^-m e^c em1 e^(-theta x) r
    l_one = lp1 - m[:, None]
    l_two = log_mgf[:, None] - m[:, None] - theta[:, None] * xd + c[:, None]
    top, t1, t2, t_q = _read_terms(l_one, l_two, rd, em1, lk_b, idx, l_q)
    if lat.bounded:  # a read point or q where the table's mass is 0 at this cross-talk: its derivative in it
        sc = lambda b: jax.lax.stop_gradient(jnp.exp((b - m[:, None])[:, idx] + lk_b[None] - top[:, None, None]))  # noqa: E731
        t1 = t1 + _zero_mass_slope(l_one[:, idx], *(sc(b) for b in p1), xt)
        t_q = t_q + _zero_mass_slope(l_q, *(jax.lax.stop_gradient(jnp.exp(b - top)) for b in pq), xt)
    val = jnp.sum((t1 + t2) * acc[:, idx], -1)  # (Q, 2): the noisy density's two lattice points
    tot = jnp.sum(val * wb, -1) + t_q
    out = top + jnp.log(jnp.where(tot > 0.0, tot, 1.0)) + jnp.where(tot > 0.0, 0.0, -jnp.inf) - math.log(dq)
    if not with_bound:
        return out
    # float32's rounding of each term: its exponent's parts (|l| + |kernel| + |top|) and the factors after it
    mag = (
        jnp.where(jnp.isfinite(l_one), jnp.abs(l_one), 0.0)[:, idx] * t1
        + (jnp.abs(l_two[:, idx]) + 2.0) * t2
        + (jnp.abs(lk_b)[None] + jnp.abs(top)[:, None, None]) * (t1 + t2)
    )
    mag = (
        jnp.sum(jnp.sum(mag * acc[:, idx], -1) * wb, -1) + jnp.where(t_q > 0.0, jnp.abs(l_q) + jnp.abs(top), 0.0) * t_q
    )
    return out, _bound(
        lat, lps, xs, theta, (t_lo, t_hi), m, q, r, w, lam, em1, l_two, lk_b, idx, acc, wb, top, tot, mag, out
    )


def _bound(lat, lps, xs, theta, tilts, m, q, r, w, lam, em1, l_two, lk_b, idx, acc, wb, top, tot, mag, out):  # noqa: PLR0913
    """Return per window a bound on |log f error| (nats): R's other images x +- kL (Chernoff on the tilted window,
    every k, both sides), the transforms' float32 round-off (eps32 log2 N ((1 + lambda) |w|_2 + |r|_2), the standard
    FFT bound, the forward transform's error carried through d(transform)/d(psi) <= 1 + lambda), the read's float32
    rounding (each term's exponent and factors, the sum of the 2 reach + 2 terms, the log) and float32's resolution
    of log f."""  # noqa: D205, D209
    L = lat.n * lat.step
    k0, _ = _cgf(lps, xs, theta, m)
    alias = 0.0
    for sgn in (1.0, -1.0):
        y = q + sgn * (L - (2 * lat.reach + 2) * lat.step)  # the nearest image of the farthest read point
        t1 = _saddle(lps, xs, y, m, *tilts, lat.steps)  # Chernoff holds at every t: the tilt's own range
        k1, _ = _cgf(lps, xs, t1, m)
        t = t1 - theta
        lb = k1 - k0 - t * y - jnp.log(-jnp.expm1(-jnp.maximum(jnp.abs(t), EPS32) * L))
        alias = alias + jnp.where(t * sgn > 0.0, jnp.exp(jnp.minimum(lb, 0.0)), 1.0)
    rnd = EPS32 * math.log2(lat.n) * ((1.0 + lam) * jnp.sqrt(jnp.sum(w * w, -1)) + jnp.sqrt(jnp.sum(r * r, -1)))
    # |delta f| <= (alias + rnd) sum over the read of R's untilting factor times the kernel, threshold and read weight
    alias = jnp.where(jnp.isfinite(alias), alias, 1.0)
    on = em1 > 0.0  # R's share (0 at m = 0), its weight in the exponent
    lw = l_two[:, idx] + lk_b[None] - top[:, None, None] + jnp.log(jnp.where(on, em1, 1.0))[:, None, None]
    dr = jnp.where(on, jnp.sum(jnp.sum(jnp.exp(lw) * acc[:, idx], -1) * wb, -1), 0.0) * (alias + rnd)
    rel = dr / jnp.where(tot > 0.0, tot, 1.0)
    err = jnp.where(rel < 1.0, -jnp.log1p(-jnp.minimum(rel, 1.0 - EPS32)), jnp.inf)
    # f = 0 is exact where only the window of one reaches (m = 0: past its support and the noise's reach)
    err = jnp.where(tot > 0.0, err, jnp.where(em1 > 0.0, jnp.inf, 0.0))
    read = mag / jnp.where(tot > 0.0, tot, 1.0) + 2 * (lat.reach + 2)  # the 2 reach + 2 terms, the 2 weights
    return err + EPS32 * (read + jnp.where(jnp.isfinite(out), jnp.abs(out), 0.0))


# ------------------------------------------------------------------------------------------------ the light
# windows' expected extra photoelectrons where r(m) is tabulated (its resolution: lumen.rules.choices)
M_GRID = np.r_[0.0, np.geomspace(1e-4, 1e4, M_GRID_POINTS)]


def _mass(Hm, tt, T0, a, b, cdf, sf):  # noqa: N803, PLR0913
    """Return the light of rows Hm (Q, M) at times tt (Q, M) in [a, b] (Q,) after the delay of CDF / SF: a
    difference of CDFs, or of survival functions right of the median (no cancellation)."""  # noqa: D205, D209
    lo = a[:, None] - tt - T0[:, None]
    hi = b[:, None] - tt - T0[:, None]
    Fa, Fb = cdf(lo), cdf(hi)
    m = jnp.where(Fa < 0.5, Fb - Fa, sf(lo) - sf(hi))
    return jnp.sum(Hm * jnp.where(b[:, None] > a[:, None], m, 0.0), -1)


def _rows(e: ExpectedHits, rows):
    """Return the node masses and their times (Q, M) of sensors ``rows``, the overflow cells at their mean times."""
    g, H = e.hist.grid, e.nodes
    tn = jnp.broadcast_to(g.t0 + g.dt * jnp.arange(H.shape[-1]), (len(rows), H.shape[-1]))
    masses, times = [H[rows]], [tn]
    for cell in (e.late, e.early):
        q, qt = cell[rows, 0], cell[rows, 1]
        masses.append(q[:, None])
        times.append((qt / jnp.where(q != 0.0, q, 1.0))[:, None])
    return jnp.concatenate(masses, -1), jnp.concatenate(times, -1)


def _dark(e: ExpectedHits, rows, a, b):
    """Return the dark photoelectrons of sensors ``rows`` in [a, b] within the gate."""
    g0, g1 = e.hist.gate
    rate = jnp.broadcast_to(jnp.asarray(e.values["dark_rate"]) * S_PER_NS, e.pe.shape)[rows]
    return rate * jnp.maximum(jnp.minimum(b, g1) - jnp.maximum(a, g0), 0.0)


def _dark_rate(e: ExpectedHits, rows, t):
    """Return the dark photoelectrons per ns of sensors ``rows`` at times t: the rate inside the gate, 0 outside."""
    g0, g1 = e.hist.gate
    rate = jnp.broadcast_to(jnp.asarray(e.values["dark_rate"]) * S_PER_NS, e.pe.shape)[rows]
    return jnp.where((t >= g0) & (t <= g1), rate, 0.0)


def _record_share(e: ExpectedHits):
    """Return (the node cells' edges + offset (S, nt + 1), their light Hd (S, nt), dark included, and r (S, nt)).

    r = r(m), m the light in the W after each node: a window opening there is recorded with probability r(m)
    (``record_probability``, interpolated on ``M_GRID``).
    """
    g, H, v = e.hist.grid, e.nodes, e.values
    S, nt = H.shape
    t = g.t0 + g.dt * jnp.arange(nt) + jnp.reshape(jnp.broadcast_to(v["t_offset"], (S,)), (S, 1))
    rate = jnp.broadcast_to(jnp.asarray(v["dark_rate"]) * S_PER_NS, (S,))[:, None]
    Hd = H + rate * g.dt
    C = jnp.concatenate([jnp.zeros((S, 1), H.dtype), jnp.cumsum(Hd, -1)], -1)  # at the nodes' lower edges
    edges = jnp.concatenate([t - 0.5 * g.dt, t[:, -1:] + 0.5 * g.dt], -1)
    W = v["frontend"]["window"]
    m = jax.vmap(jnp.interp)(t + W, edges, C) - jax.vmap(jnp.interp)(t, edges, C)
    r = jnp.interp(m, jnp.asarray(M_GRID, m.dtype), record_probability(e.recorded, jnp.asarray(M_GRID, m.dtype)))
    return edges, Hd, r


def _mean_r(share, rows, a, b):
    """Return r averaged over [a, b] on the nodes (the share of the light there that opens a recorded window).

    Summed over the cells' overlap with [a, b], not differenced from cumulative sums: a cumulative sum's rounding
    (XLA sums in blocks) leaves steps where the cells hold no light, and the ratio of two such steps is noise.
    """
    edges, Hd, r = (x[rows] for x in share)
    f = jnp.maximum(jnp.minimum(b[:, None], edges[:, 1:]) - jnp.maximum(a[:, None], edges[:, :-1]), 0.0) * Hd
    dc = jnp.sum(f, -1)
    dr = jnp.sum(f * r, -1)
    at = jnp.take_along_axis(r, jnp.clip(jax.vmap(jnp.searchsorted)(edges, a)[:, None] - 1, 0, r.shape[-1] - 1),
                             -1)[:, 0]  # fmt: skip
    return jnp.where(dc > 0.0, dr / jnp.where(dc > 0.0, dc, 1.0), at)


def _lambda_r(e: ExpectedHits, share, rows, a, b, cdf, sf):  # noqa: PLR0913
    """Return Lambda_r(a, b): the recorded windows' opening light of sensors ``rows`` in [a, b]."""
    Hm, tt = _rows(e, rows)
    T0 = jnp.broadcast_to(e.values["t_offset"], e.pe.shape)[rows]
    lam = _mass(Hm, tt, T0, a, b, cdf, sf) + _dark(e, rows, a, b)
    return lam * _mean_r(share, rows, a, b)


def expected_hits(light, params) -> ExpectedHits:
    """Return the expected hits per sensor (see the module docstring)."""
    h = histograms(light)
    m = h.model
    if m.readout == "pe":
        raise ValueError(f"sensor group {h.group!r}: value set {m.set_name} has readout 'pe' (photoelectrons "
                         "only): it has no hits; use lumen.readout.pe, or a value set with readout 'hits' or "
                         "'waveform'")  # fmt: skip
    v = values(h, params)
    pe_s = expected_pe(h, v)
    g0, g1 = h.gate
    mu = pe_s + v["dark_rate"] * S_PER_NS * (g1 - g0)
    H, late, early = masses(h, v)
    e = ExpectedHits(pe_s, mu, None, recorded(m, v), H, late, early, v, h)
    cdf, sf = spread(h, v)

    def block(s, b):  # the recorded windows' light over the gate of sensors [s, s + b)
        eb = _restrict(e, s, b)
        full = jnp.full(b, g0, jnp.float32), jnp.full(b, g1, jnp.float32)
        return _lambda_r(eb, _record_share(eb), jnp.arange(b), *full, cdf, sf)

    lr = rows_map(block, H.shape[0], _sensor_row_bytes(h), CELL_BYTES)
    return ExpectedHits(pe_s, mu, -jnp.expm1(-lr), e.recorded, H, late, early, v, h)


def _sensor_row_bytes(h) -> float:
    """Return one sensor's working memory for its recorded windows' light (``_lambda_r``)."""
    return masses_row_bytes(h) + CELL_BYTES * SENSOR_ARRAYS * (h.grid.nt + 3)


def _hit_row_bytes(h) -> float:
    """Return one hit's working memory in ``hits_nll`` (a value's, ``detection.rows_map``): its light on the time
    nodes and its charge density on the charge lattice (its transform, read and bound). The hit likelihood's one
    statement of its memory: a change to the likelihood restates it here (``tests/unit/test_memory.py`` checks it
    against XLA's)."""  # noqa: D205, D209
    return CELL_BYTES * (HIT_ARRAYS * (h.grid.nt + 3) + CHARGE_ARRAYS * charge_grid(h.model)[0])


def _restrict(e: ExpectedHits, start, size: int, rows=None) -> ExpectedHits:
    """Return the expected hits of the sensors [start, start + size), or of the sensors ``rows`` (an index array,
    repeats allowed): every per-sensor array and value cut (the whole itself)."""  # noqa: D205, D209
    from lumen.sensors.value_sets import PER_SENSOR

    n = e.pe.shape[0]
    if rows is None and isinstance(start, int) and start == 0 and size == n:
        return e
    rows = start + jnp.arange(size) if rows is None else rows
    take = lambda x: None if x is None else jnp.asarray(x)[rows]  # noqa: E731
    per = lambda k, x: k in PER_SENSOR and jnp.ndim(x) > 0 and jnp.shape(x)[0] == n  # noqa: E731
    v = {k: take(x) if per(k, x) else x for k, x in e.values.items()}
    return ExpectedHits(take(e.pe), take(e.mu), take(e.p_hit), e.recorded, take(e.nodes), take(e.late),
                        take(e.early), v, e.hist)  # fmt: skip


def _charge_logp(e: ExpectedHits, q, m, with_bound: bool = False):
    """Return log f(q | m) per hit: the density (measured unit) of a recorded window of 1 + Poisson(m) photoelectrons
    with measured charge q (its total over q is the window's recording probability); with_bound, also a bound on its
    error (nats, ``_charge``)."""  # noqa: D205, D209
    s = e.values["frontend"]["charge_scale"]
    got = _charge(e.hist.model, e.values, q / s, m, with_bound)
    return (got[0] - jnp.log(s), got[1]) if with_bound else got - jnp.log(s)


def hits_nll(e: ExpectedHits, data: Hits):
    """Return the negative log-likelihood of a measured hit list under the expected hits (the module docstring)."""
    h, m, v = e.hist, e.hist.model, e.values
    g0, g1 = h.gate
    S = e.pe.shape[0]
    if tuple(data.hit.shape) != (S,):
        raise ValueError(f"hits_nll: the hits are of {data.hit.shape[0]} sensors, the expected hits of {S} "
                         "(Hits.from_list(..., n_sensors) of this group)")  # fmt: skip
    cdf, sf = spread(h, v)

    def quiet(s, b):  # the sensors [s, s + b) without a hit: no recorded window over the gate
        eb = _restrict(e, s, b)
        full = jnp.full(b, g0, jnp.float32), jnp.full(b, g1, jnp.float32)
        lam = _lambda_r(eb, _record_share(eb), jnp.arange(b), *full, cdf, sf)
        return jnp.where(jax.lax.dynamic_slice_in_dim(data.hit, s, b), 0.0, lam)

    none = jnp.sum(rows_map(quiet, S, _sensor_row_bytes(h), CELL_BYTES))
    K = data.sensor.shape[0]
    if K == 0:
        return none
    per, W = _per_hit(e, data)

    def hits(i, b):  # the hits [i, i + b), each in its own sensor's light (one row per hit)
        k, tau, start, q, last, extra = (jax.lax.dynamic_slice_in_dim(x, i, b) for x in per)
        eb, rows = _restrict(e, 0, b, rows=k), jnp.arange(b)
        sh = _record_share(eb)
        gap = _lambda_r(eb, sh, rows, start, tau, cdf, sf)  # no recorded opening before the hit's photoelectron
        tail = jnp.where(last, _lambda_r(eb, sh, rows, tau + W, jnp.full_like(tau, g1), cdf, sf), 0.0)
        Hm, tt = _rows(eb, rows)
        T0 = jnp.broadcast_to(eb.values["t_offset"], eb.pe.shape)[rows]
        pt = m.tts.widened(v["tts"], jnp.reshape(extra, (-1, 1)))
        dens = jnp.sum(Hm * m.tts.pdf(pt, tau[:, None] - tt - T0[:, None]), -1) + _dark_rate(eb, rows, tau)
        dens = jnp.maximum(dens, FLOOR)
        return -jnp.log(dens) - _charge_logp(e, q, _window_pe(eb, rows, tau, W, Hm, tt, T0, cdf, sf)) + gap + tail

    per_hit = rows_map(hits, K, _hit_row_bytes(h), CELL_BYTES)
    return none + jnp.sum(per_hit)


def _per_hit(e: ExpectedHits, data: Hits):
    """Return the per-hit arrays (sensor, tau, the gap's start, q, last, the walk's spread) and the window W."""
    h, m, v = e.hist, e.hist.model, e.values
    g0 = h.gate[0]
    W = v["frontend"]["window"]
    qpe = data.q / v["frontend"]["charge_scale"]
    shift, extra = m.time_walk.at(v["time_walk"], qpe) if m.time_walk is not None else (0.0, 0.0)
    tau = data.t - shift
    start = jnp.where(data.prev >= 0, tau[jnp.maximum(data.prev, 0)] + W, g0)
    extra = jnp.asarray(extra) * jnp.ones_like(qpe)  # the walk's spread at each hit's charge
    return (data.sensor, tau, start, data.q, data.last, extra), W


def _window_pe(eb, rows, tau, W, Hm, tt, T0, cdf, sf):  # noqa: N803, PLR0913
    """Return m per hit: the expected other photoelectrons in its window [tau, tau + W] (light and dark)."""
    return _mass(Hm, tt, T0, tau, tau + W, cdf, sf) + _dark(eb, rows, tau, tau + W)


def hits_charge_error(e: ExpectedHits, data: Hits):
    """Return (log f, err) per hit (K,): the charge term of ``hits_nll`` (the density of each hit's measured charge
    given its window's expected photoelectrons) and a bound on its error in nats (``_charge``'s bound: the lattice's
    other images, float32 round-off). An err of inf flags a charge whose tilted window
    is wider than the lattice holds (raise the value set's ``charge_max_pe``)."""  # noqa: D205, D209
    if data.sensor.shape[0] == 0:
        return jnp.zeros(0, jnp.float32), jnp.zeros(0, jnp.float32)
    h = e.hist
    per, W = _per_hit(e, data)
    cdf, sf = spread(h, e.values)

    def hits(i, b):
        k, tau, _, q, _, _ = (jax.lax.dynamic_slice_in_dim(x, i, b) for x in per)
        eb, rows = _restrict(e, 0, b, rows=k), jnp.arange(b)
        Hm, tt = _rows(eb, rows)
        T0 = jnp.broadcast_to(eb.values["t_offset"], eb.pe.shape)[rows]
        lf, err = _charge_logp(e, q, _window_pe(eb, rows, tau, W, Hm, tt, T0, cdf, sf), with_bound=True)
        return jnp.stack([lf, err], -1)

    out = rows_map(hits, data.sensor.shape[0], _hit_row_bytes(h), CELL_BYTES)
    return out[:, 0], out[:, 1]

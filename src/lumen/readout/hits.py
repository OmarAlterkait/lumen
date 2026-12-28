"""Hit-level readout: the expected hits of a sensor's integration windows and the likelihood of a measured hit list.

The electronics (``lumen.readout.events``): a sensor's photoelectrons form a Poisson process of intensity rho(t) (the
light's node masses through the time spread and transit offset, plus the dark rate over the gate). A window opens at a
photoelectron when none is open and integrates the photoelectrons in [t, t + W] (W the front end's ``window``, 0: each
photoelectron its own window); the threshold accepts it with probability A(Q); the measured charge is Q + noise,
recorded when positive, times ``charge_scale``; the hit time is the window's first photoelectron plus the time walk at
the measured charge.

The likelihood of a sensor's hits (t_k, q_k), k = 1..K in time order, with tau_k = t_k - walk shift(q_k):

    L = prod_k [ P(e_{k-1}, tau_k) rho~(tau_k) f(q_k | m_k) ]  P_end(e_K)

- rho~ the intensity (photoelectrons per ns: the node masses through the time spread's density, widened by the walk's
  spread at q_k, plus the dark rate);
- m_k = Lambda(tau_k, tau_k + W), the expected other photoelectrons in the window: the window holds 1 + Poisson(m_k)
  photoelectrons, so its measured charge has the density f(q | m) of that compound sum (SPE charges, the threshold,
  the noise, q > 0), whose total r(m) is the probability the window is recorded;
- e_k = tau_k + W the end of window k (e_0 = g0, the gate's start; g1 its end), where no window is open;
- P(a, t) the probability that no window opening in [a, t) is recorded and none is open at t, P_end(a) that none
  opening in [a, g1] is recorded, both given none open at a.

P: a window that is not recorded still holds its W, so the next photoelectrons fall in it. With u(m) = 1 - r(m),

    dP/dt = -rho(t) P(t) + rho(t - W) u(m(t - W)) P(t - W)            (P = 0 before a, 1 at a)

(photoelectrons in disjoint intervals are independent; m(s) = Lambda(s, s + W)). With P = e^-Lambda(a, t) G:

    G(t) = 1 + int_a^(t - W) rho(s) h(m(s)) G(s) ds,   h(m) = e^m u(m) = sum_n m^n / n! d_(n+1),

d_j the probability that a window of j photoelectrons is not recorded; P_end = e^-Lambda(a, g1) G(g1 + W) with no
opening past g1. Every term is >= 0 and nothing is divided: -log P = Lambda - log G, Lambda exact (node masses through
the time spread's CDF), G on the gate's bins from the spread density's masses (``_free``), not the node masses (a cubic
split's are signed at an onset). G = 1 up to W after a. W = 0 (each photoelectron its own window): -log P = r Lambda.
A sensor with no hit has P_end(g0).

Charge: f(q | m) on the static charge lattice (``charge_grid``: the SPE's masses on its cells, the threshold, the noise
as a discrete Gaussian, a linear read between lattice points), evaluated at each hit's q only. The window of one
photoelectron is the SPE's masses read directly; the windows of 2 or more are one transform per hit, exponentially
tilted to the saddle point at q (an identity for every tilt: exact in m and the SPE values), read at q mod L, the
lattice's length. No grid top and no switch: a charge or an m whose tilted window is wider than the lattice holds
shows in ``hits_charge_error``'s bound. The probability d_1 that one photoelectron is not recorded (all of r where
W = 0) is not the lattice's: it is the integral of the SPE's own density times 1 - A(Q) P(Q + noise > 0)
(``_unrecorded_one``).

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
    FFT_ARRAYS,
    at_mean_time,
    expected_pe,
    fft_conv,
    histograms,
    masses,
    masses_row_bytes,
    n_bins,
    rows_map,
    spread,
    values,
)
from lumen.readout.grid import check_sensors
from lumen.rules.choices import M_GRID_POINTS, Q_NEGATIVE
from lumen.sources._base import bucket
from lumen.units import S_PER_NS

FLOOR = 1e-30  # a float32 log(0) guard: inert wherever the dark rate (or the light) is above 0
# float32 arrays of the time nodes one sensor's (one hit's) light holds: the light at the bins' edges, the windows not
# recorded and the light through the spread's CDF and survival function (``_openings``, ``_free``, ``_mass``)
SENSOR_ARRAYS = 64
HIT_ARRAYS = 160
CHARGE_ARRAYS = 16  # float32 arrays of the charge lattice one hit's charge density holds (its transform, read, bound)


# ------------------------------------------------------------------------------------------------ the hit list
@dataclass(frozen=True)
class Hits:
    """Measured hits, sorted by sensor then time: ``sensor``, ``t`` (ns) and ``q`` (measured units) (K,) each; per
    hit ``prev`` (its sensor's previous hit, -1 for the first) and ``last`` (it is its sensor's last); ``hit`` (S,)
    whether each sensor has a hit."""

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
    """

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


def recorded(model, v):
    """Return (J,) the probability that a window of j = 1..J photoelectrons is recorded (J the grid's range in pe)."""
    d, k = _unrecorded(model, v)
    return 1.0 - d * jnp.exp(k)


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
    (theta to 1/L), and whether the SPE's support is bounded (a table, which the lattice holds: ``value_sets``)."""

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
    (S's, S * S's: the cross-talk's)."""
    n, n_neg, q = charge_grid(model)
    edges = np.r_[q - 0.5 * lat.step, q[-1] + 0.5 * lat.step]
    one, two = (jnp.roll(a, -n_neg) for a in model.charge.log_pmf_parts(v["charge"], edges))
    return model.charge.mix(v["charge"], one, two), (one, two)


def _zero_mass_slope(lmix, e1, e2, x):
    """Return 0, with the derivative in the cross-talk x of a mass that is 0 at this x: (e2 - e1), the parts' masses
    (S's, S * S's) in the same scale, where the mixture's log ``lmix`` is -inf (past S's support at x = 0), whose
    log carries none (float32's largest where past it); elsewhere the log carries it."""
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
    photoelectrons (R's transform: M e^-m (e^(m M) - 1), M the SPE's moment generating function)."""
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
    range (log M <= EXP_HALF, an interval about 0: log M is convex and 0 at 0), within the read's bound theta_max."""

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
    e^lambda - 1 = e^c em1."""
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
    not its derivative in m)."""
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
    with no noise its log density at q and parts (-inf otherwise)."""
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
    within the noise's reach of q are read."""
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
    wb = jnp.concatenate([1.0 - fr, fr], -1) * (q > 0.0)[:, None]  # recorded when positive (q, not its lattice points)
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
    of log f."""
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


def _mass(light, T0, a, b, cdf, sf):  # noqa: N803
    """Return the light of rows ``light`` (``_rows``) in [a, b] (Q,) after the delay of CDF / SF: a difference of
    CDFs, or of survival functions right of the median (no cancellation)."""

    def f(tt):
        lo = a[:, None] - tt - T0[:, None]
        hi = b[:, None] - tt - T0[:, None]
        Fa, Fb = cdf(lo), cdf(hi)
        m = jnp.where(Fa < 0.5, Fb - Fa, sf(lo) - sf(hi))
        return jnp.where(b[:, None] > a[:, None], m, 0.0)

    return light(f)


def _rows(e: ExpectedHits, rows):
    """Return light(f) of sensors ``rows``: the sum over their node masses and overflow cells of mass times f(time)
    (Q,), f mapping times (Q, M) to (Q, M) elementwise; each overflow cell at its mean time (``at_mean_time``: its
    derivative carries only q dt = dqt - t dq, finite where q is a tiny signed share)."""
    g, H = e.hist.grid, e.nodes
    tn = jnp.broadcast_to(g.t0 + g.dt * jnp.arange(H.shape[-1]), (len(rows), H.shape[-1]))
    cells = [(cell[rows, 0], cell[rows, 1]) for cell in (e.late, e.early)]

    def light(f):
        parts = [H[rows] * f(tn)] + [at_mean_time(q, qt, lambda t: f(t[:, None])) for q, qt in cells]
        return jnp.sum(jnp.concatenate(parts, -1), -1)

    return light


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


GL_POINTS = 8  # the Gauss-Legendre points between two breaks: exact for a polynomial of degree 15
_GL_X, _GL_W = (a * 0.5 for a in np.polynomial.legendre.leggauss(GL_POINTS))
_GL_X = _GL_X + 0.5
# the noise's breaks, in its widths: beyond the last its probability of a sign change is below eps32
NOISE_BREAKS = np.arange(-math.ceil(Z_EPS), math.ceil(Z_EPS) + 1.0)


def _miss(model, v, q):
    """Return c(q) = 1 - A(q) P(q + noise > 0): the probability that a window of charge q (pe) is not recorded."""
    acc = model.threshold.accept(v["threshold"], q) if model.threshold is not None else jnp.ones_like(q)
    sig = v["frontend"]["charge_noise"]
    # no noise: a step at 0, whose value at 0 is its mean over a lattice cell centred there (half the cell is recorded)
    below = jnp.where(sig > 0.0, jax.scipy.special.ndtr(-q / jnp.where(sig > 0.0, sig, 1.0)), jnp.heaviside(-q, 0.5))
    return (1.0 - acc) + acc * below


def _unrecorded_one(model, v):
    """Return d_1, the probability that a window of one photoelectron is not recorded: the integral of its charge's own
    density times c(q) (``_miss``), with no charge lattice. Each piece of the density (``pieces``) is integrated by
    Gauss-Legendre between the breaks of every factor: the density's, 0 and the noise's, the threshold's. A break
    carries a derivative only where the integrand may jump there at a place that is a value (a threshold's limit);
    elsewhere the integral does not depend on where it is cut."""
    sg = jax.lax.stop_gradient
    cuts = [sg(v["frontend"]["charge_noise"]) * NOISE_BREAKS]
    if model.threshold is not None:
        cuts.append(model.threshold.breaks(v["threshold"]))
    out = 0.0
    for w, pdf, breaks in model.charge.pieces(v["charge"]):
        e = jnp.sort(jnp.concatenate([jnp.asarray(b) for b in (sg(breaks), *cuts)]))
        h = (e[1:] - e[:-1])[:, None]
        q = e[:-1, None] + h * _GL_X
        out = out + w * jnp.sum(h * _GL_W * pdf(q) * _miss(model, v, q))
    return out


def _unrecorded(model, v):
    """Return (d (J,), k (J,)): the probability d_j e^(k_j) that a window of j = 1..J photoelectrons is not recorded.

    One photoelectron's is exact (``_unrecorded_one``). From two on, on the charge lattice (as ``_charge``'s windows of
    2 or more): d_j e^(k_j) = sum_Q p_j(Q) c(Q), c(Q) = 1 - A(Q) P(Q + noise > 0) >= 0, p_j the charge of j
    photoelectrons, one transform per j. 1 - ``recorded`` is rounding from a few photoelectrons on, and ``_log_series``
    weighs it by m^j / j!: the transform is tilted (e^(theta Q), the identity for every theta, outside the derivative)
    with the theta that makes its rounding smallest: the least of j K(theta) + max_Q (log c(Q) - theta Q), K the SPE's
    cumulant generating function (convex; the Chernoff bound of log d_j)."""
    lat = _lattice(model)
    sg = jax.lax.stop_gradient
    x = jnp.asarray(lat.x, jnp.float32)
    lp = _log_spe(model, v, lat)[0]
    miss = _miss(model, v, x)
    on = miss > 0.0
    lmiss = jnp.where(on, sg(jnp.log(jnp.where(on, miss, 1.0))), -jnp.inf)
    j = jnp.arange(1, int(model.charge_max) + 1, dtype=lp.dtype)
    lps, xs = sg(lp[lat.sup]), x[lat.sup]

    def body(_, ab):  # the bound's slope: j K'(theta) - (the charge where log c - theta Q is largest)
        a, b = ab
        c = 0.5 * (a + b)
        mean = jnp.sum(jax.nn.softmax(lps[None, :] + c[:, None] * xs[None, :], -1) * xs[None, :], -1)
        low = j * mean < x[jnp.argmax(lmiss[None, :] - c[:, None] * x[None, :], -1)]
        return jnp.where(low, c, a), jnp.where(low, b, c)

    ends = tuple(jnp.full(j.shape, t, lp.dtype) for t in _tilt_range(lps, xs, lat))
    a, b = jax.lax.fori_loop(0, lat.steps, body, ends)
    theta = sg(0.5 * (a + b))
    t = lp[None, :] + theta[:, None] * x[None, :]
    log_mgf = jax.scipy.special.logsumexp(t, -1)
    r = jnp.fft.irfft(jnp.fft.rfft(jnp.exp(t - log_mgf[:, None]), lat.n) ** j[:, None], lat.n)
    back = lmiss[None, :] - theta[:, None] * x[None, :]
    top = jnp.max(back, -1)
    top = jnp.where(jnp.isfinite(top), top, 0.0)
    ratio = jnp.where(on, miss / jnp.exp(jnp.where(on, lmiss, 0.0)), 0.0)  # 1, with c's derivative
    d, k = jnp.sum(r * jnp.exp(back - top[:, None]) * ratio, -1), j * log_mgf + top
    return d.at[0].set(_unrecorded_one(model, v).astype(d.dtype)), k.at[0].set(0.0)


def _log_series(d, k, m):
    """Return log h(m), h(m) = sum_n m^n / n! d_(n+1) e^(k_(n+1)), at m (Q,) (-inf where every d is 0)."""
    n = jnp.arange(d.shape[-1], dtype=m.dtype)
    lw = n * jnp.log(jnp.where(m > 0.0, m, 1.0))[:, None] - jax.lax.lgamma(n + 1.0) + k
    lw = jnp.where((m[:, None] > 0.0) | (n == 0), lw, -jnp.inf)
    top = jax.lax.stop_gradient(jnp.max(jnp.where(d > 0.0, lw, -jnp.inf), -1))
    ok = jnp.isfinite(top)
    s = jnp.sum(d * jnp.exp(lw - jnp.where(ok, top, 0.0)[:, None]), -1)
    ok = ok & (s > 0.0)
    return jnp.where(ok, top + jnp.log(jnp.where(ok, s, 1.0)), -jnp.inf)


def _miss_table(model, v):
    """Return (log h, d log h / dm at ``M_GRID``, whether h > 0, h(0)): h(m) = e^m (1 - r(m)), 1 - r(m) the
    probability that a window of 1 + Poisson(m) photoelectrons is not recorded. h is 0 where every window is recorded
    (no threshold, no charge at or below 0): its log is then read as 0 and the flag is False."""
    d, k = _unrecorded(model, v)
    m = jnp.asarray(M_GRID, k.dtype)
    lh, l1 = _log_series(d, k, m), _log_series(d[1:], k[1:], m)
    on = jnp.isfinite(lh[1])
    lh = jnp.where(jnp.isfinite(lh), lh, jnp.where(on, lh[1], 0.0))
    ok = jnp.isfinite(l1)
    return lh, jnp.where(ok, jnp.exp(jnp.where(ok, l1, 0.0) - lh), 0.0), on, d[0] * jnp.exp(k[0])


def _log_h(table, m):
    """Return log h(m) by cubic Hermite interpolation of ``_miss_table`` (continuous with its first derivative)."""
    y, s = table[:2]
    g = jnp.asarray(M_GRID, m.dtype)
    m = jnp.clip(m, 0.0, g[-1])
    i = jnp.clip(jnp.searchsorted(g, m, side="right") - 1, 0, g.shape[0] - 2)
    w = g[i + 1] - g[i]
    u = (m - g[i]) / w
    return (y[i] * (1.0 + 2.0 * u) * (1.0 - u) ** 2 + y[i + 1] * u**2 * (3.0 - 2.0 * u)
            + w * (s[i] * u * (1.0 - u) ** 2 + s[i + 1] * u**2 * (u - 1.0)))  # fmt: skip


def _at(y, x):
    """Return the rows ``y`` (Q, n) read at the fractional indices ``x`` (Q, K), linear, the end values beyond."""
    x = jnp.clip(x, 0.0, y.shape[-1] - 1.0)
    i = jnp.clip(jnp.floor(jax.lax.stop_gradient(x)).astype(jnp.int32), 0, y.shape[-1] - 2)
    f = x - i
    return jnp.take_along_axis(y, i, -1) * (1.0 - f) + jnp.take_along_axis(y, i + 1, -1) * f


def _openings(e: ExpectedHits, table):
    """Return per sensor, at the edges t_i = g0 + i dt of the gate's bins (``detection.n_bins``): (O, OW, lh, table):
    O the light and dark counts in the gate up to t_i, OW the same up to t_i + W, and lh = log h(m) - b, m the
    photoelectrons in [t_i, t_i + W] (as the charge's, ``_window_pe``) and b those of them past the gate's end;
    ``table``: ``_miss_table``."""
    h, v, H = e.hist, e.values, e.nodes
    g, (g0, g1) = h.grid, h.gate
    S, W = H.shape[0], v["frontend"]["window"]
    nf, _ = n_bins(h)
    cdf = spread(h, v)[0]
    T0 = jnp.reshape(jnp.broadcast_to(v["t_offset"], (S,)), (S, 1))
    i = jnp.arange(nf + 1)
    lag = (jnp.arange(-g.nt, nf + 1) * g.dt + (g0 - g.t0))[None, :] - T0
    light = _rows(e, jnp.arange(S))

    def upto(shift):  # the light before t_i + shift
        out = fft_conv(H, cdf(lag + shift), g.nt + nf + 1)[..., g.nt :]
        for q, qt in ((c[:, 0], c[:, 1]) for c in (e.late, e.early)):
            out = out + at_mean_time(q, qt, lambda t: cdf(g0 + i[None, :] * g.dt + shift - t[:, None] - T0))
        return out

    end, begin = (light(lambda tt, x=x: cdf(x - tt - T0))[:, None] for x in (g1, g0))
    L, LW = upto(0.0), upto(W)
    t = g0 + i * g.dt
    rate = jnp.reshape(jnp.broadcast_to(jnp.asarray(v["dark_rate"]) * S_PER_NS, (S,)), (S, 1))
    inside, whole = t <= g1, t + W <= g1
    O = jnp.where(inside, L, end) - begin + rate * (jnp.minimum(t, g1) - g0)  # noqa: E741
    OW = jnp.where(whole, LW, end) - begin + rate * (jnp.minimum(t + W, g1) - g0)
    past = jnp.where(whole, 0.0, LW - jnp.where(inside, end, L))
    return O, OW, _log_h(table, OW - O + past) - past, table


def _affine(alpha, c):
    """Return z (Q, n + 1): z_0 = 0, z_(i+1) = alpha_i z_i + c_i."""

    def after(p, q):  # p then q
        return p[0] * q[0], p[1] * q[0] + q[1]

    z = jax.lax.associative_scan(after, (alpha, c), axis=-1)[1]
    return jnp.concatenate([jnp.zeros_like(z[:, :1]), z], -1)


def _free(e: ExpectedHits, op, rows, a, b, lam, at_end: bool):  # noqa: PLR0913
    """Return log G >= 0 (Q,), G = P e^Lambda: P the probability that no window opening in [a, b) is recorded and none
    is open at b (``at_end``: b the gate's end, a window may be open there), given none open at a, and Lambda ``lam``
    the light in [a, b] (e^-Lambda: no photoelectron at all).

    G(t) = 1 + int_a^(t - W) rho h(m) G ds (the module docstring): non-negative terms, no division. Solved as
    g = G e^(-beta Lambda(a, t)), an identity for every beta (outside the derivative; per row log h's mean slope up to
    its largest m), so neither overflows. z(s) = g(s + W)'s integral at the bins' edges, the trapezoid rule per bin."""
    g, g0 = e.hist.grid, e.hist.gate[0]
    W = e.values["frontend"]["window"]
    O, OW, lh = (x[rows] for x in op[:3])  # noqa: E741
    n = O.shape[-1]
    edge = g0 + g.dt * jnp.arange(n)[None, :]
    m = jax.lax.stop_gradient(OW - O)
    k = jnp.argmax(m, -1)[:, None]
    mk, hk = jnp.take_along_axis(m, k, -1), jax.lax.stop_gradient(jnp.take_along_axis(lh, k, -1))
    beta = jnp.where((mk > 0.0) & (hk > 0.0), hk / jnp.where(mk > 0.0, mk, 1.0), 0.0)
    part = jnp.clip((edge[:, 1:] - jnp.maximum(a[:, None], edge[:, :-1])) / g.dt, 0.0, 1.0)  # each bin's share after a
    w = part * jnp.diff(O, axis=-1)
    hh = op[3][2] * jnp.exp(lh - beta * (OW - O))
    alpha = jnp.exp(-beta * jnp.diff(OW, axis=-1))
    back = jnp.arange(n)[None, :] - W / g.dt

    def fold(y):  # int rho h y on the bins, each term carried on by the tilt
        return _affine(alpha, 0.5 * w * (alpha * hh[:, :-1] * y[:, :-1] + hh[:, 1:] * y[:, 1:]))

    def step(z):  # the windows opening after one more window not recorded
        return fold(jnp.where(back > 0.0, _at(z, jnp.broadcast_to(back, z.shape)), 0.0))

    before = jnp.concatenate([jnp.zeros_like(w[:, :1]), jnp.cumsum(w, -1)], -1)  # Lambda(a, t_i)
    z = _volterra(step, fold(jnp.exp(-beta * before)))
    at = jnp.full_like(b, n - 1.0) if at_end else (b - W - g0) / g.dt
    y = jnp.where(at > 0.0, _at(z, at[:, None])[:, 0], 0.0)
    bl = beta[:, 0] * lam
    return bl + jnp.log(jnp.exp(-bl) + y)


def _volterra(step, first):
    """Return the solution of z = first + step(z), ``step`` linear and causal (z before t only): the series
    first + step(first) + ..., which ends after (gate / W) terms, summed until a term adds nothing."""

    def solve(mv, rhs):
        def body(s):
            z, _, i = s
            new = rhs + (z - mv(z))
            return new, jnp.max(jnp.abs(new - z)) > jnp.finfo(z.dtype).eps * jnp.max(jnp.abs(new)), i + 1

        return jax.lax.while_loop(lambda s: s[1] & (s[2] < rhs.shape[-1]), body, (rhs, jnp.array(True), 0))[0]

    return jax.lax.custom_linear_solve(lambda z: z - step(z), first, solve, transpose_solve=solve)


def _no_record(e: ExpectedHits, op, rows, a, b, cdf, sf, at_end: bool):  # noqa: PLR0913
    """Return -log P (Q,), P the probability that sensors ``rows`` record no window opening in [a, b), none open at a,
    and (unless ``at_end``: b the gate's end) that none is open at b."""
    light = _rows(e, rows)
    T0 = jnp.broadcast_to(e.values["t_offset"], e.pe.shape)[rows]
    lam = _mass(light, T0, a, b, cdf, sf) + _dark(e, rows, a, b)
    return lam - jax.lax.cond(e.values["frontend"]["window"] > 0.0,
                              lambda: _free(e, op, rows, a, b, lam, at_end).astype(lam.dtype),
                              lambda: (lam * op[3][3]).astype(lam.dtype))  # fmt: skip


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
    table = _miss_table(m, v)

    def block(s, b):  # the recorded windows' light over the gate of sensors [s, s + b)
        eb = _restrict(e, s, b)
        full = jnp.full(b, g0, jnp.float32), jnp.full(b, g1, jnp.float32)
        return _no_record(eb, _openings(eb, table), jnp.arange(b), *full, cdf, sf, at_end=True)

    lr = rows_map(block, H.shape[0], _sensor_row_bytes(h), CELL_BYTES)
    return ExpectedHits(pe_s, mu, -jnp.expm1(-lr), e.recorded, H, late, early, v, h)


def _sensor_row_bytes(h) -> float:
    """Return one sensor's working memory for its probability of no recorded window (``_no_record``)."""
    return masses_row_bytes(h) + _edges_row_bytes(h) + CELL_BYTES * SENSOR_ARRAYS * (h.grid.nt + 3)


def _edges_row_bytes(h) -> float:
    """Return one row's working memory of ``_openings``' convolutions."""
    return CELL_BYTES * FFT_ARRAYS * bucket(2 * h.grid.nt + n_bins(h)[0] + 1)


def _hit_row_bytes(h) -> float:
    """Return one hit's working memory in ``hits_nll`` (a value's, ``detection.rows_map``): its light on the time
    nodes and its charge density on the charge lattice (its transform, read and bound). The hit likelihood's one
    statement of its memory: a change to the likelihood restates it here (``tests/unit/test_memory.py`` checks it
    against XLA's)."""
    lattice = CHARGE_ARRAYS * charge_grid(h.model)[0]
    return _edges_row_bytes(h) + CELL_BYTES * (HIT_ARRAYS * (h.grid.nt + 3) + lattice)


def _restrict(e: ExpectedHits, start, size: int, rows=None) -> ExpectedHits:
    """Return the expected hits of the sensors [start, start + size), or of the sensors ``rows`` (an index array,
    repeats allowed): every per-sensor array and value cut (the whole itself)."""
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
    error (nats, ``_charge``)."""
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
    table = _miss_table(m, v)

    def quiet(s, b):  # the sensors [s, s + b) without a hit: no recorded window over the gate
        eb = _restrict(e, s, b)
        full = jnp.full(b, g0, jnp.float32), jnp.full(b, g1, jnp.float32)
        lam = _no_record(eb, _openings(eb, table), jnp.arange(b), *full, cdf, sf, at_end=True)
        return jnp.where(jax.lax.dynamic_slice_in_dim(data.hit, s, b), 0.0, lam)

    none = jnp.sum(rows_map(quiet, S, _sensor_row_bytes(h), CELL_BYTES))
    K = data.sensor.shape[0]
    if K == 0:
        return none
    per, W = _per_hit(e, data)

    def hits(i, b):  # the hits [i, i + b), each in its own sensor's light (one row per hit)
        k, tau, start, q, last, extra = (jax.lax.dynamic_slice_in_dim(x, i, b) for x in per)
        eb, rows = _restrict(e, 0, b, rows=k), jnp.arange(b)
        op = _openings(eb, table)
        gap = _no_record(eb, op, rows, start, tau, cdf, sf, at_end=False)  # no recorded window before, none open
        tail = jnp.where(last, _no_record(eb, op, rows, tau + W, jnp.full_like(tau, g1), cdf, sf, at_end=True), 0.0)
        light = _rows(eb, rows)
        T0 = jnp.broadcast_to(eb.values["t_offset"], eb.pe.shape)[rows]
        pt = m.tts.widened(v["tts"], jnp.reshape(extra, (-1, 1)))
        dens = light(lambda tt: m.tts.pdf(pt, tau[:, None] - tt - T0[:, None])) + _dark_rate(eb, rows, tau)
        dens = jnp.maximum(dens, FLOOR)
        return -jnp.log(dens) - _charge_logp(e, q, _window_pe(eb, rows, tau, W, light, T0, cdf, sf)) + gap + tail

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


def _window_pe(eb, rows, tau, W, light, T0, cdf, sf):  # noqa: N803, PLR0913
    """Return m per hit: the expected other photoelectrons in its window [tau, tau + W] (light and dark)."""
    return _mass(light, T0, tau, tau + W, cdf, sf) + _dark(eb, rows, tau, tau + W)


def hits_charge_error(e: ExpectedHits, data: Hits):
    """Return (log f, err) per hit (K,): the charge term of ``hits_nll`` (the density of each hit's measured charge
    given its window's expected photoelectrons) and a bound on its error in nats (``_charge``'s bound: the lattice's
    other images, float32 round-off). An err of inf flags a charge whose tilted window
    is wider than the lattice holds (raise the value set's ``charge_max_pe``)."""
    if data.sensor.shape[0] == 0:
        return jnp.zeros(0, jnp.float32), jnp.zeros(0, jnp.float32)
    h = e.hist
    per, W = _per_hit(e, data)
    cdf, sf = spread(h, e.values)

    def hits(i, b):
        k, tau, _, q, _, _ = (jax.lax.dynamic_slice_in_dim(x, i, b) for x in per)
        eb, rows = _restrict(e, 0, b, rows=k), jnp.arange(b)
        light = _rows(eb, rows)
        T0 = jnp.broadcast_to(eb.values["t_offset"], eb.pe.shape)[rows]
        lf, err = _charge_logp(e, q, _window_pe(eb, rows, tau, W, light, T0, cdf, sf), with_bound=True)
        return jnp.stack([lf, err], -1)

    out = rows_map(hits, data.sensor.shape[0], _hit_row_bytes(h), CELL_BYTES)
    return out[:, 0], out[:, 1]

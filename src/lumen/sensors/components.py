"""A sensor's after-tracking components: time spread, delay, time walk, charge, threshold, pulse.

Each component is a frozen dataclass holding only structure (its form, knot positions, table lengths); every number
it uses is a value passed in at call time, a dict ``p`` of the component's fields (``fields()``: name -> unit, shape),
so a value never recompiles and always carries its derivative. Times are in ns, charges in photoelectrons (pe).

Time spread (TTS), per photoelectron:
  ``gaussian(sigma)``; ``emg(sigma, tau, shift)``: a Gaussian convolved with an exponential tail, shifted;
  ``table(pdf)``: a measured histogram on fixed bins, uniform within each bin.
  ``cdf(p, x)`` / ``sf(p, x)`` / ``pdf(p, x)``: the distribution of the arrival-to-photoelectron delay and its
  density. ``support(ranges)`` is the static time range the kernel can reach for any value inside its declared ranges.
Delay (``delay``): a fixed-position delay table (a wavelength shifter's emission time), probabilities as values, one
  per cell of its own axes (a delay that depends on features of the deposit: wavelength bands, re-emission count).
Time walk (``time_walk``): a per-hit shift and extra Gaussian spread against the hit's charge, linear in fixed
  charge knots and constant beyond them.
Charge (SPE): ``gauss_exp(sigma, fraction, tau)``: a Gaussian main peak plus an exponential under-amplified part,
  mean 1 pe by construction; ``table(pdf)``: a measured spectrum on fixed bins. Either with ``crosstalk`` p (0 when
  not given): a photoelectron counts as two with probability p. ``pmf(p, edges)`` the masses on a charge grid,
  ``log_pmf_parts`` / ``log_pdf_parts`` and ``mix`` the log masses and density, ``pieces(p)`` the density for integrals
  over the charge, ``moments(p)`` (mean, mean square), ``sample(rng, p, n)``.
Threshold: ``table(accept)`` acceptance against charge knots; ``poly(coefficients, offset, limit)``: acceptance
  min(1, poly(Q + offset)) below ``limit`` and 1 above (WCSim's SKI form), clipped to [0, 1]. ``breaks(p)``: the
  charges between which it is smooth.
Pulse (the single-photoelectron waveform, unit peak): ``bigauss(t_peak, sigma_rise, sigma_fall)``,
  ``exp2(t_start, tau_rise, tau_fall)``, ``table(shape)`` samples on a fixed time step, linear between them.

A value set's record of a component names its ``form`` and gives its structure and its values; ``Form.from_spec``
builds the component from the record's structure keys (``STATIC``), the rest are its values (``fields()``).

Notation: x a time lag (ns), q a charge (pe), F a CDF, S a survival function.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr, ndtr

from lumen._core.domains import FRACTION, POSITIVE
from lumen._core.safe import clip01
from lumen.units import TWO_PI


class Form:
    """A component form: built from a value-set record by ``from_spec``, its structure the record's ``STATIC`` keys
    (each a list of numbers, the form's fields in order); every other key of the record is a value."""

    STATIC: ClassVar[tuple] = ()
    RANGES: ClassVar[dict] = {}  # {field: its admissible range} where a field has one (others: any finite value)
    DEFAULTS: ClassVar[dict] = {}  # {field: its value} of a field a value set may omit

    @classmethod
    def from_spec(cls, spec: dict):
        """Return the component of a value-set record (its ``STATIC`` keys as tuples of floats)."""
        return cls(*(tuple(float(x) for x in spec[k]) for k in cls.STATIC))


SPREAD = 8.0  # Gaussian widths a time kernel reaches: below 1e-15 of its mass lies beyond


# ------------------------------------------------------------------------- emission components (exact)
def _tail(x, s, tau):
    """Return tau exp(-x/tau + s^2/2tau^2) Phi(x/s - s/tau), 0 for tau = 0 (formed with log_ndtr, no overflow)."""
    on = tau > 0.0
    tz = jnp.where(on, tau, 1.0)
    e = jnp.exp(-x / tz + 0.5 * (s / tz) ** 2 + log_ndtr(x / s - s / tz))
    return jnp.where(on, tz * e, 0.0)


def component_cdf(x, tau_d, sigma):
    """Return the CDF at x of a prompt (tau_d = 0) or exponential (decay tau_d, density e^(-t/tau_d) / tau_d, t >= 0)
    component convolved with a Gaussian of width sigma (ns)."""
    s = jnp.maximum(sigma, 1e-6)
    phi = ndtr(x / s)
    den = jnp.where(tau_d > 0.0, tau_d, 1.0)
    return jnp.where(tau_d > 0.0, phi - _tail(x, s, tau_d) / den, phi)


def component_sf(x, tau_d, sigma):
    """Return 1 - component_cdf without the cancellation (accurate deep in the right tail)."""
    s = jnp.maximum(sigma, 1e-6)
    phic = ndtr(-x / s)
    den = jnp.where(tau_d > 0.0, tau_d, 1.0)
    return jnp.where(tau_d > 0.0, phic + _tail(x, s, tau_d) / den, phic)


def component_pdf(x, tau_d, sigma):
    """Return the density (1/ns) at x of a prompt (tau_d = 0) or exponential (decay tau_d) component convolved with a
    Gaussian of width sigma: the derivative of ``component_cdf``, formed in log space."""
    s = jnp.maximum(sigma, 1e-6)
    gauss = jnp.exp(-0.5 * (x / s) ** 2) / (s * jnp.sqrt(2.0 * jnp.pi))
    tz = jnp.where(tau_d > 0.0, tau_d, 1.0)
    return jnp.where(tau_d > 0.0, _tail(x, s, tz) / tz**2, gauss)


def _interp_cdf(x, edges, pdf):
    """Return the CDF at x of a histogram (masses ``pdf`` on fixed ``edges``, uniform within bins), normalised."""
    c = jnp.concatenate([jnp.zeros(1, pdf.dtype), jnp.cumsum(pdf)])
    return jnp.interp(x, jnp.asarray(edges, jnp.float32), c / c[-1])


# ------------------------------------------------------------------------------------------------ time spread
@dataclass(frozen=True)
class GaussianTTS(Form):
    """A Gaussian transit-time spread of width ``sigma`` (ns)."""

    form: ClassVar[str] = "gaussian"
    # the time split whose error bound holds for this spread (``lumen.readout.grid.SPLITS``): smooth over several
    # nodes, so the cubic's (``lumen.readout.grid.node_spacing``); EMG inherits it
    split: ClassVar[str] = "cubic"

    RANGES: ClassVar[dict] = {"sigma": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        return {"sigma": ("ns", ())}

    def cdf(self, p, x):
        """Return the delay CDF at x."""
        return component_cdf(x, 0.0, p["sigma"])

    def sf(self, p, x):
        """Return the delay survival function at x."""
        return component_sf(x, 0.0, p["sigma"])

    def pdf(self, p, x):
        """Return the delay density (1/ns) at x."""
        return component_pdf(x, 0.0, p["sigma"])

    def widened(self, p, extra):
        """Return the values with an extra Gaussian spread ``extra`` (ns) added in quadrature."""
        return {**p, "sigma": jnp.sqrt(p["sigma"] ** 2 + extra**2)}

    def support(self, ranges):
        """Return the static (lo, hi) lag range in ns over the declared ranges."""
        s = SPREAD * ranges["sigma"][1]
        return -s, s

    def min_width(self, ranges):
        """Return the narrowest width (ns) inside the declared ranges, which sets the time-node spacing."""
        return ranges["sigma"][0]


@dataclass(frozen=True)
class EMGTTS(GaussianTTS):
    """A Gaussian (``sigma``) convolved with an exponential tail (``tau``), shifted by ``shift`` (ns)."""

    form: ClassVar[str] = "emg"

    RANGES: ClassVar[dict] = {"sigma": POSITIVE, "tau": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        return {"sigma": ("ns", ()), "tau": ("ns", ()), "shift": ("ns", ())}

    def cdf(self, p, x):
        """Return the delay CDF at x."""
        return component_cdf(x - p["shift"], p["tau"], p["sigma"])

    def sf(self, p, x):
        """Return the delay survival function at x."""
        return component_sf(x - p["shift"], p["tau"], p["sigma"])

    def pdf(self, p, x):
        """Return the delay density (1/ns) at x."""
        return component_pdf(x - p["shift"], p["tau"], p["sigma"])

    def support(self, ranges):
        """Return the static (lo, hi) lag range in ns."""
        s = SPREAD * ranges["sigma"][1]
        return ranges["shift"][0] - s, ranges["shift"][1] + s + 2.0 * SPREAD * ranges["tau"][1]


@dataclass(frozen=True)
class TableTTS(Form):
    """A measured time spread: masses ``pdf`` on the fixed bin edges ``edges`` (ns), uniform within bins."""

    edges: tuple
    form: ClassVar[str] = "table"
    STATIC: ClassVar[tuple] = ("edges_ns",)
    # a step density (uniform within bins): the cubic split would overshoot each step into negative node mass, which
    # the fold passes through; the linear split's shares are never negative (``lumen.readout.grid.SPLITS``), its nodes
    # at a sixteenth of a bin (``min_width``)
    split: ClassVar[str] = "linear"

    RANGES: ClassVar[dict] = {"pdf": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        return {"pdf": ("", (len(self.edges) - 1,))}

    def cdf(self, p, x):
        """Return the delay CDF at x."""
        return _interp_cdf(x, self.edges, p["pdf"])

    def sf(self, p, x):
        """Return the delay survival function at x."""
        return 1.0 - self.cdf(p, x)

    def pdf(self, p, x):
        """Return the delay density (1/ns) at x: the bin's mass over its width, 0 outside the edges."""
        e = jnp.asarray(self.edges, jnp.float32)
        dens = jnp.concatenate([jnp.zeros(1), p["pdf"] / (jnp.sum(p["pdf"]) * (e[1:] - e[:-1])), jnp.zeros(1)])
        return dens[jnp.searchsorted(e, x, side="right")]

    def widened(self, p, extra):
        """Return the values unchanged: a table's shape is not widened (the time walk's spread is not applied)."""
        return p

    def support(self, ranges):
        """Return the static (lo, hi) lag range in ns: the table's edges."""
        return self.edges[0], self.edges[-1]

    def min_width(self, ranges):
        """Return a quarter of the narrowest bin's width (ns), which sets the time-node spacing: a sixteenth of the bin
        (``lumen.readout.grid.node_spacing``), so the nodes resolve where a step falls inside a bin."""
        return float(np.min(np.diff(self.edges))) / 4.0


def _table_sample(rng, edges, pdf, n):
    pdf = np.asarray(pdf, np.float64)  # never negative (refused at load: value_sets.DEFAULT_RANGES)
    i = rng.choice(len(pdf), size=n, p=pdf / pdf.sum())
    e = np.asarray(edges, np.float64)
    return e[i] + rng.random(n) * (e[i + 1] - e[i])


# the histogram's split weights w_o(g) of node j + o, g the phase between nodes j and j + 1, as polynomials in g
# (highest first), per split (``lumen.readout.grid.SPLITS``, as ``_time_weights`` forms them), and their
# antiderivatives: a uniform bin is integrated against them exactly
_SPLIT_WEIGHTS = {
    "cubic": {-1: np.poly1d([-1.0, 3.0, -2.0, 0.0]) / 6.0, 0: np.poly1d([1.0, -2.0, -1.0, 2.0]) / 2.0,
              1: np.poly1d([-1.0, 1.0, 2.0, 0.0]) / 2.0, 2: np.poly1d([1.0, 0.0, -1.0, 0.0]) / 6.0},
    "linear": {0: np.poly1d([-1.0, 1.0]), 1: np.poly1d([1.0, 0.0])},
}  # fmt: skip
_SPLIT_INTEGRALS = {k: {o: w.integ() for o, w in ws.items()} for k, ws in _SPLIT_WEIGHTS.items()}


@functools.lru_cache(maxsize=64)
def delay_taps(edges: tuple, dt: float, split: str) -> tuple:
    """Return the static taps of a delay table on nodes of spacing dt (ns): (first tap offset, number of taps, rows,
    columns, weights) with taps[k] = sum over (rows == k) of weights * pdf[columns] (numpy, sparse).

    The weight of bin b on tap k is the mass a delay uniform on bin b puts on node off0 + k: (1 / width) times the
    integral over the bin of the histogram's split weight of that node (``split``: the grid's, ``Grid.split``, so the
    delay is split as the deposits are; never negative under the linear split); a zero-width bin is a point mass (the
    split weights at its point). Built once per (edges, dt, split), with the grid (``SensorValuesModel.grid``).
    """
    e = np.asarray(edges, np.float64) / dt
    lo, hi = int(np.floor(e.min())) - 1, int(np.floor(e.max())) + 2
    acc: dict = {}
    for b in range(len(e) - 1):
        xa, xb = e[b], e[b + 1]
        if xb == xa:  # a point mass at xa
            j = int(np.floor(xa))
            for o, wi in _SPLIT_WEIGHTS[split].items():
                acc[(j + o - lo, b)] = acc.get((j + o - lo, b), 0.0) + wi(xa - j)
            continue
        for j in range(int(np.floor(xa)), int(np.ceil(xb))):
            g0, g1 = max(xa, j) - j, min(xb, j + 1) - j
            if g1 <= g0:
                continue
            for o, wi in _SPLIT_INTEGRALS[split].items():
                acc[(j + o - lo, b)] = acc.get((j + o - lo, b), 0.0) + (wi(g1) - wi(g0)) / (xb - xa)
    keys = sorted(acc)
    rows = np.array([k[0] for k in keys], np.int32)
    cols = np.array([k[1] for k in keys], np.int32)
    return lo, hi - lo + 1, rows, cols, np.array([acc[k] for k in keys], np.float64)


@functools.lru_cache(maxsize=64)
def _device_taps(edges: tuple, dt: float, split: str) -> tuple:
    """Return (first tap offset, M) with taps = M @ pdf, M the dense (taps, bins) matrix of ``delay_taps`` on the
    device in float32 (moved once; a constant under a trace)."""
    import jax

    off0, ntap, rows, cols, wts = delay_taps(edges, dt, split)
    m = np.zeros((ntap, len(edges) - 1))
    m[rows, cols] = wts
    with jax.ensure_compile_time_eval():
        return off0, jnp.asarray(m, jnp.float32)


@dataclass(frozen=True)
class DelayTable:
    """A delay table: probabilities ``pdf`` (values) over bins of fixed ``edges`` (ns, >= 0, non-decreasing; a
    zero-width bin is a point mass), uniform within bins; one table per cell of its ``axes`` (features of the deposit,
    ``lumen.readout.grid.Axis``: e.g. wavelength bands or the re-emission count), ``pdf`` of shape (*axes, bins).

    Applied to the time histogram's node masses, each delay cell's slice through its own table: each bin's density
    is integrated exactly against the histogram's own split weights (``Grid.split``; no sub-sampling of the bin), so
    the delay is as exact as the node grid. Its taps matrix is static (``delay_taps``, built once with the grid and
    moved to the device once); at run time one matrix product and one FFT per cell.
    """

    edges: tuple
    axes: tuple = ()
    form: ClassVar[str] = "table"

    RANGES: ClassVar[dict] = {"pdf": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        return {"pdf": ("", (*(a.size for a in self.axes), len(self.edges) - 1))}

    def taps(self, dt, split):
        """Return the static taps on nodes of spacing dt split by ``split`` (``delay_taps``)."""
        return delay_taps(tuple(float(x) for x in self.edges), float(dt), split)

    def _weights(self, p):
        return p["pdf"] / jnp.sum(p["pdf"], -1, keepdims=True)

    def apply(self, p, nodes, dt, split):
        """Return the node masses (S, nt) after the delay of nodes (S, *axes, nt) on nodes of spacing dt split by
        ``split`` (the grid's), summed over the delay's cells; mass moved past the last node is dropped."""
        off0, m = _device_taps(tuple(float(x) for x in self.edges), float(dt), split)
        w = self._weights(p)  # (*axes, bins)
        taps = m @ w if w.ndim == 1 else jnp.moveaxis(m @ jnp.moveaxis(w, -1, -2), -1, -2)  # (*axes, taps)
        nt = nodes.shape[-1]
        n = 1 << int(np.ceil(np.log2(nt + m.shape[0] + abs(off0))))
        full = jnp.fft.irfft(jnp.fft.rfft(nodes, n) * jnp.fft.rfft(taps, n), n)
        if full.ndim > 2:  # the delay's cells summed
            full = jnp.reshape(full, (nodes.shape[0], -1, n)).sum(1)
        if off0 >= 0:
            return jnp.concatenate([jnp.zeros((full.shape[0], off0), nodes.dtype), full[:, : nt - off0]], -1)
        return full[:, -off0 : -off0 + nt]

    def mean(self, p):
        """Return the mean delay (ns) per cell (*axes)."""
        e = jnp.asarray(self.edges, jnp.float32)
        return jnp.sum(self._weights(p) * 0.5 * (e[1:] + e[:-1]), -1)

    def support(self, ranges):
        """Return the static (lo, hi) delay range in ns."""
        return self.edges[0], self.edges[-1]


@dataclass(frozen=True)
class TimeWalk(Form):
    """A per-hit time shift ``shift`` and extra Gaussian spread ``sigma`` (ns) at fixed charge knots ``knots`` (pe)."""

    knots: tuple
    form: ClassVar[str] = "table"
    STATIC: ClassVar[tuple] = ("charge_pe",)

    RANGES: ClassVar[dict] = {"sigma": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        k = (len(self.knots),)
        return {"shift": ("ns", k), "sigma": ("ns", k)}

    def at(self, p, q):
        """Return (shift, sigma) at hit charges q (pe), constant beyond the end knots."""
        k = jnp.asarray(self.knots, jnp.float32)
        return jnp.interp(q, k, p["shift"]), jnp.interp(q, k, p["sigma"])


# ------------------------------------------------------------------------------------------------ charge (SPE)
_TINY = float(np.finfo(np.float32).tiny)  # the smallest normal float32: a log of a difference that is exactly 0
_MAX = float(np.finfo(np.float32).max)  # the largest float32, and its log
_LOG_MAX = float(np.log(_MAX))


@functools.lru_cache(maxsize=None)
def _overlaps(edges: tuple, table: tuple):
    """Return (fractions (n, K), bin indices (n, K)): each of the n bins of ``edges`` as the share of each table
    bin it overlaps (at most K), static (numpy)."""
    e, t = np.asarray(edges), np.asarray(table)
    lo, hi = e[:-1], e[1:]
    first = np.clip(np.searchsorted(t, lo, "right") - 1, 0, len(t) - 2)
    last = np.clip(np.searchsorted(t, hi, "left") - 1, 0, len(t) - 2)
    k = int(max(1, (last - first).max() + 1))
    idx = np.minimum(first[:, None] + np.arange(k)[None, :], len(t) - 2)
    ov = np.minimum(hi[:, None], t[idx + 1]) - np.maximum(lo[:, None], t[idx])
    frac = np.where((ov > 0) & (np.arange(k)[None, :] <= (last - first)[:, None]), ov / (t[idx + 1] - t[idx]), 0.0)
    return frac.astype(np.float32), idx.astype(np.int32)


def _log_sub(la, lb):
    """Return log(e^la - e^lb) for la >= lb (-inf where they are equal)."""
    return jnp.where(lb < la, la + jnp.log(-jnp.expm1(jnp.minimum(lb - la, -_TINY))), -jnp.inf)


def _log_bins_gauss(e, mu, s):
    """Return the log masses of N(mu, s^2) on the bins of edges e, each formed on its own side of the peak."""
    z = (e - mu) / s
    a, b = z[..., :-1], z[..., 1:]
    up = a > 0.0  # right of the peak: survival functions; left: CDFs
    return _log_sub(jnp.where(up, log_ndtr(-a), log_ndtr(b)), jnp.where(up, log_ndtr(-b), log_ndtr(a)))


def _log_emg(q, mu, s, tau):
    """Return (log density, log CDF, log survival) at q of N(mu, s^2) plus an exponential of mean tau."""
    z = (q - mu) / s
    a = 0.5 * (s / tau) ** 2 - (q - mu) / tau + log_ndtr(z - s / tau)  # log of the exponential's share of the CDF
    return a - jnp.log(tau), _log_sub(log_ndtr(z), a), jnp.logaddexp(log_ndtr(-z), a)


# the breaks that resolve a Gaussian (in sigma, to where its density leaves float32's range) and an exponential (in its
# mean, each panel at most as long as its distance from 0)
_REACH = int(math.sqrt(2.0 * -math.log(_TINY)))
GAUSS_BREAKS = np.arange(-_REACH, _REACH + 1.0)
EXP_BREAKS = np.r_[0.0, 2.0 ** np.arange(int(math.log2(-math.log(_TINY))) + 2)]


def _gauss_pdf(q, mu, s):
    """Return the density of N(mu, s^2) at q."""
    return jnp.exp(-0.5 * ((q - mu) / s) ** 2) / (math.sqrt(TWO_PI) * s)


def _gamma_pdf(q, k, tau):
    """Return the density at q of the sum of k = 1 or 2 exponentials of mean tau."""
    u = jnp.maximum(q, 0.0) / tau
    return jnp.where(q > 0.0, u ** (k - 1) * jnp.exp(-u) / tau, 0.0)


@functools.lru_cache(maxsize=None)
def _edge_sums(edges: tuple):
    """Return the distinct sums of two of a table's edges (static), equal to within float32's resolution merged."""
    e = np.asarray(edges, np.float64)
    s = np.unique(np.add.outer(e, e))
    return s[np.r_[True, np.diff(s) > np.finfo(np.float32).eps * np.abs(e).max()]]


def _log_sf_gamma2(q, tau):
    """Return log P(X > q), X the sum of two exponentials of mean tau."""
    u = jnp.maximum(q, 0.0) / tau
    return -u + jnp.log1p(u)


class _SPE(Form):
    """A single-photoelectron charge with cross-talk: with probability ``crosstalk`` (p) a photoelectron's charge is
    that of two (one extra, never more), so the charge is S' = (1 - p) S + p (S * S), S the form's own spectrum and
    S * S its convolution with itself; p is 0 unless the value set gives it. Each form gives S's and S * S's log
    masses on bins (``_log_pmf``, ``_log_pmf2``), log densities, moments and draws; S' is mixed here, in the log
    (``_log_mix``: at p = 0 exactly S)."""

    DEFAULTS: ClassVar[dict] = {"crosstalk": 0.0}

    def fields(self):
        """Return the field units and shapes."""
        return {**self._fields(), "crosstalk": ("", ())}

    def log_pmf_parts(self, p, edges):
        """Return (S's, S * S's) log masses on charge bins of the given edges (pe)."""
        return self._log_pmf(p, edges), self._log_pmf2(p, edges)

    def log_pdf_parts(self, p, q):
        """Return (S's, S * S's) log densities (1 / pe) at charge q (pe)."""
        q = jnp.asarray(q, jnp.float32)
        return self._log_pdf(p, q), self._log_pdf2(p, q)

    def mix(self, p, one, two):
        """Return log((1 - p) e^one + p e^two): S' of S's and S * S's logs (masses or densities)."""
        return _log_mix(one, two, p["crosstalk"])

    def pmf(self, p, edges):
        """Return the masses on charge bins of the given edges (pe), mixed linearly: the derivative in the cross-talk
        holds where S's mass is 0 (past a table, at p = 0), where its log has none."""
        one, two = self.log_pmf_parts(p, edges)
        x = p["crosstalk"]
        return (1.0 - x) * jnp.exp(one) + x * jnp.exp(two)

    def moments(self, p):
        """Return (mean, mean square) in pe, pe^2: S's m1, m2 become (1 + p) m1, (1 + p) m2 + 2 p m1^2."""
        m1, m2 = self._moments(p)
        x = p["crosstalk"]
        return (1.0 + x) * m1, (1.0 + x) * m2 + 2.0 * x * m1 * m1

    def sample(self, rng, p, n):
        """Return n draws (numpy): S, plus a second S with probability p."""
        q = self._sample(rng, p, n)
        x = float(p["crosstalk"])
        if x == 0.0:  # no cross-talk draws no extra numbers: the event's other draws are those without the field
            return q
        return q + np.where(rng.random(n) < x, self._sample(rng, p, n), 0.0)

    def pieces(self, p):
        """Return S' as a mixture for integrals over the charge (pe): (weight, density(q), breaks) per piece, each
        density smooth and resolved between its breaks (a jump of a density is a break). S * S's pieces are there at
        cross-talk 0 too: the derivative in it."""
        x = p["crosstalk"]
        return [(y * w, f, b) for y, part in ((1.0 - x, self._pieces), (x, self._pieces2)) for w, f, b in part(p)]

    def support(self, ranges=None):
        """Return the static range (pe) outside which the masses are 0 for every value in ``ranges`` ({field: (lo,
        hi)}, a field's own range by default): S's, and S * S's where the cross-talk may be above 0."""
        lo, hi = self._support()
        if (ranges or {}).get("crosstalk", self.RANGES["crosstalk"])[1] > 0.0:
            lo, hi = min(lo, 2.0 * lo), max(hi, 2.0 * hi)
        return lo, hi


@dataclass(frozen=True)
class GaussExpCharge(_SPE):
    """A Gaussian main peak (width ``sigma``, pe) plus an exponential part (``fraction``, mean ``tau``), mean 1 pe: S.
    S * S = (1 - w)^2 N(2 mu, 2 sigma^2) + 2 w (1 - w) (N(mu, sigma^2) * Exp(tau)) + w^2 Gamma(2, tau), w the
    fraction, each in closed form."""

    form: ClassVar[str] = "gauss_exp"

    RANGES: ClassVar[dict] = {"sigma": POSITIVE, "fraction": FRACTION, "tau": POSITIVE, "crosstalk": FRACTION}

    def _fields(self):
        return {"sigma": ("pe", ()), "fraction": ("", ()), "tau": ("pe", ())}

    def _peak(self, p):
        return (1.0 - p["fraction"] * p["tau"]) / (1.0 - p["fraction"])

    def _tau(self, p):
        return jnp.maximum(p["tau"], 1e-6)

    def _log_pmf(self, p, edges):
        """S's log masses on the bins of edges, each formed on its own side of the peak (no difference of CDFs near
        1: a bin's mass keeps its relative precision however far in the tail)."""
        e = jnp.asarray(edges, jnp.float32)
        z = (e - self._peak(p)) / p["sigma"]
        a, b = z[..., :-1], z[..., 1:]
        up = a > 0.0  # right of the peak: survival functions; left: CDFs
        la, lb = jnp.where(up, log_ndtr(-a), log_ndtr(b)), jnp.where(up, log_ndtr(-b), log_ndtr(a))
        lg = la + jnp.log(-jnp.expm1(jnp.minimum(lb - la, -_TINY)))  # log(e^la - e^lb), la >= lb
        lg = jnp.where(lb < la, lg, -jnp.inf)
        tau = self._tau(p)
        ea, eb = jnp.maximum(e[..., :-1], 0.0), jnp.maximum(e[..., 1:], 0.0)
        le = -ea / tau + jnp.log(-jnp.expm1(-jnp.maximum(eb - ea, _TINY) / tau))
        le = jnp.where(eb > ea, le, -jnp.inf)
        return _log_mix(lg, le, p["fraction"])

    def _log_pmf2(self, p, edges):
        """S * S's log masses on the bins of edges, each part formed on its own side (survival functions right of
        the peak)."""
        e = jnp.asarray(edges, jnp.float32)
        w, mu, s, tau = p["fraction"], self._peak(p), p["sigma"], self._tau(p)
        _, lc, ls = _log_emg(e, mu, s, tau)
        emg = jnp.where(e[..., :-1] > mu, _log_sub(ls[..., :-1], ls[..., 1:]), _log_sub(lc[..., 1:], lc[..., :-1]))
        lsf = _log_sf_gamma2(e, tau)
        gam = _log_sub(lsf[..., :-1], lsf[..., 1:])
        g2 = _log_bins_gauss(e, 2.0 * mu, math.sqrt(2.0) * s)
        return _log_mix(_log_mix(g2, emg, w), _log_mix(emg, gam, w), w)  # (1-w)^2 g2 + 2 w (1-w) emg + w^2 gam

    def _log_pdf(self, p, q):
        s, tau = p["sigma"], self._tau(p)
        lg = -0.5 * ((q - self._peak(p)) / s) ** 2 - jnp.log(s) - 0.5 * math.log(TWO_PI)
        le = jnp.where(q >= 0.0, -jnp.maximum(q, 0.0) / tau - jnp.log(tau), -jnp.inf)
        return _log_mix(lg, le, p["fraction"])

    def _log_pdf2(self, p, q):
        w, mu, s, tau = p["fraction"], self._peak(p), p["sigma"], self._tau(p)
        g2 = -0.5 * ((q - 2.0 * mu) / (math.sqrt(2.0) * s)) ** 2 - jnp.log(s) - 0.5 * math.log(2.0 * TWO_PI)
        pos = q > 0.0
        gam = jnp.where(pos, jnp.log(jnp.where(pos, q, 1.0)) - 2.0 * jnp.log(tau) - q / tau, -jnp.inf)
        emg = _log_emg(q, mu, s, tau)[0]
        return _log_mix(_log_mix(g2, emg, w), _log_mix(emg, gam, w), w)

    def _pieces(self, p):
        w, mu, s, tau = p["fraction"], self._peak(p), p["sigma"], self._tau(p)
        return [(1.0 - w, functools.partial(_gauss_pdf, mu=mu, s=s), mu + s * GAUSS_BREAKS),
                (w, functools.partial(_gamma_pdf, k=1, tau=tau), tau * EXP_BREAKS)]  # fmt: skip

    def _pieces2(self, p):
        w, mu, s, tau = p["fraction"], self._peak(p), p["sigma"], self._tau(p)
        s2 = math.sqrt(2.0) * s
        # a density of N + Exp is below N's largest: the bound holds where its closed form is rounding (tau << sigma)
        emg = lambda q: jnp.exp(jnp.minimum(_log_emg(q, mu, s, tau)[0], -jnp.log(s) - 0.5 * math.log(TWO_PI)))  # noqa: E731
        return [((1.0 - w) ** 2, functools.partial(_gauss_pdf, mu=2.0 * mu, s=s2), 2.0 * mu + s2 * GAUSS_BREAKS),
                (2.0 * w * (1.0 - w), emg, jnp.concatenate([mu + s * GAUSS_BREAKS, mu + tau * EXP_BREAKS])),
                (w * w, functools.partial(_gamma_pdf, k=2, tau=tau), tau * EXP_BREAKS)]  # fmt: skip

    def _support(self):
        return -np.inf, np.inf

    def _moments(self, p):
        w, tau, m = p["fraction"], p["tau"], self._peak(p)
        return 1.0, (1.0 - w) * (p["sigma"] ** 2 + m**2) + w * 2.0 * tau**2

    def _sample(self, rng, p, n):
        exp = rng.random(n) < float(p["fraction"])
        g = rng.normal(float(self._peak(p)), float(p["sigma"]), n)
        return np.where(exp, rng.exponential(float(p["tau"]), n), g)


@functools.lru_cache(maxsize=None)
def _self_convolution(edges: tuple, table: tuple):
    """Return the static plan of a table's S * S on the lattice cells of ``edges`` (uniform, each cell centred on a
    multiple of the step): (the table's cell edges, from cell k0 dq, as a tuple; k0; the requested cells' indices
    into the masses' self-convolution, -1 off it)."""
    e = np.asarray(edges, np.float64)
    dq = float(e[1] - e[0])
    k = (e[:-1] + e[1:]) / (2.0 * dq)
    if not (np.allclose(np.diff(e), dq) and np.allclose(k * dq, np.rint(k) * dq)):
        raise ValueError("a table's S * S is formed on the charge lattice: uniform edges, each cell centred on a "
                         f"multiple of the step; got edges {e[0]:g} .. {e[-1]:g} pe")  # fmt: skip
    k0 = int(math.floor(table[0] / dq + 0.5))
    k1 = int(math.floor(table[-1] / dq + 0.5))
    cells = (np.arange(k0, k1 + 2) - 0.5) * dq  # the cells k0 .. k1 hold the table whole
    i = np.rint(k).astype(np.int64) - 2 * k0
    return tuple(cells), k0, np.where((i >= 0) & (i < 2 * (k1 - k0) + 1), i, -1).astype(np.int32)


@dataclass(frozen=True)
class TableCharge(_SPE):
    """A measured single-photoelectron spectrum: masses ``pdf`` on fixed bin ``edges`` (pe), uniform within bins: S.
    S * S's masses on the charge lattice are the self-convolution of S's lattice masses (a window of two
    photoelectrons is formed so); its density and draws are the exact ones of two such charges."""

    edges: tuple
    form: ClassVar[str] = "table"
    STATIC: ClassVar[tuple] = ("edges_pe",)

    RANGES: ClassVar[dict] = {"pdf": POSITIVE, "crosstalk": FRACTION}

    def _fields(self):
        return {"pdf": ("", (len(self.edges) - 1,))}

    def _log_pmf(self, p, edges):
        """S's log masses on the bins of the given (static) edges: each bin the sum of its overlaps with the table's
        bins (no difference of CDFs near 1: a 1e-6 bin keeps its relative precision); -inf off the table."""
        frac, idx = _overlaps(tuple(np.asarray(edges, np.float64)), self.edges)
        pdf = p["pdf"] / jnp.sum(p["pdf"])
        mass = jnp.sum(pdf[idx] * jnp.asarray(frac, pdf.dtype), -1)
        return jnp.where(mass > 0.0, jnp.log(jnp.where(mass > 0.0, mass, 1.0)), -jnp.inf)

    def _log_pmf2(self, p, edges):
        """S * S's log masses on the lattice cells of ``edges``: S's cell masses convolved with themselves (direct,
        float32 sums of positive terms)."""
        cells, _, i = _self_convolution(tuple(np.asarray(edges, np.float64)), self.edges)
        mass = jnp.exp(self._log_pmf(p, np.asarray(cells)))
        two = jnp.convolve(mass, mass, precision=jax.lax.Precision.HIGHEST)
        m2 = jnp.where(jnp.asarray(i >= 0), two[np.maximum(i, 0)], 0.0)
        return jnp.where(m2 > 0.0, jnp.log(jnp.where(m2 > 0.0, m2, 1.0)), -jnp.inf)

    def _log_pdf(self, p, q):
        """S's log density: its bin's mass over its width; -inf off the table."""
        e = np.asarray(self.edges, np.float64)
        k = jnp.clip(jnp.searchsorted(jnp.asarray(e, jnp.float32), q, side="right") - 1, 0, len(e) - 2)
        dens = p["pdf"] / jnp.sum(p["pdf"]) / jnp.asarray(np.diff(e), jnp.float32)
        on = (q >= e[0]) & (q < e[-1])
        d = dens[k]
        return jnp.where(on & (d > 0.0), jnp.log(jnp.where(d > 0.0, d, 1.0)), -jnp.inf)

    def _log_pdf2(self, p, q):
        """S * S's log density (``_pdf2``)."""
        g = self._pdf2(p, q)
        return jnp.where(g > 0.0, jnp.log(jnp.where(g > 0.0, g, 1.0)), -jnp.inf)

    def _pdf2(self, p, q):
        """S * S's density: sum_i d_i S([q - b_i, q - a_i]), d_i S's density on its bin i = [a_i, b_i], each
        mass from S's CDF on the lower side of the median, its survival function on the upper (exact: S is uniform
        within bins)."""
        e = jnp.asarray(self.edges, jnp.float32)
        w = p["pdf"] / jnp.sum(p["pdf"])
        d = w / (e[1:] - e[:-1])
        c = jnp.concatenate([jnp.zeros(1, w.dtype), jnp.cumsum(w)])
        s = jnp.concatenate([jnp.cumsum(w[::-1])[::-1], jnp.zeros(1, w.dtype)])
        q = jnp.asarray(q, jnp.float32)[..., None]
        u, v = q - e[1:], q - e[:-1]
        low = 0.5 * (u + v) < jnp.interp(0.5, c, e)  # the interval's centre below S's median
        mass = jnp.where(low, jnp.interp(v, e, c) - jnp.interp(u, e, c), jnp.interp(u, e, s) - jnp.interp(v, e, s))
        return jnp.sum(d * jnp.maximum(mass, 0.0), -1)

    def _pieces(self, p):
        e = np.asarray(self.edges, np.float64)
        d = p["pdf"] / jnp.sum(p["pdf"]) / np.diff(e)
        bin_of = lambda q: jnp.clip(jnp.searchsorted(jnp.asarray(e, q.dtype), q, side="right") - 1, 0, len(e) - 2)  # noqa: E731
        return [(1.0, lambda q: jnp.where((q > e[0]) & (q < e[-1]), d[bin_of(q)], 0.0), e)]

    def _pieces2(self, p):
        at = _edge_sums(self.edges)  # S * S is linear between the sums of two edges, and 0 at the first and the last
        y = self._pdf2(p, at)
        return [(1.0, lambda q: jnp.interp(q, jnp.asarray(at, y.dtype), y, left=0.0, right=0.0), at)]

    def _support(self):
        return self.edges[0], self.edges[-1]

    def _moments(self, p):
        e = jnp.asarray(self.edges, jnp.float32)
        w = p["pdf"] / jnp.sum(p["pdf"])
        lo, hi = e[:-1], e[1:]
        return jnp.sum(w * 0.5 * (lo + hi)), jnp.sum(w * (lo * lo + lo * hi + hi * hi) / 3.0)

    def _sample(self, rng, p, n):
        return _table_sample(rng, self.edges, p["pdf"], n)


def _log_parts(lg, le, w):
    """Return the two parts of a mixture in the log, weighted: log((1 - w) e^lg), log(w e^le) (-inf at weight 0)."""
    a = jnp.where(w < 1.0, jnp.log1p(-jnp.minimum(w, 1.0 - _TINY)) + lg, -jnp.inf)
    return a, jnp.where(w > 0.0, jnp.log(jnp.maximum(w, _TINY)) + le, -jnp.inf)


@jax.custom_jvp
def _log_mix(lg, le, w):
    """Return log((1 - w) e^lg + w e^le), each part weighted in the log (no part underflows against the other, at
    w = 0 or 1 too). Its derivative from the parts' shares; in w, e^(le - out) - e^(lg - out) (at w = 0 the
    exponential part's share can pass float32's range: ``_log_mix_jvp``); none taken where w is not varied."""
    return jnp.logaddexp(*_log_parts(lg, le, w))


def _log_mix_jvp(primals, tangents):
    lg, le, w = primals
    out = _log_mix(lg, le, w)
    ok = jnp.isfinite(out)
    o = jnp.where(ok, out, 0.0)
    share = lambda x: jnp.where(ok, jnp.exp(x - o), 0.0)  # noqa: E731
    a, b = _log_parts(lg, le, w)
    dt = jnp.zeros_like(out)
    # in w the exponential part's share e^(le - out), to float32's largest: a mass whose log derivative is past it
    # is below float32's smallest (its e^out times it is the mixture's own derivative), so it weighs 0 wherever summed
    in_w = lambda: jnp.where(ok & (le - o > _LOG_MAX), _MAX, share(le)) - share(lg)  # noqa: E731
    for t, f in zip(tangents, (lambda: share(a), lambda: share(b), in_w), strict=True):
        if not isinstance(t, jax.custom_derivatives.SymbolicZero):
            s = f()
            dt = dt + jnp.where(s == 0.0, 0.0, s * t)  # a part of share 0 adds nothing, whatever its own derivative
    return out, dt


_log_mix.defjvp(_log_mix_jvp, symbolic_zeros=True)


# ------------------------------------------------------------------------------------------------ threshold
POLY_CELLS = 64  # the grid on which a polynomial acceptance's crossings of 0 and 1 are bracketed (``PolyThreshold``)


@dataclass(frozen=True)
class TableThreshold(Form):
    """Acceptance ``accept`` against fixed charge knots ``knots`` (pe), linear, constant beyond the end knots."""

    knots: tuple
    form: ClassVar[str] = "table"
    STATIC: ClassVar[tuple] = ("charge_pe",)

    RANGES: ClassVar[dict] = {"accept": FRACTION}

    def fields(self):
        """Return the field units and shapes."""
        return {"accept": ("", (len(self.knots),))}

    def accept(self, p, q):
        """Return the acceptance at integrated charges q (pe)."""
        # the knots' values lie in [0, 1] (refused otherwise at load, value_sets.DEFAULT_RANGES), so the interpolant
        # does too; clip01 keeps the derivative of a value on a bound (a plateau at 1) whole
        return clip01(jnp.interp(q, jnp.asarray(self.knots, jnp.float32), p["accept"]))

    def breaks(self, p):
        """Return the charges (pe) between which the acceptance is smooth: the knots."""
        return np.asarray(self.knots, np.float64)


@dataclass(frozen=True)
class PolyThreshold(Form):
    """Acceptance min(1, sum_k c_k x^k), x = Q + ``offset``, for x below ``limit``; 1 above; clipped to [0, 1]."""

    order: int
    form: ClassVar[str] = "poly"

    @classmethod
    def from_spec(cls, spec: dict):
        """Return the threshold of a record: its order from its coefficients' count."""
        return cls(len(spec["coefficients"]) - 1)

    def fields(self):
        """Return the field units and shapes."""
        return {"coefficients": ("", (self.order + 1,)), "offset": ("pe", ()), "limit": ("pe", ())}

    def accept(self, p, q):
        """Return the acceptance at integrated charges q (pe)."""
        x = q + p["offset"]
        return jnp.where(x < p["limit"], jnp.clip(self._poly(p, x), 0.0, 1.0), 1.0)

    def _poly(self, p, x):
        c = p["coefficients"]
        poly = c[-1] * jnp.ones_like(x)
        for k in range(self.order - 1, -1, -1):
            poly = c[k] + x * poly
        return poly

    def breaks(self, p):
        """Return the charges (pe) between which the acceptance is smooth: the limit, where it may jump (with its
        derivative: no other break at it), and, where it only has a kink (no derivative needed), the polynomial's
        crossings of 0 and 1 between the points of a uniform grid from x = 0 to the limit (bisection to float32), and
        that grid."""
        sg = jax.lax.stop_gradient
        q = sg(p)
        x = q["limit"] * np.linspace(0.0, 1.0, POLY_CELLS + 1)
        level = np.array([[0.0], [1.0]])
        y = self._poly(q, x) - level

        def halve(_, ab):
            a, b = ab
            c = 0.5 * (a + b)
            left = (self._poly(q, c) - level) * y[:, :-1] <= 0.0  # the crossing is left of c
            return jnp.where(left, a, c), jnp.where(left, c, b)

        ends = (jnp.broadcast_to(x[:-1], y[:, 1:].shape), jnp.broadcast_to(x[1:], y[:, 1:].shape))
        at = jax.lax.fori_loop(0, np.finfo(np.float32).nmant, halve, ends)[0]
        at = jnp.where(y[:, :-1] * y[:, 1:] < 0.0, at, x[:-1])
        kinks = jnp.concatenate([x[:-1], at.ravel()]) - q["offset"]
        return jnp.concatenate([kinks, jnp.reshape(p["limit"] - p["offset"], (1,))])


# ------------------------------------------------------------------------------------------------ pulse
@dataclass(frozen=True)
class BiGaussPulse(Form):
    """Two half-Gaussians about ``t_peak`` (ns): ``sigma_rise`` before, ``sigma_fall`` after; unit peak."""

    form: ClassVar[str] = "bigauss"

    RANGES: ClassVar[dict] = {"sigma_rise": POSITIVE, "sigma_fall": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        return {"t_peak": ("ns", ()), "sigma_rise": ("ns", ()), "sigma_fall": ("ns", ())}

    def shape(self, p, t):
        """Return the pulse at times t (ns) after the photoelectron."""
        d = t - p["t_peak"]
        s = jnp.where(d < 0.0, p["sigma_rise"], p["sigma_fall"])
        return jnp.exp(-0.5 * (d / s) ** 2)

    def support(self, ranges):
        """Return the static (lo, hi) time range in ns."""
        return ranges["t_peak"][0] - SPREAD * ranges["sigma_rise"][1], ranges["t_peak"][1] + SPREAD * ranges[
            "sigma_fall"][1]  # fmt: skip


@dataclass(frozen=True)
class Exp2Pulse(Form):
    """A rising and falling exponential from ``t_start`` (ns): e^{-s/tau_fall} - e^{-s/tau_rise}; unit peak."""

    form: ClassVar[str] = "exp2"

    RANGES: ClassVar[dict] = {"tau_rise": POSITIVE, "tau_fall": POSITIVE}

    def fields(self):
        """Return the field units and shapes."""
        return {"t_start": ("ns", ()), "tau_rise": ("ns", ()), "tau_fall": ("ns", ())}

    def shape(self, p, t):
        """Return the pulse at times t (ns) after the photoelectron."""
        r, f = p["tau_rise"], p["tau_fall"]
        s = jnp.maximum(t - p["t_start"], 0.0)
        speak = r * f / (f - r) * jnp.log(f / r)
        peak = jnp.exp(-speak / f) - jnp.exp(-speak / r)
        return jnp.where(t > p["t_start"], (jnp.exp(-s / f) - jnp.exp(-s / r)) / peak, 0.0)

    def support(self, ranges):
        """Return the static (lo, hi) time range in ns."""
        return ranges["t_start"][0], ranges["t_start"][1] + 2.0 * SPREAD * ranges["tau_fall"][1]


@dataclass(frozen=True)
class TablePulse(Form):
    """A measured pulse ``shape`` sampled at ``t_first + k step`` (ns, fixed), linear between samples, 0 outside."""

    t_first: float
    step: float
    n: int
    form: ClassVar[str] = "table"
    STATIC: ClassVar[tuple] = ("t_first_ns", "step_ns")

    @classmethod
    def from_spec(cls, spec: dict):
        """Return the pulse of a record: its first sample time, step (ns) and its shape's length."""
        return cls(float(spec["t_first_ns"]), float(spec["step_ns"]), len(spec["shape"]))

    def fields(self):
        """Return the field units and shapes."""
        return {"shape": ("", (self.n,))}

    def shape(self, p, t):
        """Return the pulse at times t (ns) after the photoelectron."""
        k = self.t_first + self.step * jnp.arange(self.n, dtype=jnp.float32)
        return jnp.interp(t, k, p["shape"], left=0.0, right=0.0)

    def support(self, ranges):
        """Return the static (lo, hi) time range in ns."""
        return self.t_first, self.t_first + self.step * (self.n - 1)


TTS_FORMS = {"gaussian": GaussianTTS, "emg": EMGTTS, "table": TableTTS}
CHARGE_FORMS = {"gauss_exp": GaussExpCharge, "table": TableCharge}
THRESHOLD_FORMS = {"table": TableThreshold, "poly": PolyThreshold}
PULSE_FORMS = {"bigauss": BiGaussPulse, "exp2": Exp2Pulse, "table": TablePulse}

"""A simulated event from the expected light: photoelectrons, hits and waveforms (pseudo-data; not differentiable).

    ev = lumen.readout.sample(light, params, seed=1)            # ev.pe, ev.hits, ev.waveforms
    nll = lumen.readout.hits_nll(lumen.readout.expected_hits(light, params), ev.hits)

Photoelectron counts are Poisson in each bin of the expected density (dark included; it already holds the time spread
and the transit offset), and each photoelectron's place in its bin is drawn from the density's own distribution inside
it (``_in_bin``), as the hit likelihood reads it. ``electronics`` turns given photoelectrons into hits
and waveforms: SPE charges; integration windows that open at a sensor's first photoelectron and last ``window`` (no
dead time; the next photoelectron after a window opens the next); the threshold's acceptance of the window charge Q;
the measured charge Q + noise, recorded when positive, times ``charge_scale``; the hit time = the window's first
photoelectron + the time walk at the measured charge, recorded when inside the gate. Waveforms: each photoelectron's
pulse times its charge and the gain, at the front end's samples over the gate, plus the baseline and white noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import numpy as np

from lumen.readout.detection import density, density_rounding, histograms, values
from lumen.readout.grid import check_sensors
from lumen.readout.hits import Hits
from lumen.sources._base import bucket

_DENSITY = jax.jit(lambda h, v: density(h, v, dark=True))
_PART = jax.jit(lambda h, v, part: density(h, v, dark=True, part=part))
_ROUNDING = jax.jit(density_rounding)
SUB_BINS = 16  # the cells per bin on whose edges a photoelectron's place in its bin follows the exact CDF (else linear)


@dataclass(frozen=True)
class SampledEvent:
    """One simulated event: photoelectrons per sensor ``pe`` (S,), the hit list ``hits`` and ``waveforms``.

    ``hits`` is the measured hit list ``hits_nll`` takes (``lumen.readout.Hits``: ``sensor``, ``t`` in ns, ``q`` in
    measured units). ``waveforms`` (S, n) in the front end's unit, sample k at ``t0 + k dt`` (ns), or None.
    """

    pe: np.ndarray
    hits: Hits
    waveforms: np.ndarray | None
    t0: float
    dt: float


def _padded(fn, x):
    """Return fn(x) for a numpy array, padded along its first axis to a power of two (few distinct shapes compile)."""
    n = len(x)
    m = bucket(n)
    pad = np.zeros((m - n,) + x.shape[1:], x.dtype)
    return np.asarray(fn(np.concatenate([x, pad])), np.float64)[:n] if n else np.zeros(x.shape)


def _np(v):
    return {k: _np(x) for k, x in v.items()} if isinstance(v, dict) else np.asarray(v, np.float64)


def _windows(sensor, t, q, window):
    """Return per window (sensor, first time, charge) of time-sorted integration (numpy)."""
    order = np.lexsort((t, sensor))
    s, t, q = sensor[order], t[order], q[order]
    free = np.ones(len(t), bool)
    out = []
    while free.any():
        idx = np.flatnonzero(free)
        us, first = np.unique(s[idx], return_index=True)
        start = np.full(int(s.max()) + 1, np.inf)
        start[us] = t[idx[first]]
        inw = free & (t <= start[s] + window)
        out.append((us, start[us], np.bincount(s[inw], q[inw], len(start))[us]))
        free &= ~inw
    return [np.concatenate(c) for c in zip(*out, strict=False)] if out else [np.zeros(0)] * 3


def electronics(model, v, sensor, t, rng, n_sensors: int, gate=None) -> SampledEvent:  # noqa: PLR0913
    """Return the hits and waveforms of given photoelectrons (sensor ids in [0, n_sensors), times ``t`` in ns) under a
    model's values ``v`` (the group's split values, ``lumen.readout.detection.values``); ``gate`` (ns): the readout
    gate a hit is recorded in (None: every hit, no waveform)."""
    check_sensors(sensor, n_sensors, "electronics")
    v = _np(v)
    sensor, t = np.asarray(sensor, np.int64), np.asarray(t, np.float64)
    g = model.charge.sample(rng, v["charge"], len(t))
    fe = v["frontend"]
    ws, wt, wq = _windows(sensor, t, g, float(fe["window"]))
    acc = _padded(lambda q: model.threshold.accept(v["threshold"], q), wq) if model.threshold is not None else 1.0
    qm = wq + rng.normal(0.0, float(fe["charge_noise"]), len(wq))
    keep = (rng.random(len(wq)) < acc) & (qm > 0.0)
    ws, wt, qm = ws[keep], wt[keep], qm[keep]
    first = wt.copy()
    if model.time_walk is not None:
        shift = _padded(lambda q: model.time_walk.at(v["time_walk"], q)[0], qm)
        sig = _padded(lambda q: model.time_walk.at(v["time_walk"], q)[1], qm)
        wt = wt + shift + rng.normal(0.0, 1.0, len(wt)) * sig
    if gate is not None:  # a window opening outside the readout gate is not recorded: the gate reads the opening
        # photoelectron's time, as the likelihood does (hits_nll's Lambda_r: the windows opening in the gate); the
        # time walk then moves the recorded time, which may lie just outside the gate
        inside = (first >= gate[0]) & (first <= gate[1])
        ws, wt, qm = ws[inside], wt[inside], qm[inside]
    hits = Hits.from_list(ws, wt, qm * float(fe["charge_scale"]), n_sensors)
    pe = np.bincount(sensor, minlength=n_sensors).astype(np.float64)
    if model.pulse is None or model.readout != "waveform" or gate is None:
        return SampledEvent(pe, hits, None, 0.0, 0.0)
    return SampledEvent(pe, hits, _waveforms(model, v, (sensor, t, g), n_sensors, gate, rng), float(gate[0]),
                        float(model.sampling))  # fmt: skip


def _waveforms(model, v, pes, n_sensors, gate, rng):
    import jax.numpy as jnp

    sensor, t, g = pes

    n = int(np.ceil((gate[1] - gate[0]) / model.sampling - 1e-9))
    r = {f: model.ranges[f"pulse/{f}"] for f in model.pulse.fields() if f"pulse/{f}" in model.ranges}
    lo, hi = model.pulse.support(r)
    k0 = np.ceil((t + lo - gate[0]) / model.sampling).astype(np.int64)
    width = int(np.ceil((hi - lo) / model.sampling)) + 1
    k = k0[:, None] + np.arange(width)[None, :]
    lag = gate[0] + k * model.sampling - t[:, None]
    pv = {a: jnp.asarray(b, jnp.float32) for a, b in v["pulse"].items()}
    amp = _padded(lambda x: model.pulse.shape(pv, jnp.asarray(x, jnp.float32)), lag)
    gain = np.broadcast_to(v["gain"], (n_sensors,))[sensor]
    ok = (k >= 0) & (k < n)
    wf = np.zeros(n_sensors * n)
    np.add.at(wf, (sensor[:, None] * n + k)[ok], (amp * (g * gain)[:, None])[ok])
    wf = wf.reshape(n_sensors, n) + float(v["frontend"]["baseline"])
    return wf + rng.normal(0.0, float(v["frontend"]["noise"]), wf.shape)


def _in_bin(h, v, whole, sensor, b, u):
    """Return the place in [0, 1] of photoelectrons in their time bins ``b`` of ``sensor``: the inverse at the uniforms
    ``u`` of the expected light's cumulative share of the bin, exact at ``SUB_BINS`` equal cells' edges and linear
    inside a cell (``whole``: each one's bin's expected light, the last edge; rounding made monotone)."""
    if not len(u):
        return u
    p = np.zeros((len(u), SUB_BINS + 1))
    for i in range(1, SUB_BINS):  # one density's memory at a time
        p[:, i] = np.asarray(_PART(h, v, i / SUB_BINS))[sensor, b]
    p[:, -1] = whole
    p = np.minimum(np.maximum.accumulate(np.maximum(p, 0.0), -1), whole[:, None])
    y = u * whole
    i = np.minimum((p[:, 1:] <= y[:, None]).sum(1), SUB_BINS - 1)
    q = np.arange(len(u))
    lo, d = p[q, i], p[q, i + 1] - p[q, i]
    return (i + np.where(d > 0.0, (y - lo) / np.where(d > 0.0, d, 1.0), 0.5)) / SUB_BINS


def sample(light, params, *, seed: int) -> SampledEvent:
    """Return one simulated event of the expected light (see the module docstring)."""
    h = histograms(light)
    v = values(h, params)
    rng = np.random.default_rng(seed)
    rho = np.asarray(_DENSITY(h, v), np.float64)
    # the exact density is >= 0: a negative bin is rounding, within the computation's own bound, or a defect
    neg = np.sqrt(np.sum(np.minimum(rho, 0.0) ** 2, -1))
    bound = np.asarray(_ROUNDING(h, v), np.float64)
    bad = np.flatnonzero(neg > bound)
    if bad.size:
        i = bad[np.argmax(neg[bad])]
        raise ValueError(f"sample: the expected density of sensor(s) {bad[:8].tolist()} of group {h.group!r} is "
                         f"negative beyond its floating-point rounding (sensor {int(i)}: negative bins of l2 norm "
                         f"{neg[i]:.3g}, rounding at most {bound[i]:.3g}): not a rounding of the readout's "
                         "convolutions")  # fmt: skip
    rho = np.maximum(rho, 0.0)  # rounding below zero (``density_rounding``) cleared before the draw
    counts = rng.poisson(rho)
    s, b = np.nonzero(counts)
    reps = counts[s, b]
    s, b = np.repeat(s, reps), np.repeat(b, reps)
    t = h.gate[0] + (b + _in_bin(h, v, rho[s, b], s, b, rng.random(len(b)))) * h.grid.dt
    return electronics(h.model, v, s, t, rng, rho.shape[0], h.gate)

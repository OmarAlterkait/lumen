"""The sensor readout's library stages on the binned deposits (``lumen.readout.Histograms``): acceptance, delay, spread.

    pe_s      = efficiency_s * sum_cells charge[s, cells] prod_k T_k[cells]
    masses    = the time histogram scaled to pe_s, each delay cell's slice through its delay table, summed
    spread    = the per-photoelectron time spread (TTS) and the offset
    density   = masses through the spread per node-spacing bin over the gate: the expected photoelectron time profile

Each is an independent function of the histograms and the group's split values ``v`` (``values``); every readout
output (``pe``, ``pe_density``, ``expected_hits``, ``expected_waveform``, ``sample``) composes them, so the time
response (delay x spread) is one definition everywhere. A stage of your own is a function of the same ``(h, v)``
(``lumen.response``). Linear in the histograms and in every acceptance value, so exact on the axes' knots and
differentiable. ``light`` is a ``lumen.readout.Histograms`` or a Light of one modelled group (its ``groups``);
``params`` any mapping holding the group's ``sensors/<group>/<field>`` values (a ``lumen.Params`` or a dict of
arrays: give a dict to differentiate).

Every stage acts on each sensor alone, so the stages after the charge (``masses``, ``density`` and the hit and waveform
readouts built on them) run over blocks of the group's sensors (``rows_map``): as many sensors at once as their working
memory fits in its share of the device's free memory (the one rule of ``lumen._memory``, as the readout's cells are
built in blocks, ``lumen.readout.fill.plan``), each block's rows written into the output in place, so no stage holds the
whole group's intermediates (Hyper-K's 19,620 sensors x 13,008 time nodes, DUNE FD1's 160,137 nodes). When the whole
group fits the stage runs on it in one piece, as before.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from lumen._core.safe import quotient
from lumen.readout.grid import CELL_BYTES, Histograms
from lumen.sources._base import bucket
from lumen.units import S_PER_NS

FFT_ARRAYS = 8  # float32 arrays of an FFT's length one sensor's convolution holds (padded input, transforms, product)
DERIVATIVE = 2  # copies of a stage's arrays a derivative holds: each with its tangent or its cotangent (``rows_map``)


def histograms(light) -> Histograms:
    """Return the Histograms of one event's light: itself, or the one group's of a Light (``light.groups``)."""
    h = _group(light)
    if h.charge is not None and h.charge.ndim != 1 + len(h.grid.axes):
        raise ValueError(f"readout: the light of sensor group {h.group!r} holds {h.charge.shape[0]} events "
                         "(simulate(..., events=E)): give one event's, light.event(e)")  # fmt: skip
    return h


def _group(light) -> Histograms:
    """Return the Histograms of a light, with or without an event axis (``histograms``)."""
    groups = getattr(light, "groups", None)
    if groups and len(groups) > 1:
        raise TypeError(f"readout: the light holds the histograms of the sensor groups {list(groups)}: give "
                        "light.group(name)")  # fmt: skip
    h = light if isinstance(light, Histograms) else next(iter(groups.values())) if groups else None
    if not isinstance(h, Histograms):
        raise TypeError(f"readout: expected lumen.readout.Histograms (or a light of one modelled group), got "
                        f"{type(light)}")  # fmt: skip
    if h.model is None:
        raise ValueError(
            f"readout: sensor group {h.group!r} has no sensor model: give the group a value set (SensorGroup.values)"
        )
    return h


def values(h: Histograms, params) -> dict:
    """Return the group's values split by component ({"tts": {"sigma": ...}, "qe": ..., ...}) as float arrays: float32,
    or float64 where a value is float64 under jax_enable_x64 (a float64 derivative check, ``lumen.tools``)."""
    v = h.model.split(params, h.group)

    def flt(x):
        if isinstance(x, dict):
            return {k: flt(y) for k, y in x.items()}
        x = jnp.asarray(x)
        return x if x.dtype == jnp.float64 else x.astype(jnp.float32)

    return flt(v)


def _einsum(h: Histograms, v: dict, out: str):
    """Return the charge histogram contracted with the acceptance tables (``model.tables``), indices ``out``."""
    letters = "labcdefghijkmnopq"  # one index letter per axis (s: sensor)
    names = [a.name for a in h.grid.axes]
    ix = {n: letters[i] for i, n in enumerate(names)}
    spec = ["s" + "".join(ix[n] for n in names)]
    ops = [h.charge]
    for t, tax in h.model.tables:
        spec.append("".join(ix[n] for n in tax))
        ops.append(v[t])
    return jnp.einsum(",".join(spec) + "->" + out, *ops)


def expected_pe(h: Histograms, v: dict):
    """Return (S,) expected photoelectrons from the charge histogram and split values."""
    return v["efficiency"] * _einsum(h, v, "s")


def pe(light, params):
    """Return the expected photoelectrons per sensor: of a group's Histograms (its sensors), or of a Light (every
    sensor of the detector, in ``Light.arrivals``' order: each modelled group's at its sensors, 0 at a sensor of no
    modelled group)."""
    if isinstance(light, Histograms):
        h = histograms(light)
        return expected_pe(h, values(h, params))
    n = jnp.shape(light.arrivals)[-1]
    out = jnp.zeros(n, jnp.float32)
    for h in (light.groups or {}).values():
        h = histograms(h)
        ids = jnp.arange(n) if h.sensors is None else jnp.asarray(h.sensors, jnp.int32)
        out = out.at[ids].add(expected_pe(h, values(h, params)))
    return out


def pe_error(light):
    """Return the Monte Carlo error of ``pe`` per sensor at the values the run was given (``simulate``'s ``params``):
    of a group's Histograms (its sensors), or of a Light (every sensor, as ``pe``; 0 at a sensor of no modelled group).

    From each sensor's per-photon second moment of its pe at those values (``lumen.readout.grid.moment_error``,
    unbiased for i.i.d. photons); the error of the pe at other values is not kept: run at them, or compare seeds.
    """
    if isinstance(light, Histograms):
        return _group(light).pe_error
    n = jnp.shape(light.arrivals)[-1]
    out = jnp.zeros(jnp.shape(light.arrivals), jnp.float32)
    for h in (light.groups or {}).values():
        ids = jnp.arange(n) if h.sensors is None else jnp.asarray(h.sensors, jnp.int32)
        out = out.at[..., ids].set(h.pe_error)
    return out


def pe_moment_error(h: Histograms, v: dict, pe2, n):
    """Return the pe error per sensor of a group's histograms ``h`` at its split values ``v`` (those its pe moment
    was weighted by, ``lumen.readout.fill.readout``'s "pe2") from that moment ``pe2`` (per detector sensor, the
    detector's order; per event first with events) over ``n`` photons (``moment_error``'s: an int or per event):
    the efficiency times ``moment_error``."""
    from lumen.readout.grid import moment_error

    ids = slice(None) if h.sensors is None else jnp.asarray(h.sensors, jnp.int32)
    q2 = jnp.asarray(pe2)[..., ids]
    eff = jnp.asarray(v["efficiency"], jnp.float32)
    return eff * moment_error(q2, _einsum_events(h, v), n)


def _einsum_events(h: Histograms, v: dict):
    """Return the pe before the efficiency per sensor (``_einsum``), per event first when the histograms have one."""
    if h.charge.ndim == 1 + len(h.grid.axes):
        return _einsum(h, v, "s")
    return jax.vmap(lambda c: _einsum(dataclasses.replace(h, charge=c), v, "s"))(h.charge)


def rows_map(f, n: int, row_bytes: float, out_row_bytes: float = 0.0):
    """Return ``f(0, n)``: the arrays (each of leading axis n, one row per sensor or hit) of n independent rows,
    computed over blocks of rows. ``f(start, size)`` returns the rows [start, start + size) (``start`` an int when
    the whole fits, else traced); ``row_bytes``: a row's working memory in a value (the arrays its forward computation
    holds, an upper bound: ``tests/unit/test_memory.py``), ``out_row_bytes``: its output's.

    A stage cannot see whether a derivative follows (``jax.grad`` of a ``jax.jit`` traces it as a value), so a row is
    planned as a derivative's: every array with its tangent or cotangent beside it, twice a value's (``DERIVATIVE``).
    A block is as many rows as fit in their share (``lumen._memory.share``) of the device's free bytes
    (``lumen._memory.free`` of JAX's default device, where the stage runs) beside the output; all of them fit: one call
    ``f(0, n)``. Otherwise a power of two of equal blocks (``lumen._memory.pieces``: one block size serves free bytes
    within a factor of two, no new compile) run in turn (``lax.scan``, the last one ending at row n), each written into
    the output in place (``dynamic_update_slice``) and rematerialised in reverse mode (``jax.checkpoint``), so neither a
    value nor a derivative holds more than one block's intermediates. MemoryError when one row does not fit. A
    jax.vmap of a stage holds each member's rows: its members are not seen here.
    """
    from lumen import _memory

    budget = _memory.share(_memory.free("auto"), n * out_row_bytes * DERIVATIVE, _memory.split("auto"))
    b = int(budget // max(row_bytes * DERIVATIVE, 1.0))
    if b >= n:
        return f(0, n)
    if b < 1:
        raise MemoryError(f"the readout of one sensor needs {row_bytes * DERIVATIVE / 1e9:.2f} GB, over the "
                          f"{budget / 1e9:.2f} GB free for it: shorten the readout gates, widen the time spreads' "
                          "declared lower ranges (coarser nodes)")  # fmt: skip
    nb = _memory.pieces(n, b)
    b = -(-n // nb)  # equal blocks
    starts = jnp.minimum(jnp.arange(nb, dtype=jnp.int32) * b, n - b)
    block = jax.checkpoint(lambda s: f(s, b))
    shapes = jax.eval_shape(block, jnp.int32(0))
    out = jax.tree_util.tree_map(lambda x: jnp.zeros((n, *x.shape[1:]), x.dtype), shapes)

    def body(acc, s):
        part = block(s)
        return jax.tree_util.tree_map(lambda o, x: jax.lax.dynamic_update_slice_in_dim(o, x, s, 0), acc, part), None

    return jax.lax.scan(body, out, starts)[0]


def sensors(h: Histograms, v: dict, start, size: int):
    """Return (histograms, values) of the group's sensors [start, start + size): the histograms' sensor axis and the
    per-sensor values (``lumen.sensors.value_sets.PER_SENSOR``, when given per sensor) cut; the whole group itself."""
    from lumen.sensors.value_sets import PER_SENSOR

    n = h.charge.shape[0]
    if isinstance(start, int) and start == 0 and size == n:
        return h, v

    def cut(x):
        return None if x is None else jax.lax.dynamic_slice_in_dim(x, start, size, 0)

    hb = dataclasses.replace(h, **{k: cut(getattr(h, k)) for k in Histograms._SENSOR_ARRAYS})
    per = lambda k, x: k in PER_SENSOR and jnp.ndim(x) > 0 and jnp.shape(x)[0] == n  # noqa: E731
    return hb, {k: cut(jnp.asarray(x)) if per(k, x) else x for k, x in v.items()}


def masses_row_bytes(h: Histograms) -> float:
    """Return one sensor's working memory in ``masses``: its time histogram (every delay cell) through the delay."""
    g, m = h.grid, h.model
    work = 4 * g.n_delay * g.nt
    if m.delay is not None:
        off0, ntap = m.delay.taps(g.dt, g.split)[:2]
        work += FFT_ARRAYS * g.n_delay * bucket(g.nt + ntap + abs(off0))
    return CELL_BYTES * work


def density_row_bytes(h: Histograms) -> float:
    """Return one sensor's working memory in ``density``: ``masses``' and the convolution with the time spread."""
    g = h.grid
    nf, _ = n_bins(h)
    return masses_row_bytes(h) + CELL_BYTES * (FFT_ARRAYS * bucket(2 * g.nt + nf) + 4 * nf)


def masses(h: Histograms, v: dict):
    """Return the time histogram as photoelectrons after the delay: (node masses (S, nt), late (S, 2), early (S, 2)),
    per block of sensors (``rows_map``: ``block_masses`` of each)."""
    if h.time is None:
        raise ValueError(f"sensor group {h.group!r}: no time histogram (readout 'pe'); simulate with a timed readout")
    g = h.grid
    return rows_map(lambda s, b: block_masses(*sensors(h, v, s, b)), h.time.shape[0], masses_row_bytes(h),
                    CELL_BYTES * (g.nt + 4))  # fmt: skip


def block_masses(h: Histograms, v: dict):
    """Return ``masses`` of the sensors of ``h`` in one piece.

    The time histogram is scaled per sensor by ``time_scale`` (efficiency x R, R = 1 at the run's own values): its
    total (nodes plus overflow) is then ``pe``. The time shape is the detected light's at the acceptance the run was
    given (``Grid.weighted``: simulate weights each deposit by it, so the shape is differentiable in it through the
    run). Each delay cell's slice goes through its delay table (``DelayTable.apply``); its overflow cells move by its
    mean delay.
    """
    if h.time is None:
        raise ValueError(f"sensor group {h.group!r}: no time histogram (readout 'pe'); simulate with a timed readout")
    H = h.time
    s = H.shape[0]
    cell = H.shape[1:-1]  # the delay's cells
    late = h.late if h.late is not None else jnp.zeros((s, *cell, 2), H.dtype)
    early = h.early if h.early is not None else jnp.zeros((s, *cell, 2), H.dtype)
    red = tuple(range(1, H.ndim - 1))
    m = h.model
    if m.delay is not None:
        H = m.delay.apply(v["delay"], H, h.grid.dt, h.grid.split)
        shift = m.delay.mean(v["delay"])
        late, early = late.at[..., 1].add(late[..., 0] * shift), early.at[..., 1].add(early[..., 0] * shift)
        late, early = late.sum(red), early.sum(red)
    c = time_scale(h, v)
    return tuple(x * jnp.reshape(c, c.shape + (1,) * (x.ndim - 1)) for x in (H, late, early))


def time_scale(h: Histograms, v: dict):
    """Return (S,) each sensor's time histogram scale: efficiency x R, R = 1 + sum_c Q_c (a_c - b_c) / sum_c Q_c b_c,
    Q the charge histogram, a the acceptance per charge cell at the values ``v``, b the run's
    (``Histograms.acceptance``, the time histogram's weight; 1 on an unweighted grid).

    The time histogram's total is sum_c Q_c b_c (each deposit weighted by its charge cells' b, split over nodes and
    overflow with weights of sum 1), so the scaled total is efficiency x sum_c Q_c a_c = ``expected_pe``.

    At the run's own values (a fit that simulates at each step) a - b is 0 identically, with its tangent: R = 1 and the
    masses are efficiency x the time histogram, linear in the tallies, exact at a sensor of zero light (its tangent
    efficiency x the time histogram's, no 0 / 0), in forward and reverse mode alike.

    At other values (tables changed after tracking, the light held) R is a ratio of two charge tallies: exact when
    a / b is the same over each sensor's lit charge cells (an efficiency change, one table scaled uniformly) or when
    every charge cell's time shape is the sensor's; otherwise an approximation, off by the covariance of the time
    shape with a / b across the charge cells. A sensor of zero light has R = 1 and the derivative of R 0 there (its
    exact limit is a ratio of tangents, not linear in them)."""
    m = h.model
    s = h.charge.shape[0]
    q = jnp.reshape(h.charge, (s, -1))
    tab = {t: v[t] for t, _ in m.tables}
    a = m.acceptance(tab, jnp.result_type(jnp.float32, *tab.values()))  # the run's product, at the values' precision
    b = jnp.ones_like(a) if h.acceptance is None else jnp.asarray(h.acceptance, a.dtype)
    n, d = q @ (a - b), q @ b
    on = d != 0.0
    r = 1.0 + jnp.where(on, quotient(n, jnp.where(on, d, 1.0)), 0.0)
    return v["efficiency"] * r


def spread(h: Histograms, v: dict):
    """Return (cdf, sf) of the per-photoelectron time spread (the TTS) at a lag x (ns)."""
    m = h.model
    return (lambda x: m.tts.cdf(v["tts"], x)), (lambda x: m.tts.sf(v["tts"], x))


def n_bins(h: Histograms):
    """Return (bins over the gate at the node spacing, nodes per front-end sample)."""
    m = h.model
    step = int(round(m.sampling / h.grid.dt)) if m.readout == "waveform" else 1
    n = int(math.ceil((h.gate[1] - h.gate[0]) / (h.grid.dt * step) - 1e-9))
    return n * step, step


def fft_conv(a, k, n_out):
    """Return the first ``n_out`` samples of the linear convolution of ``a`` with ``k`` along the last axis (by FFT)."""
    n = bucket(a.shape[-1] + k.shape[-1])
    return jnp.fft.irfft(jnp.fft.rfft(a, n) * jnp.fft.rfft(k, n), n)[..., :n_out]


def _f32_grid(i0: int, i1: int, dt: float, t0: float, dtype):
    """Return the float32 times t0 + i dt, i in [i0, i1), formed on the host in float32 (the device's own float32
    product and sum), as ``dtype`` (the histograms': float32, or float64 in 64-bit mode, where the times' sums with
    other values are then formed in float64 whether or not XLA keeps a float32 intermediate at a higher precision,
    as it may inside the loop over blocks)."""
    import numpy as np

    return jnp.asarray(np.arange(i0, i1, dtype=np.float32) * np.float32(dt) + np.float32(t0), dtype)


def at_mean_time(q, qt, f):
    """Return a cell's light at its mean time, q f(t) with t = qt / q, and its derivative without the division:
    dq f(t) + f'(t) (dqt - t dq) + q df(t) (f's own parameters), the exact derivative of q f(qt / q).

    An overflow cell can hold only a cubic split's tiny signed share of a deposit (q ~ 1e-35), for which the quotient
    rule's 1 / q^2 leaves float32's range; only q dt = dqt - t dq enters here. Linear in the tangents (forward and
    reverse mode). A cell whose mean time is not finite (light beyond every bin) contributes 0, as f does there; a cell
    of zero light 0 with derivative 0 (its exact limit is a ratio of tangents). ``f`` maps times (S,) to (S, K) row by
    row (it may close over traced values)."""
    on = q != 0.0
    t = jax.lax.stop_gradient(jnp.where(on, qt / jnp.where(on, q, 1.0), 0.0))
    ok = on & jnp.isfinite(t)
    t = jnp.where(ok, t, 0.0)
    g, dg = jax.jvp(f, (t,), (jnp.ones_like(t),))
    r = qt - t * q  # 0 in value (to rounding); its tangent is q dt
    live = jnp.where(ok, r - jax.lax.stop_gradient(r), 0.0)
    return jnp.where(ok, q, 0.0)[:, None] * g + dg * live[:, None]


def density(h: Histograms, v: dict, dark: bool = False, part=None):
    """Return the expected photoelectrons per bin (S, nf) over the gate, bin k [g0 + k dt, g0 + (k + 1) dt): the delayed
    node masses (``masses``) through the spread (``spread``) and the transit offset, plus with ``dark`` the dark
    counts. ``part`` (a fraction in (0, 1)): only the first ``part`` of each bin, [g0 + k dt, g0 + (k + part) dt).
    Per block of sensors (``rows_map``: ``block_density`` of each)."""
    if h.time is None:
        raise ValueError(f"sensor group {h.group!r}: no time histogram (readout 'pe'); simulate with a timed readout")
    nf, _ = n_bins(h)
    return rows_map(lambda s, b: block_density(*sensors(h, v, s, b), dark, part), h.time.shape[0],
                    density_row_bytes(h), CELL_BYTES * nf)  # fmt: skip


def block_density(h: Histograms, v: dict, dark: bool = False, part=None):
    """Return ``density`` of the sensors of ``h`` in one piece."""
    g = h.grid
    H, late, early = block_masses(h, v)
    nf, _ = n_bins(h)
    s0 = h.gate[0] - g.t0
    T0 = jnp.reshape(v["t_offset"], (-1, 1))
    lag = _f32_grid(-g.nt, nf, g.dt, 0.0, H.dtype)[None, :]
    F = spread(h, v)[0]
    w = g.dt if part is None else g.dt * part  # the width of each bin that is read
    k = F(s0 + lag + w - T0) - F(s0 + lag - T0)  # k[l + nt]: bin i, node j, l = i - j
    out = fft_conv(H, k, g.nt + nf)[..., g.nt :]
    e = _f32_grid(0, nf + 1, g.dt, h.gate[0], H.dtype)

    def bins(t):  # the light of a photoelectron at each sensor's time t in the bins
        x = e[None, :] - t[:, None] - T0
        return jnp.diff(F(x), axis=-1) if part is None else F(x[:, :-1] + w) - F(x[:, :-1])

    for cell in (late, early):
        out = out + at_mean_time(cell[:, 0], cell[:, 1], bins)
    return out + jnp.reshape(v["dark_rate"], (-1, 1)) * S_PER_NS * w if dark else out


def fft_rounding(n: int, dtype) -> float:
    """Return the relative rounding of a convolution by FFTs of length n in ``dtype``: 3 log2(n) eta + u.

    u the unit roundoff, eta = mu + gamma_4 (sqrt(2) + mu) one radix-2 stage's (Higham, Accuracy and Stability of
    Numerical Algorithms, 2nd ed., Thm 24.2; gamma_4 = 4u / (1 - 4u), mu = u the twiddle factors' own rounding):
    each of the three transforms (two forward, one inverse) is off by at most log2(n) eta of its operand's l2 norm, the
    product by u. For a >= 0 and a kernel k of l1 norm at most 1 the computed a * k is then off by at most this times
    sum(a), in l2 norm (the transforms' norms bounded by ||a||_1 ||k||_1).
    """
    u = float(jnp.finfo(dtype).eps) / 2.0
    eta = u + 4.0 * u / (1.0 - 4.0 * u) * (math.sqrt(2.0) + u)
    return 3.0 * math.log2(n) * eta + u


def density_rounding(h: Histograms, v: dict):
    """Return per sensor (S,) a bound on the l2 norm of ``density``'s floating-point rounding (its precision, the
    histograms' dtype), from the computation's own inputs: the convolutions' lengths and the node masses.

    ``density`` is the node masses (each sensor's time histogram times its scale, ``block_masses``) through the delay
    (``DelayTable.apply``: an FFT convolution with taps of l1 norm at most T, the largest column sum of the taps'
    absolute weights, 1 without a delay) and then the time spread (``fft_conv``: an FFT convolution with CDF
    differences, of l1 norm at most 1), plus the overflow cells and dark counts, added bin by bin as differences of
    a non-decreasing CDF. With A = |scale| sum |node masses|, the delay's rounding is at most ``fft_rounding``(n_d) T A
    and the spread's fold carries it at most unchanged (Young: ||e * k||_2 <= ||e||_2 ||k||_1); the fold's own rounding
    is at most ``fft_rounding``(n_f) T A. Where the exact density is >= 0, a negative computed bin is no larger than
    its error, so the l2 norm of the negative bins is at most this bound: more is not rounding (``sample`` refuses it).
    Under either split (``lumen.readout.grid.SPLITS``) the exact density of its own spread is >= 0 at the precision:
    the linear split's masses and every fold are non-negative; the cubic's signed weights on a smooth spread leave
    negatives below float64's rounding (measured: SBND's PMTs 1e-15 of the total, SK's bins -1e-16 to -2e-15 pe, as
    the linear split's). That holds for the density alone, after the spread. The cubic's node masses are truly negative
    before a sharp onset (measured on SK at 2^24 photons: 1.6M of 16M lit nodes, a sum to -4.4 pe; the linear split
    0), so a sum or ratio of node masses has no sign: ``lumen.readout.hits`` reads the light through the spread's CDF.
    """
    g, m = h.grid, h.model
    nf, _ = n_bins(h)
    H = h.time
    red = tuple(range(1, H.ndim))
    a = jnp.abs(time_scale(h, v)) * jnp.abs(H).sum(red)
    t1, err = 1.0, 0.0
    if m.delay is not None:
        off0, ntap, _, cols, wts = m.delay.taps(g.dt, g.split)
        t1 = float(np.max(np.bincount(cols, np.abs(wts))))
        err = fft_rounding(bucket(g.nt + ntap + abs(off0)), H.dtype)
    err += fft_rounding(bucket(2 * g.nt + nf), H.dtype)
    return err * t1 * a

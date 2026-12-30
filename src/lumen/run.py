"""The photon loop on tallymap: the only module that imports tallymap.

    t = trace(model, ops, rows, key, fields=record_fields(model.local, labelled), capacity=C)  # deposit records
    out, nan_cells = rebuild(readout, t.records, t.count, weights)                            # the readout's cells
    tally = run(readout, model, ops, rows, key)                                                # both, in one call

Each photon is one tallymap item that loops the same step until it ends. The loop's one output of the light is its
deposit records (``tallymap.Records``): every step that reaches a sensor appends one record, the values the readout's
cells are formed from (``record_fields``: sensor, q relative to the emission row's weight, the row weight, time,
wavelength, the photon's id, its label and the Deposit fields the readout's features read). No histogram, grid or axis
lives in the loop; its sums are the health and the guard's ``truncated`` weight (and a diagnostic's own). The records
are in a deterministic (photon, step) order: tallymap counts each photon's records in a first pass and writes them at
their offsets in the second (count-then-fill). The launch's slots are a power of two (``lumen._memory.capacity``: with
values, the launches' counts rounded up; one rule on a GPU and on the host), so the records' memory follows the light
and only a few shapes of the fill compile; a launch that appended more than its slots would poison every float output
(NaN) and count what it dropped (``Traced.dropped``), never silently.

The readout's outputs are built from the records by ``rebuild``: one tallymap item per record runs the readout's emits
into exact sums (each cell the correctly rounded float32 of the exact sum of its adds, tangents and reverse cotangents
included, order-independent; a cell is exact or NaN, the NaN ones counted). Each add is the readout's value of the
record times its row weight, formed as the loop formed its emits, so a cell equals, bit for bit, the cell a loop
filling it in place would have. There is no vertex cap in the physics: ``max_vertices`` is a guard against a photon
that cannot end, and a photon it stops is reported (``truncated``: its weight), never dropped silently.
``backend="auto"``: tallymap's kernel backend, compiled for the device JAX places the loop on (CUDA on a GPU,
C++/OpenMP on the CPU; exact sums), and the GPU is expected where the environment says so (``_env.gpu_expected``:
``JAX_PLATFORMS=cuda``, Slurm's GPU variables); "cpu": the same on the CPU (tallymap's CPU
target; on a GPU machine the loop's inputs are put on the CPU and its outputs back, ``on_device``); "xla": tallymap's
plain-JAX backend, the same exact sums.
Photon ``i`` uses the key ``fold_in(key, first_id + i)`` (a sharp cone's boundary pair's second side its first
side's: ``lumen.record.EdgeRow.mate``).
tallymap's own names stay in this file.

On the kernel backend the item is one top-level loop, so tallymap refills a lane per step (``SCHEDULE``): a photon's
start (``start_photon``, which locates it) is its first iteration's work, inside the kernel (tallymap's kernel history
records the schedule each kernel was built for). The start is a live photon at vertex 0 (``max_vertices`` >= 1).
Diagnostics: ``lumen.diagnostics``.

The photon carries its weight relative to its emission row (it starts at 1), and every weight the loop adds is
multiplied by the row's weight ``row.w``: the roulette then acts relative to the photon's own start weight, for any
source, and the row weight's derivative enters through that one linear factor (exact). A record keeps q relative and
the row weight apart, so the readout forms each add as (value) x w0, as the loop forms its own. A diagnostic is handed
each step's Deposit with its weights (``DEPOSIT_WEIGHTS``) so multiplied, so what it sums is in the readout's units;
the photon state it is handed carries the relative weight. On unit-weight rows this is bitwise the absolute-weight
loop.

Truth rows (``Model.analog``): each photon also carries its analog photon (``transport.state.Analog``), drawn from one
uniform of its own stream (``ANALOG_STREAM``) and its row's analog weight (``analog``: the physical photons the row
stands for, <= 1); ``per_item`` then reports the analog absorption (sensor -1: none). A row's label
(``Photons.label``) reaches the records as their ``label`` when the rows carry one.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import tallymap as tm

from lumen import _env, _memory
from lumen._core import rng
from lumen._core.errors import refusing
from lumen._core.rng import ANALOG_STREAM
from lumen._core.static import Static
from lumen.record import DEPOSIT_FIELDS, VECTOR_FIELDS
from lumen.sources._base import bucket
from lumen.transport import state
from lumen.transport.item import HEALTH, fates, start_photon
from lumen.transport.step import Operands, step

_env.tallymap_cache()  # tallymap's kernels (every one lumen compiles is tm.vmap's, here) under lumen's cache root

MAX_VERTICES = 1 << 22  # the guard (vertices per photon), not a physics cut
BACKENDS = ("auto", "cpu", "xla")  # lumen's backend names
# tallymap's name of its kernel backend (exact sums, one thread per photon), compiled for the device JAX places the
# loop on (CUDA on a GPU, C++/OpenMP on the CPU): lumen's "auto" and "cpu"; lumen's "xla" is tallymap's "xla"
KERNEL = "auto"
OVERFLOW = (
    "fixed_point_overflow"  # the stats key of the exact sums' count of NaN bins (a non-finite emit, a passed top)
)
DEPOSIT_WEIGHTS = ("q", "lost", "abandoned", "escaped", "distance_cut", "absorbed_bulk", "absorbed_surface",
                   "rouletted", "reweighted", "pushed", "unheld",
                   "share")  # a Deposit's weights (None: off)  # fmt: skip
RECORDS = "deposits"  # the photon loop's records output (``tallymap.Records``)
SCHEDULE = "step"  # tallymap refills a lane per step, not per photon (A100, tallymap 0.9.0: forward within 5 %, value
# and gradient up to 2.18x faster than "item": SK 2.18, HK 1.89, WCTE 1.56)


class RunResult(NamedTuple):
    """A run's outputs ({name: cells}), each photon's ``per_item`` report and ``overflow`` (exact sums' NaN cells)."""

    outputs: dict
    per_item: dict
    overflow: jax.Array


def run(  # noqa: PLR0913 -- the signature of docs/dev/architecture.md, "Data flow and signatures"
    readout, model, ops, rows, key, *, max_vertices=MAX_VERTICES, diagnostics=(), backend="auto",
    first_id=0, n_active=None, analog=None, weights=(), records=None,
):  # fmt: skip
    """Return the RunResult of the photons ``rows`` (a ``lumen.record.Photons`` batch) under ``key`` (raw key data):
    ``trace`` and the readout's outputs built from its records (``rebuild``), with the health and the diagnostics'
    sums.

    ``readout``: its ``emits``, ``outputs`` and ``moments`` (``lumen.readout.fill.readout``), built in one launch over
    every record; ``weights``: the readout's operands (per sensor group of ``readout``, its time histogram's QE x CE per
    cell, the sensor model's ``acceptance`` of the run's values). Its memory is ``lumen.simulate``'s plan
    (``lumen._memory``) of one launch and one readout launch, for a derivative (it cannot see whether one follows):
    the records' slots follow ``lumen._memory.capacity`` (with values: one per row, run again at the count's power of
    two past them; traced: the memory's, ``guard``ed; or ``records``). ``lumen.simulate`` builds its readout per block
    of sensors.
    """
    check_device(backend)
    fields = record_fields(model.local, rows.label is not None)
    cells = sum(c for c, _ in readout.outputs().values())
    inputs = (ops, rows, key, analog)
    concrete = all(jax.core.is_concrete(x) for x in jax.tree_util.tree_leaves(inputs))
    batch = batch_size(inputs)
    copies = 2 * batch  # (a derivative's tangents, every jax.vmap member)
    plan = _memory.Plan.start(backend, kept=0.0, least=readout_bytes(cells, True, backend) * batch,
                              slot_bytes=sum(np.dtype(dt).itemsize for _, dt in fields) * copies,
                              records=lambda room: records_room(room, fields, True, backend, batch))  # fmt: skip
    held = 0.0 if concrete else sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(rows)) * copies
    room = plan.slots(held)
    why = functools.partial(plan.note, held)
    n = rows.x.shape[0]
    cap = _memory.capacity(room, rows=n if concrete else None, records=records, why=why)

    def go(cap):
        return trace(
            model,
            ops,
            rows,
            key,
            fields=fields,
            capacity=cap,
            max_vertices=max_vertices,
            diagnostics=diagnostics,
            backend=backend,
            first_id=first_id,
            n_active=n_active,
            analog=analog,
        )

    t = go(cap)
    over, need = overflow(t.count, t.dropped, cap) if concrete else (False, cap)
    if over:  # past its slots (poisoned): again at the count's power of two
        if need is None or need > room:
            raise MemoryError(f"a launch appends {int(t.count)} deposit records (int32), over the {room} slots that "
                              f"fit: give fewer rows ({why()})")  # fmt: skip
        cap = need
        t = go(cap)
    if not concrete:
        guard(t, cap, n)
    out, nan = rebuild(readout, t.records, t.count, weights, backend=backend)
    return RunResult(out | t.sums | records_health(t), t.per_item,
                     jnp.asarray(t.overflow, jnp.int32) + jnp.asarray(nan, jnp.int32))  # fmt: skip


def records_health(t) -> dict:
    """Return a launch's record counts for the health: its records ("records"), those past the capacity and photons
    whose two passes differed ("records_dropped", "records_mismatch": each poisons the outputs; 0 in a run that
    fits)."""
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    return {"records": i32(t.count), "records_dropped": i32(t.dropped), "records_mismatch": i32(t.mismatch)}


def resolve_backend(backend) -> tuple[str, str | None]:
    """Return (tallymap's backend name, why the GPU is expected) of lumen's: the one place backends are decided.

    The name is ``KERNEL`` ("auto" and "cpu": tallymap compiles its kernel for the device JAX places the loop
    on, a GPU or the CPU; ``on_device`` moves a "cpu" run to the CPU) or
    "xla" (tallymap's plain-JAX backend). ``why`` says why the GPU is expected
    (``"auto"`` where the environment expects a GPU, ``lumen._env.gpu_expected``), else None.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    why = _env.gpu_expected() if backend == "auto" else None
    return ("xla" if backend == "xla" else KERNEL), why


def readout_bytes(cells: int, derivative: bool, backend) -> int:
    """Return the device bytes one launch of ``cells`` exact float32 cells holds, a derivative's tangent cells with
    them (``tm.call_memory``: tallymap's accumulators, readout and launch buffers)."""
    return tm.call_memory([tm.Sum((max(cells, 1),), fixed_point=True)], resolve_backend(backend)[0],
                          "jvp" if derivative else None)  # fmt: skip


def tallymap_version() -> str:
    """Return the installed tallymap's version (the run records name it)."""
    return getattr(tm, "__version__", "unknown")


def vmap_runner(item, outputs, backend):
    """Return tallymap's vmap of ``item`` over one axis (one thread each) on a resolved backend (``resolve_backend``).

    For checks that run a plain per-item function on the photon loop's engine (``lumen.build.placements``).
    """
    return tm.vmap(item, outputs=outputs, in_axes=0, backend=backend)


def per_segment(item, model, ops, rows, *, static=(), steps: int, backend="auto"):  # noqa: PLR0913 -- the walk, its operands
    """Return ``item(geometry, reach, row, *static)`` per row of ``rows`` (a pytree of (N, ...) arrays): one tallymap
    item per row, on the photon loop's engine and backend, reading the model's geometry bound to the operands'
    navigator and the step's ``max_distance`` (``reach``) as operands (nothing closed over), its one top-level loop
    capped at ``steps`` (a guard: ``item`` bounds its own loop). ``lumen.transport.emission.crossings``' walk."""
    check_device(backend)
    key = (model.static, item, tuple(static), int(steps), backend)
    return on_device(backend, lambda *a: _PER_SEGMENT(key, *a), ops.nav, ops.controls.max_distance, rows)


def _per_segment(key, nav, reach, rows):
    model_static, item, static, steps, backend = key
    model = model_static()

    def body(tl, row, b):
        return tl, item(model.geometry.bind(b[0]), b[1], row, *static)

    vm = tm.vmap(body, outputs={"rows": tm.Sum((1,), fixed_point=False)}, max_steps=steps,
                 backend=resolve_backend(backend)[0], in_axes=(0, None))  # fmt: skip
    return vm(rows, (nav, reach)).per_item


_PER_SEGMENT = jax.jit(_per_segment, static_argnums=0)


def sum_output(cells: int):
    """Return a tallymap float sum of ``cells`` cells (no fixed point), an output of ``vmap_runner``."""
    return tm.Sum((cells,), fixed_point=False)


class DeviceError(RuntimeError):
    """A run that expects the GPU found JAX on another device (a failed CUDA plugin falls back to the CPU silently)."""


def _jax_on_cpu() -> bool:
    """Return whether JAX places new computations on the CPU (``jax.default_device``, else its default backend)."""
    dev = jax.config.jax_default_device
    if dev is None:
        return jax.default_backend() == "cpu"
    return getattr(dev, "platform", str(dev)) == "cpu"


def on_device(backend, f, *args, back=True):
    """Return ``f(*args)``; for ``backend="cpu"`` where JAX places computations elsewhere (a GPU), on the CPU.

    tallymap compiles for the device JAX places the computation on, so a "cpu" run puts ``args`` on the CPU and runs
    ``f`` inside ``jax.default_device`` of it; with ``back``, the outputs are put back on JAX's default device, where
    the caller's other arrays are. ``jax.device_put`` is differentiable: tangents and cotangents move with the values.
    """
    if backend != "cpu" or _jax_on_cpu():
        return f(*args)
    home, cpu = jax.devices()[0], jax.devices("cpu")[0]
    with jax.default_device(cpu):
        out = f(*jax.device_put(args, cpu))
    return jax.device_put(out, home) if back else out


def check_device(backend):
    """Refuse a run that expects the GPU while JAX's default backend is not it (``DeviceError``).

    Expected: ``backend="auto"`` where the environment expects a GPU (``lumen._env.gpu_expected``:
    ``JAX_PLATFORMS=cuda``, Slurm's GPU variables). ``backend="cpu"`` and ``"xla"`` never expect one ("cpu" is moved
    to the CPU, ``on_device``).
    """
    _, why = resolve_backend(backend)
    if why and jax.default_backend() not in ("gpu", "cuda"):
        raise DeviceError(f"the photon loop expects the GPU ({why}) but JAX runs on {jax.default_backend()!r}: the "
                          "CUDA plugin did not load (see JAX's log above); run on a working GPU node, or pass "
                          "backend='cpu'")  # fmt: skip


class ClosedOverValues(ValueError):  # noqa: N818 -- the documented error catalogue's name
    """The photon loop closes over a float array: a value baked into the kernel, which recompiles when it changes."""


def _refuse_closed_over(floats):
    """Refuse the float arrays (their shapes and dtypes) a photon loop's program closes over (``ClosedOverValues``)."""
    if floats:
        raise ClosedOverValues(f"the photon loop closes over {len(floats)} float array(s) {floats[:4]}: pass "
                               "every value through the Operands (lumen.transport.step.operands)")  # fmt: skip


@functools.lru_cache(maxsize=64)
def _jitted(fn):
    return jax.jit(lambda static, *a: fn(static(), *a), static_argnums=0)


def _once(fn, model, *args):
    """Return ``fn(model, *args)`` through a jit of it: its jaxpr is traced once per model structure and shapes
    (``Model.static``), so tallymap's trace of the item at every launch reuses it; a float array it closes over is
    refused (``ClosedOverValues``), as one the item closes over is."""
    j = _jitted(fn)
    floats = [(tuple(c.shape), str(c.dtype)) for c in j.trace(model.static, *args).jaxpr.consts
              if jnp.issubdtype(getattr(c, "dtype", jnp.int32), jnp.floating)]  # fmt: skip
    _refuse_closed_over(floats)
    return j(model.static, *args)


# the weight the stuck rule pushed and the detected light whose position derivative is left out
# (``lumen.api.Health.pushed``, ``unheld``): sums of their own that each step adds to, not fate totals, so that they are
# not part of the photon's loop state, which a gradient keeps 2C+1 copies of per photon (tallymap's checkpoints) in
# the reverse kernel's local memory
STEP_SUMS = ("pushed", "unheld")
HEALTH_SUMS = (*HEALTH, "truncated")  # a photon's health, as it ends: its fates and the weight the guard stopped


def _photon_health(acc, ph, w0):
    """Return a photon's health as it ends (``HEALTH_SUMS``): its fate totals (``acc``, ``HEALTH``) and the weight the
    vertex guard stopped (``truncated``), each relative to its row's weight ``w0``."""
    return jnp.concatenate([acc * w0, jnp.where(ph.alive, ph.w * w0, 0.0)[None]])  # stopped by the guard


def _health_sums(h, backend):
    """Return the health's exact sums ({name: (1,)}, ``HEALTH_SUMS``) of the photons' rows ``h`` (n, len(HEALTH_SUMS)),
    in a launch of their own."""

    def item(tl, row):
        for i, k in enumerate(HEALTH_SUMS):
            tl = tl.add(k, jnp.int32(0), row[i])
        return tl

    outputs = {k: tm.Sum((1,), fixed_point=True) for k in HEALTH_SUMS}
    return dict(tm.vmap(item, outputs=outputs, in_axes=0, backend=backend)(h).outputs)


def _stream(pid, edge):
    """Return the id whose key a row's transport draws from: its own, or a sharp cone's boundary pair's second side its
    first side's (``lumen.record.EdgeRow.mate``: the pair at common random numbers)."""
    return pid if edge is None or edge.mate is None else pid - edge.mate.astype(jnp.int32)


def _loop(static, ops, rows, key, first_id, n_active, analog=None):  # noqa: PLR0913 -- the launch's operands
    model, max_vertices, diagnostics, backend, fields, capacity = static
    model, diagnostics = model(), tuple(dg() for dg in diagnostics)  # by their structures (``trace``)
    n = rows.x.shape[0]
    name = resolve_backend(backend)[0]
    kernel = name == KERNEL
    shapes = dict.fromkeys(STEP_SUMS, (1, True))  # (cells, exact) of each sum: the health's, the diagnostics'
    for dg in diagnostics:
        shapes |= dg.outputs()
    outputs = {k: tm.Sum((cells,), fixed_point=exact) for k, (cells, exact) in shapes.items()}
    outputs[RECORDS] = tm.Records(dict(fields), capacity=capacity)

    def item(tl, x, b):
        o, k, fid = b
        pkey = rng.photon_key(k, _stream(fid + x["id"], x["row"].edge))
        w0 = x["row"].w  # the row's weight: the photon carries its weight relative to it (starting at 1)

        # the start's operands are only what it reads (the navigator): the cond that
        # runs it once is differentiated through all its branch closes over, and with the values and the reference
        # closed over the reverse pass added a cotangent into a tally (tallymap refuses it: a grad on SK failed)
        starts = Operands(params=None, reference=None, nav=o.nav)

        def begin():  # the photon's start (it locates it: a loop of its own), once, as the first iteration's work
            ph = _once(start_photon, model, starts, x["row"]._replace(w=jnp.ones_like(w0)))
            if model.analog:  # its analog photon: one uniform of its own stream, open with probability k
                u = rng.uniforms(jax.random.fold_in(pkey, ANALOG_STREAM), 1)[0]
                ph = ph._replace(analog=state.analog_start(u, x["k"], model.local))
            return ph, tuple(dg.init(ph) for dg in diagnostics)

        def body(c):
            p, tl, mem, started, acc = c
            if kernel:  # the plain-JAX backend vmaps the item: a cond there would run both branches at every step
                p, mem = jax.lax.cond(started, lambda: (p, mem), begin)
            p2, dep = _once(step, model, o, p, pkey)
            if x["row"].label is not None:
                dep = dep._replace(label=x["row"].label)
            tl = tl.append(RECORDS, record(dep, w0, fid + x["id"], fields), when=dep.sensor >= 0)
            acc = acc + fates(dep)  # the photon's fate totals: added to the health once, when it ends
            for k in STEP_SUMS:  # a tally, not a carry
                tl = tl.add(k, jnp.int32(0), getattr(dep, k) * w0)
            adds, mem2 = [], []
            seen = absolute(dep, w0) if diagnostics else dep
            for dg, m in zip(diagnostics, mem, strict=True):
                m2, a = dg.update(m, p, p2, seen, x["id"])
                adds, mem2 = adds + a, mem2 + [m2]
            for name, cell, value in adds:
                tl = tl.add(name, cell, value)
            return p2, tl, tuple(mem2), jnp.bool_(True), acc

        # one top-level loop (tallymap's step schedule needs it): the carry starts as a placeholder of the photon
        ph0, mem0 = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), jax.eval_shape(begin)) if kernel \
            else begin()  # fmt: skip
        live = lambda c: ~c[3] | (c[0].alive & (c[0].vertex < max_vertices))  # noqa: E731
        acc0 = jnp.zeros(len(HEALTH), jnp.float32)
        ph, tl, _, _, acc = jax.lax.while_loop(live, body, (ph0, tl, mem0, jnp.bool_(False), acc0))
        edge = x["row"].edge  # a boundary row is not a photon: no health (``lumen.record.EdgeRow``)
        rec = dict(vertices=ph.vertex, health=_photon_health(acc, ph, w0 if edge is None else
                                                             jnp.where(edge.on, 0.0, w0)))  # fmt: skip
        if model.analog:
            a = ph.analog
            rec = (
                rec
                | dict(sensor=a.sensor, time=a.time, lam=a.lam, scale=a.scale)
                | {f: getattr(a, f) for f in ("pos", "dir", "normal", "gen") if getattr(a, f) is not None}
            )
        return tl, rec

    xs = dict(row=rows, id=jnp.arange(n, dtype=jnp.int32)) | ({} if analog is None else {"k": analog})
    opts = dict(outputs=outputs, max_steps=max_vertices + 1, backend=name,
                schedule=SCHEDULE, in_axes=(0, None))  # fmt: skip
    r = tm.vmap(item, **opts)(xs, (ops, key, first_id), n_active=n_active)
    programs = tm.history()["programs"]
    _refuse_closed_over(programs[-1]["closed_over_floats"] if programs else [])
    per_item = dict(r.per_item)
    sums = {k: v for k, v in r.outputs.items() if k != RECORDS} | _health_sums(per_item.pop("health"), name)
    return Traced(dict(r.outputs[RECORDS]), r.stats["appended"][RECORDS], r.stats["records_dropped"][RECORDS],
                  r.stats["records_mismatch"][RECORDS], sums, per_item,
                  r.stats.get(OVERFLOW, jnp.int32(0)))  # fmt: skip


def absolute(dep, w0):
    """Return a Deposit with its weights (``DEPOSIT_WEIGHTS``) times the row weight ``w0``, as the emits add them."""
    return dep._replace(**{k: getattr(dep, k) * w0 for k in DEPOSIT_WEIGHTS if getattr(dep, k) is not None})


# ------------------------------------------------------------------------------------------------- deposit records
def record_fields(local: tuple, labelled: bool) -> tuple:
    """Return the deposit record's fields ((name, dtype), ...) of a run carrying the Deposit fields ``local``
    (``Model.local``) and, when ``labelled``, the emission label: sensor, q (relative to the row weight), the row
    weight w0, time, lam, the photon's id in the run, then the label and each carried field (a vector by
    component)."""
    f = [("sensor", jnp.int32), ("q", jnp.float32), ("w0", jnp.float32), ("time", jnp.float32),
         ("lam", jnp.float32), ("photon", jnp.int32)]  # fmt: skip
    f += [("label", DEPOSIT_FIELDS["label"][1])] if labelled else []
    for k in sorted(local):
        shape, dtype = DEPOSIT_FIELDS[k]
        f += [(f"{k}{i}", dtype) for i in range(shape[0])] if shape else [(k, dtype)]
    return tuple(f)


def record(dep, w0, photon, fields) -> dict:
    """Return the record of one step's Deposit (its weights relative to the row weight ``w0``) of photon ``photon``."""
    return encode(lambda k: w0 if k == "w0" else photon if k == "photon" else getattr(dep, k), fields)


DEFAULTS = {"inv_an": 1.0}  # a record field a photon list may leave out: its value (else 0)


def encode(value, fields) -> dict:
    """Return a record ({field: array}, ``record_fields``) from ``value(name)``, a deposit field's value (a vector's
    last axis its components); the one encoding of the photon loop's records and of a photon list's
    (``lumen.readout.grid.from_photons``)."""
    out = {}
    for k, d in fields:
        if k[-1].isdigit() and k[:-1] in VECTOR_FIELDS:  # a 3-vector: a record field per component
            v = value(k[:-1])[..., int(k[-1])]
        else:
            v = value(k)
        out[k] = jnp.asarray(v, d)
    return out


class Record(NamedTuple):
    """A deposit record as the readout's emits read it (the Deposit's fields of the record, each scalar or None)."""

    sensor: jax.Array
    q: jax.Array
    time: jax.Array
    lam: jax.Array
    label: jax.Array | None = None
    pos: jax.Array | None = None
    dir: jax.Array | None = None
    normal: jax.Array | None = None
    gen: jax.Array | None = None
    inv_an: jax.Array | None = None


def deposit(rec: dict) -> Record:
    """Return the Record of one record's fields ({field: scalar}, ``record_fields``)."""
    vec = {k: jnp.stack([rec[f"{k}{i}"] for i in range(3)]) for k in VECTOR_FIELDS if f"{k}0" in rec}
    one = {k: rec[k] for k in ("label", "gen", "inv_an") if k in rec}
    return Record(rec["sensor"], rec["q"], rec["time"], rec["lam"], **one, **vec)


def _rebuild(static, rec, n, weights):
    readout, backend, part = static
    readout = readout()
    name = resolve_backend(backend)[0]
    mine = set(_moment_names(readout, rec, weights))
    outputs = {k: tm.Sum((cells,), fixed_point=exact) for k, (cells, exact) in readout.outputs().items()
               if (k in mine) == (part == "moments")}  # fmt: skip
    size = rec["sensor"].shape[0]
    nn = jnp.minimum(n, size)
    if part == "moments":  # one item per record slot, the records a broadcast operand: it reads its photon's others

        def item(tl, i, b):
            for k, c, v in _moment_adds(readout, b[1], nn, i, b[0]):
                tl = tl.add(k, c, v)
            return tl

        res = tm.vmap(item, outputs=outputs, in_axes=(0, None), backend=name)(jnp.arange(size, dtype=jnp.int32),
                                                                              (weights, rec), n_active=nn)  # fmt: skip
        return dict(res.outputs), res.stats.get(OVERFLOW, jnp.int32(0))

    def item(tl, r, b):
        dep = deposit(r)
        for k, c, v in readout.emits(dep, b):
            tl = tl.add(k, c, v * r["w0"])  # formed as the photon loop formed its emits: (value) x row weight
        return tl

    res = tm.vmap(item, outputs=outputs, in_axes=(0, None), backend=name)(rec, weights, n_active=nn)
    return dict(res.outputs), res.stats.get(OVERFLOW, jnp.int32(0))


def _moment_names(readout, rec, weights) -> list:
    """Return the readout's moment outputs (``readout.moments``' names; none without)."""
    if readout.moments is None:
        return []
    dep = deposit({k: jnp.zeros((), v.dtype) for k, v in rec.items()})
    return [k for k, _, _ in readout.moments(dep, weights)]


def _moment_adds(readout, rec, nn, i, weights) -> list:
    """Return the squares of the (photon, cell) sums of the moment outputs that record i leads.

    A record leads a (photon, cell) of a moment output when no earlier record of its photon, and no earlier add of
    its own, adds to that cell (the records are in (photon, step) order, so the photon's records are its
    neighbours). The leader sums the photon's adds to the cell (each times its record's row weight) in order, its own
    and its later records', in float32, and adds the square.
    """

    def moment_adds(j):  # record j's moment adds, each times its row weight
        rj = {k: v[j] for k, v in rec.items()}
        return [(k, jnp.asarray(c, jnp.int32), jnp.asarray(v, jnp.float32) * rj["w0"])
                for k, c, v in readout.moments(deposit(rj), weights)]  # fmt: skip

    mine = moment_adds(i)

    def joined(adds, a, into):  # ``into`` plus the adds of ``adds`` to add a's cell, in order
        k, c, _ = mine[a]
        for kb, cb, vb in adds:
            if kb == k:
                into = into + jnp.where((cb == c) & (c >= 0), vb, 0.0)
        return into

    def met(adds, a, into):  # ``into``, or whether one of ``adds`` adds to add a's cell
        k, c, _ = mine[a]
        for kb, cb, _ in adds:
            if kb == k:
                into = into | ((cb == c) & (c >= 0))
        return into

    x = [joined(mine[a + 1 :], a, mine[a][2]) for a in range(len(mine))]  # its own later adds to the cell
    dup = [met(mine[:a], a, jnp.bool_(False)) for a in range(len(mine))]  # an own earlier add leads it
    photon, size = rec["photon"][i], rec["sensor"].shape[0]
    ours = lambda j: rec["photon"][jnp.clip(j, 0, size - 1)] == photon  # noqa: E731

    def earlier(c):  # an earlier record of the photon: does it add to record i's cells?
        mj = moment_adds(c[0])
        return c[0] - 1, tuple(met(mj, a, d) for a, d in enumerate(c[1]))

    def later(c):  # a later record of the photon: its adds to record i's cells, in order
        mj = moment_adds(c[0])
        return c[0] + 1, tuple(joined(mj, a, xa) for a, xa in enumerate(c[1]))

    _, dup = jax.lax.while_loop(lambda c: (c[0] >= 0) & ours(c[0]), earlier, (i - 1, tuple(dup)))
    _, x = jax.lax.while_loop(lambda c: (c[0] < nn) & ours(c[0]), later, (i + 1, tuple(x)))
    return [(k, jnp.where(d, -1, c), v * v) for (k, c, _), v, d in zip(mine, x, dup, strict=True)]


_REBUILD = jax.jit(_rebuild, static_argnums=0)


def rebuild(readout, records, n, weights=(), *, backend="auto"):
    """Return (the readout's outputs {name: cells}, their exact sums' NaN cells) built from deposit records.

    ``readout``: ``emits(dep, weights)`` the (output, cell, value) adds of one record (``Record``), ``outputs()``
    {name: (cells, exact)} and ``moments(dep, weights)`` (None: none) the adds whose per-photon sums are squared
    (``lumen.readout.fill``); ``records``: a run's records (``trace``), the first ``n`` of them filled, in (photon,
    step) order; ``weights``: operands of the emits. One tallymap item per record: each add times the record's row
    weight as the photon loop multiplied its emits, into exact sums, so a cell is the correctly rounded float32 of the
    exact sum of the same float32 values whatever the order; derivatives through the records' float fields and the
    weights. A moment output's cell is sum_i x_i^2 over the photons, x_i photon i's adds to it summed over its
    records (float32, in order) before the square (``_moment_adds``), into the same exact sums: a photon's records
    are in one launch, so the moments of several launches add. The moments are a launch of their own on the records
    without a derivative (``stop_gradient``): a moment is no gradient's error, and the differentiated launch carries
    none of their work.
    """
    weights = tuple(jnp.asarray(w, jnp.float32) for w in weights)
    n = jnp.asarray(n, jnp.int32)
    held = Static(readout)  # the readout by its structure (``lumen._core.static``)
    out, nan = on_device(backend, lambda *a: _REBUILD((held, backend, "emits"), *a), records, n, weights)
    if readout.moments is not None:  # a launch of their own, on the records without a derivative: no derived kernel
        still = jax.tree_util.tree_map(jax.lax.stop_gradient, (records, weights))
        mo, mnan = on_device(backend, lambda *a: _REBUILD((held, backend, "moments"), *a), still[0], n, still[1])
        out, nan = out | mo, nan + mnan
    return out, nan


class RecordsUnknown(ValueError):  # noqa: N818 -- the documented error catalogue's name
    """A launch under jax.jit or jax.vmap whose deposit records cannot have a single slot in the device's memory."""


class RecordsOverflow(RuntimeError):  # noqa: N818 -- the documented error catalogue's name
    """A launch under jax.jit or jax.vmap that appended more deposit records than its static capacity: raised when
    the run executes."""


def _records_output(fields):
    return tm.Records(dict(fields), capacity=1)


# the most record slots a launch has: the largest power of two tallymap's Records capacity takes (int32 slots)
MAX_SLOTS = 1 << tm.max_cells(_records_output((("sensor", jnp.int32),))).bit_length() - 1


def records_room(free: float, fields, derivative: bool, backend, batch: int = 1) -> int:
    """Return the most record slots, a power of two (0: none), whose photon-loop launch at its peak fits ``free``
    bytes, at most ``MAX_SLOTS``: tallymap's statement of a Records output's memory (``tm.max_cells``: the fields,
    the one-pass keys and the canonical copies, a derivative's tangents, the launch's fixed buffers; under jax.vmap
    of ``batch`` members (``batch_size``) one launch at a time, every member's records held)."""
    n = tm.max_cells(_records_output(fields), resolve_backend(backend)[0], "jvp" if derivative else None,
                     memory=max(float(free), 0.0), batch=batch)  # fmt: skip
    return min(1 << n.bit_length() - 1, MAX_SLOTS) if n > 0 else 0


def batch_size(tree) -> int:
    """Return the product of the jax.vmap batch sizes ``tree``'s leaves carry (1 outside jax.vmap), each vmap once: the
    values' and their tangents' (``jax.jacfwd``: one value, a tangent per column)."""
    return max((math.prod(_vmaps(x).values()) for x in jax.tree_util.tree_leaves(tree)), default=1)


def _vmaps(x) -> dict:
    """Return {vmap: size} of every jax.vmap a leaf carries, in its value or its tangents."""
    from jax.interpreters import batching

    if not isinstance(x, jax.core.Tracer):
        return {}
    if isinstance(x, batching.BatchTracer):
        mine = {id(x._trace.tag): x.val.shape[x.batch_dim]} if isinstance(x.batch_dim, int) else {}
        return mine | _vmaps(x.val)
    return _vmaps(getattr(x, "val", getattr(x, "primal", None))) | _vmaps(getattr(x, "tangent", None))


def copies(tree) -> int:
    """Return how many arrays a run of the inputs ``tree`` holds for each of its arrays: one per member of a jax.vmap
    over the values, times (1 + its columns) for each derivative (``jax.jvp``: 2; ``jax.jacfwd`` of T columns: 1 + T,
    the values held once)."""
    values, columns = {}, {}  # {vmap: size} over the values; {derivative: the {vmap: size} of its tangents}

    def visit(x):
        if not isinstance(x, jax.core.Tracer):
            return
        if hasattr(x, "tangent"):
            level = columns.setdefault(id(x._trace), {})
            level |= _vmaps(x.tangent)
            visit(x.primal)
        elif hasattr(x, "val"):
            inner = _vmaps(x.val)
            values.update({k: n for k, n in _vmaps(x).items() if k not in inner})  # its own vmap
            visit(x.val)

    for leaf in jax.tree_util.tree_leaves(tree):
        visit(leaf)
    each = (1 + math.prod(n for k, n in level.items() if k not in values) for level in columns.values())
    return math.prod(values.values()) * math.prod(each)


def overflow(appended, dropped, slots: int) -> tuple[bool, int | None]:
    """Return (whether a launch with values overflowed its ``slots``, the slots its records need: None when no count
    the slots can hold reports it). tallymap's ``appended`` is exact up to 2^31 - 1 and saturates there (int64 under
    x64), and ``records_dropped`` counts what the slots missed: a drop and a count past the slots are each an
    overflow, and a need past ``MAX_SLOTS`` is none a launch can have. A drop within a count the slots hold is
    tallymap contradicting itself: refused (RuntimeError), never guessed at."""
    a, d = int(appended), int(dropped)
    if 0 <= a <= slots:
        if d:
            raise RuntimeError(f"tallymap reports {d} deposit records dropped by a launch that appended {a}, within "
                               f"its {slots} slots: the counts disagree (a tallymap bug; report it)")  # fmt: skip
        return False, slots
    if a < 0 or a > MAX_SLOTS:  # a wrapped count, or more than any launch holds: no size is known
        return True, None
    return True, bucket(a)


def guard(t, slots: int, chunk: int) -> None:
    """Refuse, when the run executes, a traced launch ``t`` (``Traced``) that appended more records than its ``slots``:
    its outputs are already poisoned (NaN, ``health.records_dropped``); this makes it an error under jax.jit, jax.vmap
    and their derivatives alike (a host callback: the count reaches the host only once the launch has run)."""

    def refuse(appended, dropped):  # (under jax.vmap, the batch's arrays)
        if int(np.max(dropped)) > 0:
            need = int(np.max(appended))
            below = chunk * slots // max(need, 1)
            raise RecordsOverflow(f"a launch appended {need} deposit records, over its {slots} slots: give "
                                  f"records={need} (or more), or a chunk below {below}")  # fmt: skip

    jax.debug.callback(refuse, t.count, t.dropped)


def trace(model, ops, rows, key, *, fields, capacity, max_vertices=MAX_VERTICES, diagnostics=(),  # noqa: PLR0913 -- the launch's operands and options
          backend="auto", first_id=0, n_active=None, analog=None):  # fmt: skip
    """Return the Traced photons ``rows`` (a ``lumen.record.Photons`` batch) under ``key`` (raw key data): their
    deposit records (``record_fields``: ``fields``), the health and each photon's report.

    ``capacity``: the record slots (``lumen._memory.capacity``), in one jitted loop: tallymap's count and fill passes
    in one program. (tallymap's counted launch, the fill at the count's own power of two after the count reached the
    host, traces the item again at every launch: SK, 2^16 photons, 3.0 s against 1.3 s on the CPU; decisions.md,
    "Memory".) The operands are ``ops``, the key, ``first_id`` and ``n_active`` (only rows i < n_active run): changing
    a value never recompiles, and a loop that closes over a float array is refused (``ClosedOverValues``).
    ``analog`` (N,): the rows' analog weights, given exactly when ``model.analog`` (truth rows).
    """
    cap = int(capacity)
    # the model and the diagnostics by their structures (``lumen._core.static``): a reload, or a diagnostic built
    # afresh, of the same structure compiles nothing and leaves nothing behind
    static = (model.static, int(max_vertices), tuple(Static(dg) for dg in diagnostics), backend, tuple(fields), cap)
    if int(max_vertices) < 1:
        raise ValueError(f"max_vertices must be >= 1, got {max_vertices}")
    check_device(backend)
    if (analog is None) == model.analog:
        raise ValueError(
            "run: give the rows' analog weights (analog=) exactly when the model carries the analog photon"
        )
    first = jnp.asarray(first_id, jnp.int32)
    moving = model.step.moving_source
    cone = moving and rows.chain is not None  # a sharp cone's rows: the method holds them through (place, azimuth)
    rows = rows._replace(x=rows.x if moving else _START(rows.x), d=rows.d if cone else _DIRECTION(rows.d))
    return on_device(backend, lambda *a: _LOOP(static, *a), ops, rows, key, first, n_active, analog)


# a tangent on where the photons start is differentiated only by the moving-source method (a step compiled with it,
# ``lumen.transport.moving_source``, which holds every vertex): the plain step's pathwise derivative of a moving start
# misses every edge a sliding path crosses; a tangent on their directions by neither, except a sharp cone's (its
# direction a function of its axis and its drawn azimuth: the method's chain on place and azimuth, ``Photons.chain``)
_START = refusing(
    "run: a tangent on the photons' start positions reaches a photon step without the moving-source "
    "method (its pathwise derivative misses every edge a sliding path crosses): take a source-position "
    "derivative with lumen.simulate (docs/explanation/position-derivatives.md)"
)
_DIRECTION = refusing(
    "run: a tangent on the photons' start directions is not available (moving a direction slides "
    "every path: docs/explanation/position-derivatives.md)"
)


class Traced(NamedTuple):
    """A launch's deposit records ({field: (capacity,)}, ``record_fields``, in (photon, step) order, ``count`` of them;
    ``dropped`` past the capacity, ``mismatch`` photons whose count and fill passes differ: either poisons every float
    output), its sums ({name: cells}: the health, "truncated", the diagnostics'), ``per_item`` and ``overflow``."""

    records: dict
    count: jax.Array
    dropped: jax.Array
    mismatch: jax.Array
    sums: dict
    per_item: dict
    overflow: jax.Array


_LOOP = jax.jit(_loop, static_argnums=0)

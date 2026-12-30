"""Every memory statement the run's plan is built from bounds what XLA holds (lumen._memory).

A readout stage runs as one block when the bytes its plan allows it (``lumen.readout.detection.rows_map``: its share of
the free bytes) hold its rows: at the least free bytes that do, XLA's compiled working memory of the stage
(``memory_analysis().temp_size_in_bytes``) is within that share, for a value, a jvp and a gradient alike. On the CPU
here; the GPU's tier runs the same test on a GPU (tests/physics/test_memory_gpu.py).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import readout_toys as toys

from lumen import _memory
from lumen import readout as rd
from lumen.readout import detection

S = 50  # sensors: the toy's 75 photons each, a few dozen hits


TABLE = dict(form="table", edges_ns=[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
             pdf=[0.064, 0.30, 0.25, 0.15, 0.10, 0.06, 0.04, 0.036])  # fmt: skip


def _setup(spread="gaussian"):
    tts = (
        TABLE if spread == "table" else toys.toy_set()["tts"]
    )  # a table: the linear split, nodes at a sixteenth of a bin
    m = toys.model(tts=tts, delay=dict(form="table", edges_ns=[0.0, 1.0, 2.0, 4.0], pdf=[0.5, 0.3, 0.2]))
    h = toys.hist(m, n=75 * S, n_sensors=S, t0=30.0, spread=2.0)
    p = {k: jnp.asarray(v, jnp.float32) for k, v in toys.params(m, n_sensors=S).items()}
    ev = rd.sample(h, {k: np.asarray(v) for k, v in p.items()}, seed=3)
    return h, p, ev.hits  # (sample returns its hits as Hits)


STAGES = {
    "masses": lambda h, d: lambda q: detection.masses(h, detection.values(h, q))[0],
    "pe_density": lambda h, d: lambda q: rd.pe_density(h, q).rate,
    "expected_hits": lambda h, d: lambda q: rd.expected_hits(h, q).p_hit,
    "hits_nll": lambda h, d: lambda q: rd.hits_nll(rd.expected_hits(h, q), d),
    "expected_waveform": lambda h, d: lambda q: rd.expected_waveform(h, q).mean,
}


def _least_free(g, p, monkeypatch):
    """Return the least free bytes at which every ``rows_map`` call of the stage ``g`` runs as one block."""
    calls, real = [], detection.rows_map

    def whole(f, n, row_bytes, out_row_bytes=0.0):
        lo, hi = 0.0, 1e15  # the least free bytes whose plan is one block, by bisection on the plan itself
        while hi - lo > 1e-6 * hi:
            mid = 0.5 * (lo + hi)
            monkeypatch.setattr(_memory, "free", lambda backend, mid=mid: mid)
            one = []
            real(lambda s, b: one.append(b) or jnp.zeros((b,)), n, row_bytes, out_row_bytes)
            lo, hi = (lo, mid) if one == [n] else (mid, hi)
        calls.append(hi)
        monkeypatch.setattr(_memory, "free", lambda backend: 1e15)
        return real(f, n, row_bytes, out_row_bytes)

    for mod in ("detection", "waveform", "hits"):
        monkeypatch.setattr(f"lumen.readout.{mod}.rows_map", whole)
    jax.eval_shape(g, p)
    monkeypatch.undo()
    return max(calls)


@pytest.mark.parametrize("spread", ["gaussian", "table"])
@pytest.mark.parametrize("stage", list(STAGES))
def test_a_readout_stage_s_plan_holds_its_value_and_derivatives(stage, spread, monkeypatch):
    h, p, data = _setup(spread)
    g = STAGES[stage](h, data)
    share = _memory.share(_least_free(g, p, monkeypatch), 0.0, _memory.split("auto"))
    key = "sensors/pmt/tts/sigma" if spread == "gaussian" else "sensors/pmt/t_offset"
    tangent = {k: jnp.ones_like(v) if k == key else jnp.zeros_like(v) for k, v in p.items()}
    modes = {"value": g, "jvp": lambda q: jax.jvp(g, (q,), (tangent,)), "grad": jax.grad(lambda q: jnp.sum(g(q)))}
    for mode, f in modes.items():
        temp = jax.jit(f).lower(p).compile().memory_analysis().temp_size_in_bytes
        assert temp <= share, f"{stage} {mode}: XLA holds {temp / 1e6:.2f} MB, the plan allows {share / 1e6:.2f} MB"


def test_the_members_a_run_holds_are_counted_in_its_values_and_tangents():
    """``batch_size``: each jax.vmap once, a ``jax.jacfwd``'s columns too (one value, a tangent per column: a plan for
    one column asked a Super-K run of 13 for 21 GB of an 11 GB card)."""
    from lumen.run import batch_size

    seen = []

    def f(x):
        seen.append(batch_size([x]))
        return jnp.sum(x**2)

    x, xs = jnp.ones(5), jnp.ones((3, 5))
    for g, a in ((f, x), (jax.grad(f), x), (jax.jacfwd(f), x), (jax.vmap(f), xs), (jax.vmap(jax.jacfwd(f)), xs)):
        g(a)
    assert seen == [1, 1, 5, 3, 15]


def test_the_copies_a_run_holds_count_its_values_once_per_derivative():
    """``copies``: a derivative's columns beside one copy of the values (``jax.jacfwd`` of 5: 6 copies, not 10), every
    member of a jax.vmap over the values with its own, a derivative of a derivative the product; a jax.vmap over one
    input counts though another carries the tangent."""
    from lumen.run import copies

    seen = []

    def f(x, y=0.0):
        seen.append(copies([x, y]))
        return jnp.sum(x**3) + y

    x, xs = jnp.ones(5), jnp.ones((3, 5))
    f(x)
    jax.grad(f)(x)
    jax.jacfwd(f)(x)
    jax.vmap(f)(xs)
    jax.vmap(jax.jacfwd(f))(xs)
    jax.jacfwd(jax.jacfwd(f))(x)
    jax.vmap(jax.jacfwd(f), in_axes=(None, 0))(x, jnp.ones(3))
    assert seen == [1, 2, 6, 3, 18, 36, 18]

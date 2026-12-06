"""The run's memory on the GPU (lumen._memory): its statements hold what XLA's GPU compile holds, and a run at the
edge of a GPU's pool runs within its plan or is refused before it starts.

A readout stage's plan holds what XLA's GPU compile holds, for a value, a jvp and a gradient (tests/unit/test_memory.py,
on the GPU: XLA's GPU buffers differ from its CPU's). A run at the edge: the unit tier's two-group toy in a fresh
process whose JAX pool is about ``LIMIT`` bytes (``XLA_PYTHON_CLIENT_MEM_FRACTION``; this file is also the driver
that process runs), with more and more events (``simulate(events=)``: cells per event) up to the most the plan
admits: each run runs within the free bytes it was planned from (JAX's ``peak_bytes_in_use`` above the bytes in use
before it), and the first it does not admit is refused before any launch (MemoryError, ``RecordsUnknown``), never by
the device's out-of-memory error. (With the toy's two sensors the record slots beside the readout's least launch bind
first; a run whose end binds, Super-K gated to 9 us on an A100, is measured in docs/dev/decisions.md, 32.)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "unit"))  # the unit tier's toys and stage table
import test_memory

LIMIT = 1.5e9  # the child's pool: a few hundred MB of cells, far below any GPU's memory
GATE = (0.0, 1e5)  # ns: 5.6 MB of the toy's cells per event (its two sensors), within float32's time resolution
N = 4096  # photons, one per row


@pytest.mark.parametrize("spread", ["gaussian", "table"])
@pytest.mark.parametrize("stage", list(test_memory.STAGES))
def test_a_readout_stage_s_plan_holds_its_gpu_value_and_derivatives(stage, spread, monkeypatch):
    test_memory.test_a_readout_stage_s_plan_holds_its_value_and_derivatives(stage, spread, monkeypatch)


def _drive(det_path, out):
    """One process at a pool of about LIMIT bytes: runs of more and more events until the plan refuses one, each
    within its plan or refused before it starts (a MemoryError or RecordsUnknown, before any launch)."""
    import numpy as np

    import lumen
    from lumen import _memory, sources
    from lumen.run import RecordsUnknown

    det = lumen.load(det_path)
    stats = jax.devices()[0].memory_stats

    def run(events):  # one photon per row, row i in event i % events; its peak above the bytes in use before it
        src = sources.Point(np.tile((0.0, 0.0, 0.3), (N, 1)), n_photons=1.0, lam=400.0, label=np.arange(N) % events)
        free = _memory.free("auto")
        try:
            light = lumen.simulate(det, src, seed=3, gate=GATE, events=events)  # (compiles; the slots it needs)
            before = stats()["bytes_in_use"]
            jax.block_until_ready(lumen.simulate(det, src, seed=3, gate=GATE, events=events).arrivals)
        except (MemoryError, RecordsUnknown) as err:  # refused by the plan (any other error fails the test)
            return {"events": events, "refused": f"{type(err).__name__}: {str(err)[:200]}"}
        del light
        return {"events": events, "free": free, "peak": stats()["peak_bytes_in_use"] - before}

    runs = [run(1)]
    while "refused" not in runs[-1]:  # doubled until refused, then bisected between the last run and the refusal
        runs.append(run(2 * runs[-1]["events"]))
    lo, hi = runs[-2]["events"], runs[-1]["events"]
    while hi - lo > 1:
        runs.append(run((lo + hi) // 2))
        lo, hi = (runs[-1]["events"], hi) if "refused" not in runs[-1] else (lo, runs[-1]["events"])
    Path(out).write_text(json.dumps({"limit": stats()["bytes_limit"], "runs": runs, "most": lo}))


def test_a_run_at_the_edge_of_a_gpu_pool_runs_within_its_plan_or_is_refused(tmp_path):
    from test_api import _two_groups

    stats = jax.devices()[0].memory_stats()
    mine = os.environ  # noqa: TID251 -- JAX's own variable (this process's pool, to size the child's) and the child's environment
    fraction = float(mine.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75"))
    env = dict(mine, XLA_PYTHON_CLIENT_MEM_FRACTION=f"{LIMIT * fraction / stats['bytes_limit']:.5f}")
    out = tmp_path / "edge.json"
    r = subprocess.run([sys.executable, __file__, str(_two_groups(tmp_path)), str(out)], env=env, capture_output=True,
                       text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(out.read_text())
    ran = [x for x in got["runs"] if "peak" in x]
    assert ran and any("refused" in x for x in got["runs"]), got  # the edge was reached: runs, then a refusal
    assert all(x["peak"] <= x["free"] for x in ran), got  # each within the free bytes it was planned from


if __name__ == "__main__":
    _drive(sys.argv[1], sys.argv[2])

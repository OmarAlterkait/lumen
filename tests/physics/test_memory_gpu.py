"""A readout stage's plan holds what XLA's GPU compile holds, for a value, a jvp and a gradient
(tests/unit/test_memory.py, on the GPU: XLA's GPU buffers differ from its CPU's)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "unit"))  # the unit tier's toys and stage table
import test_memory


@pytest.mark.parametrize("stage", list(test_memory.STAGES))
def test_a_readout_stage_s_plan_holds_its_gpu_value_and_derivatives(stage, monkeypatch):
    test_memory.test_a_readout_stage_s_plan_holds_its_value_and_derivatives(stage, monkeypatch)

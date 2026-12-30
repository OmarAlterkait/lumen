"""The unit tier's fixtures: the navigator toys, built once per session."""

import gc
import os
from pathlib import Path

import jax
import nav_toys
import pytest

HELD = 2e9  # bytes


@pytest.fixture(scope="session")
def toys():
    """Return the session's toy builder: toys(name) -> (scene, navigator), cached (read only)."""
    return nav_toys.toy


@pytest.fixture(autouse=True)
def _release_compiled():
    """Release the compiled functions a worker keeps once it holds over 2 GB: its share of a 16 GB runner's 4 workers,
    with room for one test's own peak."""
    yield
    held = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    if held > HELD:
        jax.clear_caches()
        gc.collect()

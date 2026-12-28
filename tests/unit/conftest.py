"""The unit tier's fixtures: the navigator toys, built once per session."""

import jax
import nav_toys
import pytest


@pytest.fixture(scope="session")
def toys():
    """Return the session's toy builder: toys(name) -> (scene, navigator), cached (read only)."""
    return nav_toys.toy


@pytest.fixture(scope="module", autouse=True)
def _release_compiled():
    """Release a file's compiled functions at its end: kept, a worker's grow past a runner's 16 GB / 4."""
    yield
    jax.clear_caches()

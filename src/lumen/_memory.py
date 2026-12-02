"""The run's device memory: one plan, from the bytes free and the bytes each part states.

    free = _memory.free(backend)                  # the device's bytes free now
    room = _memory.share(free, kept)              # what one launch may take beside the ``kept`` bytes

Every memory decision of a run is this one rule applied to stated byte counts:

- ``free``: what JAX's allocator can still give on the run's device, a GPU's limit less the bytes in use
  (``bytes_limit - bytes_in_use``: the caller's arrays and the run's own count against it), else the host's available
  memory (``lumen._env.host_available``).
- the bytes each part states: tallymap's for its launches (``lumen.run.records_room``: a photon loop's records at its
  peak, ``lumen.run.readout_bytes``: a readout launch's exact cells), lumen's arrays from their shapes (the readout's
  float32 cells, a launch's held records, a readout stage's rows).
- ``share``: a launch's buffers take at most half of what is free beside the arrays the run keeps (``SHARE``). The
  arrays a run keeps between launches (its cells, a launch's records) are allocated between the launches' buffers, so
  the bytes free are not one piece, and XLA asks for a launch's buffers as one allocation (JAX states no largest free
  piece). Half leaves room for every split the kept arrays can make of it: Hyper-K's outer detector on an A100 at
  memory fraction 0.8 asked for a 25.31 GB readout buffer with 28.48 GB free whose largest piece was 25.22 GB. The
  other half also holds what XLA keeps beside a launch's stated buffers (a readout stage's temporaries, FFT work
  areas, a derivative's tangents).

The plan is the same for the same free bytes and the same inputs: no allocation is tried, nothing is remembered
between runs. A part that does not fit raises MemoryError with the bytes it needed.
"""

from __future__ import annotations

SHARE = 2  # a launch's buffers take at most 1/SHARE of the bytes free beside what the run keeps (the docstring)


def free(backend) -> float:
    """Return the bytes free on the run's device now: a GPU's limit less the bytes in use (JAX's memory statistics;
    the "xla" backend runs where JAX places it), else the host's available memory (``lumen._env.host_available``)."""  # noqa: D205, D209
    import jax

    from lumen import _env
    from lumen.run import _jax_on_cpu

    if backend != "cpu" and not _jax_on_cpu():
        stats = jax.devices()[0].memory_stats() or {}
        if "bytes_limit" in stats:
            return float(stats["bytes_limit"] - stats.get("bytes_in_use", 0))
    return _env.host_available()


def free_note(backend) -> str:
    """Return what ``free`` read, for an error message: a GPU's limit and bytes in use, else the host's numbers
    (``lumen._env.host_note``)."""  # noqa: D205, D209
    import jax

    from lumen import _env
    from lumen.run import _jax_on_cpu

    if backend != "cpu" and not _jax_on_cpu():
        stats = jax.devices()[0].memory_stats() or {}
        if "bytes_limit" in stats:
            return (f"device limit {stats['bytes_limit'] / 1e9:.2f} GB, "
                    f"{stats.get('bytes_in_use', 0) / 1e9:.2f} GB in use")  # fmt: skip
    return _env.host_note()


def share(free_bytes: float, kept: float = 0.0) -> float:
    """Return the bytes one launch may take: 1/``SHARE`` of ``free_bytes`` less the ``kept`` bytes (0 at least)."""
    return max(free_bytes - kept, 0.0) / SHARE

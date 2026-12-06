"""The run's device memory: one plan, from the bytes free and the bytes each part states.

    plan = _memory.Plan.start(backend, kept, least, slot_bytes, records)   # one read of the free bytes per run
    size = plan.photons(size0, row_bytes)        # photons per launch: halved until their rows fit
    slots = plan.slots(rows_bytes)               # the most record slots a launch beside its rows may have
    budget = plan.readout(held)                  # the bytes one readout launch may take beside a launch's records
    nb = _memory.pieces(n, most)                 # a power of two of equal pieces of at most ``most`` units each

Every count a run decides (photons per launch, record slots, readout blocks of sensors, a readout stage's blocks of
rows) is decided here, from three things:

- ``free``: what JAX's allocator can still give on the run's device, a GPU's limit less the bytes in use
  (``bytes_limit - bytes_in_use``: the caller's arrays and the run's own count against it), else the host's available
  memory (``lumen._env.host_available``). Read once per run (``Plan.start``): every launch of a run is planned from the
  same number, so the plan of a run is the same whatever its earlier launches left behind.
- the bytes each part states, all upper bounds of what it holds, tested against XLA's compiled memory analysis and
  measured peaks: tallymap's for its launches (``lumen.run.records_room``: a photon loop's records at its peak,
  ``lumen.run.readout_bytes``: a readout launch's exact cells), lumen's arrays from their shapes (the readout's float32
  cells, a launch's rows and held records), and each readout stage's rows (``lumen.readout.detection.rows_map``). Each
  is counted once per copy the run holds: a derivative's tangents with the values, every jax.vmap member.
- ``share``: what one launch may take of the bytes free beside the arrays the run keeps across it (its float32 cells,
  a launch's rows or held records): all of them on the host, 1/``SHARE`` of them in a GPU's pool (``split``). JAX's
  GPU allocator gives a launch's buffers from one pool, as one allocation, and the kept arrays sit between the
  launches' freed buffers, so the bytes free there are not one piece (JAX states no largest free piece; measured:
  Hyper-K's outer detector on an A100 at memory fraction 0.8 asked for a 25.31 GB readout buffer with 28.48 GB free
  whose largest piece was 25.22 GB). Half leaves room for the split one kept array makes. The host has no pool (the
  CPU's buffers come from the operating system, page by page): a CPU launch planned at all of its free bytes ran
  within them (docs/dev/decisions.md, 32).

The plan is the same for the same free bytes and the same inputs: no allocation is tried. One thing is kept between
runs: the record slots a launch of a detector and shape needed (``lumen.api._SLOTS``), the first guess of a later
run's launch of that shape, since a launch past its slots runs again (decisions.md, 32). A part that does not
fit raises MemoryError with the bytes it needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

SHARE = 2  # in a GPU's pool a launch's buffers take at most 1/SHARE of the bytes free beside what the run keeps


def _pool(backend) -> dict | None:
    """Return the memory statistics of the JAX device pool the run's launches allocate from (a GPU's: JAX's allocator
    reserves it), or None where they allocate from the host (the CPU: no pool, no statistics)."""
    import jax

    from lumen.run import _jax_on_cpu

    if backend == "cpu" or _jax_on_cpu():
        return None
    stats = jax.devices()[0].memory_stats() or {}
    return stats if "bytes_limit" in stats else None


def free(backend) -> float:
    """Return the bytes free on the run's device now: a GPU's limit less the bytes in use (JAX's memory statistics;
    the "xla" backend runs where JAX places it), else the host's available memory (``lumen._env.host_available``)."""
    from lumen import _env

    stats = _pool(backend)
    return _env.host_available() if stats is None else float(stats["bytes_limit"] - stats.get("bytes_in_use", 0))


def free_note(backend) -> str:
    """Return what ``free`` read, for an error message: a GPU's limit and bytes in use, else the host's numbers
    (``lumen._env.host_note``)."""
    from lumen import _env

    stats = _pool(backend)
    if stats is None:
        return _env.host_note()
    return f"device limit {stats['bytes_limit'] / 1e9:.2f} GB, {stats.get('bytes_in_use', 0) / 1e9:.2f} GB in use"


def split(backend) -> int:
    """Return the share of the free bytes one launch may take, as its divisor: ``SHARE`` in a device pool (``_pool``),
    1 on the host."""
    return SHARE if _pool(backend) is not None else 1


def share(free_bytes: float, kept: float = 0.0, parts: int = SHARE) -> float:
    """Return the bytes one launch may take: 1/``parts`` (``split``) of ``free_bytes`` less the ``kept`` bytes (0 at
    least)."""
    return max(free_bytes - kept, 0.0) / parts


def floor2(n: float) -> int:
    """Return the largest power of two at or below ``n`` (0 below 1)."""
    return 1 << int(n).bit_length() - 1 if n >= 1 else 0


def pieces(n: int, most: int) -> int:
    """Return how many equal pieces ``n`` units run in, each at most ``most`` units: a power of two (or n, one unit
    each), so one piece size serves every ``most`` within a factor of two (no new compile). MemoryError below one
    unit."""
    if most < 1:
        raise MemoryError("not one unit fits")
    return min(1 << (-(-n // most) - 1).bit_length(), max(n, 1))


@dataclass(frozen=True)
class Plan:
    """A run's memory: the bytes ``free`` when it started, the bytes it ``kept`` across its launches (its float32
    cells), the bytes of its ``least`` readout launch, the bytes one record slot holds after its launch
    (``slot_bytes``), tallymap's statement of the records (``records``: a launch's room in bytes -> the most slots
    it holds), and the bytes of the run's ``end`` (its histograms, built from the kept cells beside them)."""

    free: float
    kept: float
    least: float
    slot_bytes: float
    records: Callable[[float], int]
    backend: str
    parts: int  # (``split``)
    end: float = 0.0

    @classmethod
    def start(cls, backend, kept: float, least: float, slot_bytes: float, records, end: float = 0.0) -> Plan:
        """Return the plan of a run (one read of ``free``). MemoryError when the run's ``end`` does not fit its share
        beside the kept cells: its histograms (``lumen.readout.fill.histograms``: a copy of the groups' cells, in their
        shapes, which XLA cannot alias to the flat cells) are one more allocation in the device's memory, sized as a
        launch is (``share``)."""
        f, parts = free(backend), split(backend)
        if end > share(f, kept, parts):
            more = ("free the device memory other arrays hold (an earlier run's outputs), give JAX more of the device "
                    "(XLA_PYTHON_CLIENT_MEM_FRACTION, docs/howto/install.md)" if _pool(backend) is not None
                    else "free host memory, or run with more")  # fmt: skip
            raise MemoryError(f"the readout's cells need {kept / 1e9:.2f} GB (float32) and the histograms built from "
                              f"them at the run's end {end / 1e9:.2f} GB, over the {share(f, kept, parts) / 1e9:.2f} "
                              f"GB that one launch may take (1/{parts} of the {max(f - kept, 0.0) / 1e9:.2f} GB free "
                              f"beside the cells; {free_note(backend)}): {more}, shorten the readout gates or widen "
                              "the time spreads' declared lower ranges (coarser nodes). The samples and the chunk do "
                              "not change these bytes")  # fmt: skip
        return cls(f, kept, least, slot_bytes, records, backend, parts, end)

    def photons(self, size: int, row_bytes: float) -> int:
        """Return the photons per launch: ``size`` halved until their rows (``row_bytes`` each) fit their share and
        leave a launch at least one record slot (``slots``)."""
        room = share(self.free, self.kept, self.parts)
        while size > 1 and (size * row_bytes > room or self.slots(size * row_bytes) < 1):
            size //= 2
        return size

    def slots(self, rows: float) -> int:
        """Return the most record slots a photon-loop launch beside its ``rows`` bytes may have, a power of two (0:
        none): the launch at its peak (``records``) within its share beside the cells and the rows, and its records,
        once it has run, leaving the readout's least launch its share beside them."""
        loop = self.records(share(self.free, self.kept + rows, self.parts))
        held = (self.free - self.kept - self.parts * self.least) / self.slot_bytes
        return floor2(min(loop, held))

    def readout(self, held: float) -> float:
        """Return the bytes one readout launch may take beside the ``held`` bytes of a launch's records."""
        return share(self.free, self.kept + held, self.parts)

    def note(self, rows: float = 0.0) -> str:
        """Return the numbers a launch's slots were decided from, for an error message."""
        return (f"free {self.free / 1e9:.3f} GB ({free_note(self.backend)}); the run keeps {self.kept / 1e9:.3f} GB "
                f"of cells and {rows / 1e9:.3f} GB of rows beside the launch, its records {self.slot_bytes:.0f} B a "
                f"slot after it beside the readout's least launch of {self.least / 1e9:.3f} GB: "
                f"{self.slots(rows)} slots fit")  # fmt: skip


def capacity(
    room: int, *, rows: int | None = None, counted: int | None = None, records: int | None = None, why=None
) -> int:
    """Return a launch's record slots (a power of two), at most ``room`` (``Plan.slots``).

    ``records`` given (an optional override, e.g. to shrink the memory): its power of two. A run with values (``rows``,
    the launch's rows, given): ``counted``, the slots the run's launches' counts asked for so far (``Traced.count``,
    tallymap's ``stats['appended']``, exact also past the slots; or an earlier run's, ``lumen.api._SLOTS``), else one
    slot per row to start; ``lumen.simulate`` runs a launch whose count exceeds its slots again at the count's power of
    two (its outputs, poisoned, are dropped), or in smaller launches when that does not fit. Under jax.jit or jax.vmap
    (no ``rows``) the count cannot reach the host before the shapes are fixed: ``room`` itself, so nothing that fits the
    launch's share of the memory overflows; the result does not depend on the slots while nothing overflows (the
    records' layout is canonical, the readout's sums exact), and a launch past them is refused when it executes
    (``lumen.run.guard``). MemoryError when ``records`` does not fit; ``RecordsUnknown`` when not one slot does.
    ``why``: a callable returning the numbers ``room`` was decided from (``Plan.note``), stated in either error.
    """
    from lumen.run import RecordsUnknown
    from lumen.sources._base import bucket

    note = (lambda: f" ({why()})") if why is not None else (lambda: "")
    if records is not None:
        slots = bucket(records)
        if slots > room:
            raise MemoryError(f"records={int(records)} need {slots} slots, over the {room} that fit the memory left "
                              f"for them: use a smaller chunk{note()}")  # fmt: skip
        return slots
    if room < 1:
        raise RecordsUnknown("not one deposit record fits the memory left beside the readout: use a smaller chunk "
                             f"(or fewer jax.vmap members){note()}")  # fmt: skip
    if rows is None:
        return int(room)
    return int(min(counted if counted is not None else bucket(rows), room))

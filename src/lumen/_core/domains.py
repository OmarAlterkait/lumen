"""The admissible ranges of lumen's values, by kind, and the one predicate that tests a value against one.

A range is (lo, hi), both ends included unless an end is ``Open`` (that value itself excluded: a speed's 0, a complex
index's real part 0); ``admits`` is the only test of a value against one: the media laws' check of a file's tables
(``lumen.media.laws.validate``), ``Params.set`` and the value checks of every run (``lumen.build.values``) call it,
on NumPy or traced JAX values alike. A value that is not finite (NaN, an infinity) is never admitted, whatever the
range.
"""

import math


class Open(float):
    """A range's end that is not admitted itself (a float: compares, formats and hashes as its value)."""

    def __repr__(self):
        return f"Open({float(self)!r})"


FRACTION = (0.0, 1.0)  # a probability or a share
POSITIVE = (0.0, math.inf)  # a yield, a time constant, an extinction index: 0 admitted
LENGTH = (0.0, math.inf)  # a length: >= 0 (0 is an infinite rate: Geant4 interacts at once, G4VDiscreteProcess)
INDEX = (1.0, math.inf)  # a refractive index
# a complex index's real part (REALRINDEX): any value > 0, a metal's below 1 (Geant4 reads it unchecked; 0 has no
# Fresnel amplitudes)
REAL_INDEX = (Open(0.0), math.inf)
# a law's output
QUANTITIES = {"index": INDEX, "real_index": REAL_INDEX, "length": LENGTH, "fraction": FRACTION, "extinction": POSITIVE}


def admits(xp, v, lo, hi):
    """Return where ``v`` is finite and inside [lo, hi], an ``Open`` end excluded (``xp``: numpy or jax.numpy)."""
    above = v > float(lo) if isinstance(lo, Open) else v >= lo
    below = v < float(hi) if isinstance(hi, Open) else v <= hi
    return xp.isfinite(v) & above & below


__all__ = ["FRACTION", "INDEX", "LENGTH", "POSITIVE", "QUANTITIES", "REAL_INDEX", "Open", "admits"]

"""The admissible ranges of lumen's values, by kind, and the one predicate that tests a value against one.

A range is (lo, hi), both ends included unless its lower end is an ``Above`` (that value itself excluded); ``admits``
is the only test of a value against one: the media laws' check of a file's tables (``lumen.media.laws.validate``),
``Params.set`` and the value checks of every run (``lumen.build.values``) call it, on NumPy or traced JAX values
alike. A value that is not finite (NaN, an infinity) is never admitted, whatever the range.
"""

import math


class Above(float):
    """A range's lower end that is not admitted itself: ``(Above(0.0), hi)`` admits 0 < v <= hi."""

    def __repr__(self):
        return f"Above({float(self)!r})"


FRACTION = (0.0, 1.0)  # a probability or a share
POSITIVE = (0.0, math.inf)  # a yield, a time constant, an extinction index: 0 admitted
LENGTH = (0.0, math.inf)  # a length: >= 0 (0 is an infinite rate: Geant4 interacts at once, G4VDiscreteProcess)
INDEX = (1.0, math.inf)  # a refractive index
# a complex index's real part (REALRINDEX): any value > 0, a metal's below 1 (Geant4 reads it unchecked; 0 has no
# Fresnel amplitudes)
REAL_INDEX = (Above(0.0), math.inf)
# a law's output
QUANTITIES = {"index": INDEX, "real_index": REAL_INDEX, "length": LENGTH, "fraction": FRACTION, "extinction": POSITIVE}


def admits(xp, v, lo, hi):
    """Return where ``v`` is finite and inside [lo, hi] ((lo, hi] for an ``Above`` lo; ``xp``: numpy or jax.numpy)."""
    return xp.isfinite(v) & ((v > lo) if isinstance(lo, Above) else (v >= lo)) & (v <= hi)


__all__ = ["FRACTION", "INDEX", "LENGTH", "POSITIVE", "QUANTITIES", "REAL_INDEX", "Above", "admits"]

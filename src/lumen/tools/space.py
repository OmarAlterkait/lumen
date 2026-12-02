"""Named parameter keys as one vector: what the tools trace and fit.

    space = lumen.tools.Space(det.params(), ["materials/Water/ABSLENGTH", "surfaces/Liner/REFLECTIVITY"])
    x0 = space.vector(det.params())       # one float vector: each key's whole value, transformed
    p = space.params(x)                   # det.params() with those keys replaced (x may be traced)
    space.sigma(cov)                      # {key: standard error in the key's units}
    lumen.tools.Space(p0, [], factors=["materials/Water/ABSLENGTH"])   # the table's values times one number

Each key enters with its whole value: a number, a per-sensor array, or a table's values (its knot energies stay
fixed). The transform follows one rule from the key's declared range (``Params.info(key).range``, [lo, hi]): both
ends finite means the logit of the value's place in the range, log((v - lo) / (hi - v)) (every vector stays inside
the range; a value at an end is refused), else a lower bound of 0 means the logarithm (positive values, fractional
steps; a value of 0 there is refused), anything else the value itself. A key in ``factors`` enters as one number
instead: the factor on its whole value (``Params.scale``; 1 at ``params``), in log. The tools trace only ``x``; every
other value of ``params`` is a constant, so changing ``x`` never recompiles.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from lumen._core import domains
from lumen.format.calibrations import Table

LOG, LOGIT, VALUE = "log", "logit", "value"  # how a key's values enter the vector (``Space.transform``)


def _value(v):
    return v.value if isinstance(v, Table) else v


@dataclass(frozen=True, eq=False)
class Space:
    """Named keys of a ``Params`` as one vector (see the module docstring)."""

    base: object
    keys: tuple
    factors: frozenset = frozenset()

    def __init__(self, params, keys=(), *, factors=()):
        """Declare the keys of ``params`` to vary; ``factors``: keys varied by one factor on their whole value
        (appended after ``keys``: the natural form for a key whose own value has no natural scale)."""  # noqa: D205, D209
        factors = tuple(factors)
        keys = tuple(keys) + tuple(k for k in factors if k not in keys)
        for k in keys:
            params.info(k)  # an unknown key: Params' own error, naming the nearest keys
        object.__setattr__(self, "base", params)
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "factors", frozenset(factors))

    def transform(self, key) -> str:
        """Return how a key's values enter the vector (the module docstring): ``LOGIT`` (a range with two finite
        ends), ``LOG`` (a factor, or a range [0, inf)) or ``VALUE``."""  # noqa: D205, D209
        if key in self.factors:
            return LOG
        lo, hi = self.base.info(key).range
        if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
            return LOGIT
        return LOG if lo == 0.0 else VALUE

    def log(self, key) -> bool:
        """Return whether a key is varied in log (a factor, or its declared range is [0, inf))."""
        return self.transform(key) == LOG

    def entry(self, key, v):
        """Return the vector's entry of a value ``v`` of ``key`` (host numpy, or traced: jax.numpy)."""
        kind, xp = self.transform(key), jnp if isinstance(v, jax.Array) else np
        if kind == LOGIT:
            lo, hi = self.base.info(key).range
            return xp.log((v - lo) / (hi - v))
        return xp.log(v) if kind == LOG else v

    def _value(self, key, x, xp):
        """Return the values of ``key`` at its entries ``x`` of the vector (``entry``'s inverse)."""
        kind = self.transform(key)
        if kind == LOGIT:
            lo, hi = self.base.info(key).range
            return lo + (hi - lo) * 0.5 * (1.0 + xp.tanh(0.5 * x))  # the logistic function, without overflow
        return xp.exp(x) if kind == LOG else x

    def outside(self, x) -> list:
        """Return the keys whose values at the vector ``x`` are outside their declared ranges or not finite (what a
        run counts in ``health.invalid``); a factor key's whole value is checked."""  # noqa: D205, D209
        out = []
        for k, v in self.values(x).items():
            if k in self.factors:
                v = v * np.asarray(_value(self.base[k]), np.float64)
            lo, hi = self.base.info(k).range
            if not np.all(domains.admits(np, np.asarray(v, np.float64), lo, hi)):
                out.append(k)
        return out

    def _slope(self, key, x):
        """Return the derivative of the values of ``key`` by its entries ``x`` of the vector (host numpy)."""
        kind = self.transform(key)
        if kind == LOGIT:
            lo, hi = self.base.info(key).range
            v = self._value(key, x, np)
            return (v - lo) * (hi - v) / (hi - lo)
        return np.exp(x) if kind == LOG else 1.0

    @property
    def sizes(self) -> tuple:
        """Return each key's number of entries in the vector."""
        return tuple(1 if k in self.factors else int(np.size(_value(self.base[k]))) for k in self.keys)

    def _factor(self, params, k) -> float:
        a, b = (np.asarray(_value(p[k]), np.float64).reshape(-1) for p in (params, self.base))
        f = a[b != 0] / b[b != 0]
        if not f.size or not np.allclose(f, f[0], rtol=1e-5) or f[0] <= 0.0:
            raise ValueError(f"Space: {k} is not a positive factor times the space's own value")
        return float(f[0])

    def vector(self, params=None) -> np.ndarray:
        """Return the vector of ``params`` (default: the space's own) at the space's keys (float64, host)."""
        p = self.base if params is None else params
        out = []
        for k in self.keys:
            if k in self.factors:
                out.append(np.log([self._factor(p, k)]))
                continue
            v = np.asarray(_value(p[k]), np.float64).reshape(-1)
            kind = self.transform(k)
            if kind == LOG and np.any(v <= 0.0):
                raise ValueError(f"Space: {k} has a value <= 0; a key varied in log needs positive values")
            if kind == LOGIT and np.any((v <= self.base.info(k).range[0]) | (v >= self.base.info(k).range[1])):
                raise ValueError(f"Space: {k} has a value at an end of its range {list(self.base.info(k).range)}; a "
                                 "key varied in logit needs values inside it (or vary it as a factor)")  # fmt: skip
            out.append(self.entry(k, v))
        return np.concatenate(out) if out else np.zeros(0)

    def params(self, x):
        """Return the space's ``Params`` with its keys set from the vector ``x`` (traceable)."""
        x = jnp.asarray(x)
        p, i = self.base, 0
        for k, n in zip(self.keys, self.sizes, strict=True):
            old = self.base[k]
            if k in self.factors:
                p, i = p.scale(k, jnp.exp(x[i])), i + 1
                continue
            shape = np.shape(_value(old))
            xi = x[i : i + n].reshape(shape)
            i += n
            new = self._value(k, xi, jnp)
            new = new.astype(jnp.asarray(_value(old)).dtype)
            p = p.set(k, Table(old.energy, new) if isinstance(old, Table) else new)
        return p

    def values(self, x) -> dict:
        """Return {key: its value at the vector ``x``} (a factor key: the factor; a table: its values), host numpy."""
        x, out, i = np.asarray(x, np.float64), {}, 0
        for k, n in zip(self.keys, self.sizes, strict=True):
            v = self._value(k, x[i : i + n], np)
            out[k] = float(v[0]) if n == 1 else v.reshape(np.shape(_value(self.base[k])))
            i += n
        return out

    def sigma(self, cov, x=None) -> dict:
        """Return {key: standard errors in the key's units} of a covariance of the vector at ``x`` (default the space's
        own; first order)."""  # noqa: D205, D209
        sd, out, i = np.sqrt(np.diag(np.asarray(cov, np.float64))), {}, 0
        x = self.vector() if x is None else np.asarray(x, np.float64)
        for k, n in zip(self.keys, self.sizes, strict=True):
            s = sd[i : i + n] * self._slope(k, x[i : i + n])
            out[k] = float(s[0]) if n == 1 else s.reshape(np.shape(_value(self.base[k])))
            i += n
        return out

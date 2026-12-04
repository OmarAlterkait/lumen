"""Named parameter keys as one vector: what the tools trace and fit.

    space = lumen.tools.Space(det.params(), ["materials/Water/ABSLENGTH", "surfaces/Liner/REFLECTIVITY"])
    x0 = space.vector(det.params())       # one float vector: each key's whole value, transformed
    p = space.params(x)                   # det.params() with those keys replaced (x may be traced)
    space.sigma(cov)                      # {key: standard error in the key's units}
    lumen.tools.Space(p0, [], factors=["materials/Water/ABSLENGTH"])   # the table's values times one number
    space.range(key)                      # (lo, hi) of the key's values in the vector (a factor's: the factor's)

Each key enters with its whole value: a number, a per-sensor array, or a table's values (its knot energies stay
fixed). A key in ``factors`` enters as one number instead: the factor on its whole value (``Params.scale``; 1 at
``params``). Its range is the one its key implies at the space's values b: f > 0 with every f b inside the key's
[lo, hi] (``factor_range``: an entry b > 0 bounds f to [lo / b, hi / b], b < 0 to [hi / b, lo / b], b = 0 not at all).

The transform follows one rule from that range ([lo, hi]: the key's declared ``Params.info(key).range``, or the
factor's): both ends finite means the logit of the value's place in the range, log((v - lo) / (hi - v)); one finite
end means the log of the distance from it, log(v - lo) or log(hi - v) (the logarithm for [0, inf)); no finite end
the value itself. So every vector stays inside the range, and a value at an end, where the transform is infinite, is
refused. The tools trace only ``x``; every other value of ``params`` is a constant, so changing ``x`` never
recompiles.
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


def factor_range(values, lo, hi) -> tuple:
    """Return the (lo, hi) of a positive factor f that keeps every entry f b of ``values`` inside [``lo``, ``hi``]:
    an entry b > 0 bounds f to [lo / b, hi / b], an entry b < 0 to [hi / b, lo / b], an entry 0 not at all."""  # noqa: D205, D209
    b = np.asarray(values, np.float64).reshape(-1)
    pos, neg = b[b > 0], b[b < 0]
    with np.errstate(invalid="ignore"):
        lows = np.r_[0.0, float(lo) / pos, float(hi) / neg]
        highs = np.r_[np.inf, float(hi) / pos, float(lo) / neg]
    return float(np.max(lows)), float(np.min(highs))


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

    def range(self, key) -> tuple:
        """Return the (lo, hi) of the key's values in the vector: its declared range, or a factor's own
        (``factor_range`` of the space's values)."""  # noqa: D205, D209
        lo, hi = self.base.info(key).range
        if key in self.factors:
            return factor_range(_value(self.base[key]), lo, hi)
        return float(lo), float(hi)

    def transform(self, key) -> str:
        """Return how a key's values enter the vector (the module docstring), from its ``range``: ``LOGIT`` (two
        finite ends), ``LOG`` (one: the log of the distance from it) or ``VALUE`` (none)."""  # noqa: D205, D209
        lo, hi = self.range(key)
        if np.isfinite(lo) and np.isfinite(hi):
            return LOGIT
        return LOG if np.isfinite(lo) or np.isfinite(hi) else VALUE

    def log(self, key) -> bool:
        """Return whether a key is varied in the log of its distance from its range's one finite end."""
        return self.transform(key) == LOG

    def entry(self, key, v):
        """Return the vector's entry of a value ``v`` of ``key`` (a factor key: the factor; host numpy, or traced:
        jax.numpy)."""  # noqa: D205, D209
        kind, xp, (lo, hi) = self.transform(key), jnp if isinstance(v, jax.Array) else np, self.range(key)
        if kind == LOGIT:
            return xp.log((v - lo) / (hi - v))
        if kind == LOG:
            return xp.log(v - lo) if np.isfinite(lo) else xp.log(hi - v)
        return v

    def _from_entry(self, key, x, xp):
        """Return the values of ``key`` at its entries ``x`` of the vector (``entry``'s inverse)."""
        kind, (lo, hi) = self.transform(key), self.range(key)
        if kind == LOGIT:
            return lo + (hi - lo) * 0.5 * (1.0 + xp.tanh(0.5 * x))  # the logistic function, without overflow
        if kind == LOG:
            return lo + xp.exp(x) if np.isfinite(lo) else hi - xp.exp(x)
        return x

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
        kind, (lo, hi) = self.transform(key), self.range(key)
        if kind == LOGIT:
            v = self._from_entry(key, x, np)
            return (v - lo) * (hi - v) / (hi - lo)
        if kind == LOG:
            return np.exp(x) if np.isfinite(lo) else -np.exp(x)
        return 1.0

    @property
    def sizes(self) -> tuple:
        """Return each key's number of entries in the vector."""
        return tuple(1 if k in self.factors else int(np.size(_value(self.base[k]))) for k in self.keys)

    def slice(self, key) -> slice:
        """Return the entries of ``key`` in the vector: ``x[space.slice(key)]``."""
        i = self.keys.index(key)
        start = sum(self.sizes[:i])
        return slice(start, start + self.sizes[i])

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
            v = np.array([self._factor(p, k)]) if k in self.factors else np.asarray(_value(p[k]), np.float64).ravel()
            lo, hi = self.range(k)
            if np.any((v <= lo) | (v >= hi)):
                what = "its factor's range" if k in self.factors else "its range"
                raise ValueError(f"Space: {k} has a value at an end of {what} [{lo:.6g}, {hi:.6g}], where the "
                                 f"transform ({self.transform(k)}) is infinite: start inside it")  # fmt: skip
            out.append(self.entry(k, v))
        return np.concatenate(out) if out else np.zeros(0)

    def params(self, x):
        """Return the space's ``Params`` with its keys set from the vector ``x`` (traceable)."""
        x = jnp.asarray(x)
        p = self.base
        for k in self.keys:
            s, old = self.slice(k), self.base[k]
            if k in self.factors:
                p = p.scale(k, self._from_entry(k, x[s.start], jnp))
                continue
            new = self._from_entry(k, x[s].reshape(np.shape(_value(old))), jnp)
            new = new.astype(jnp.asarray(_value(old)).dtype)
            p = p.set(k, Table(old.energy, new) if isinstance(old, Table) else new)
        return p

    def values(self, x) -> dict:
        """Return {key: its value at the vector ``x``} (a factor key: the factor; a table: its values), host numpy."""
        x, out = np.asarray(x, np.float64), {}
        for k in self.keys:
            v = self._from_entry(k, x[self.slice(k)], np)
            out[k] = float(v[0]) if v.size == 1 else v.reshape(np.shape(_value(self.base[k])))
        return out

    def sigma(self, cov, x=None) -> dict:
        """Return {key: standard errors in the key's units} of a covariance of the vector at ``x`` (default the space's
        own; first order)."""  # noqa: D205, D209
        sd, out = np.sqrt(np.diag(np.asarray(cov, np.float64))), {}
        x = self.vector() if x is None else np.asarray(x, np.float64)
        for k in self.keys:
            s = self.slice(k)
            e = sd[s] * self._slope(k, x[s])
            out[k] = float(e[0]) if e.size == 1 else e.reshape(np.shape(_value(self.base[k])))
        return out

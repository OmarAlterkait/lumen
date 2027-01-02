"""Cherenkov light of a charge that slows down and stops: speed, cone angle and light change continuously along it.

    tab = RangeTable.of(T, dedx, density=1.0, mass=105.6583755)      # MeV, MeV cm^2/g, g/cm^3, MeV
    src = StoppingTrack("Water", tab, end=tab.threshold(n_max), start=x, direction=d, energy=E, time=t, charge=-1.0)

A track from ``start`` with the kinetic energy ``energy`` (MeV) down to ``end`` (static: where beta n = 1 at
the largest index, so no light is left out and the light is 0 at the track's end). Its length is L = R(energy) - R(end),
R the CSDA range; at the place f in (0, 1) along it the energy is T(R(end) + (1 - f) L), with dT/dR = S(T) the stopping
power. The light at (f, lambda) is Frank and Tamm's at the speed there, its angle cos theta = 1 / (beta(f) n(lambda)). f
is drawn from a density linear between ``PLACES`` equal places, proportional there to the photons per length at the
reference, and weighted to the live light.

**A bent track.** ``direction`` (N, 3): the unit directions of N straight pieces of equal length L / N, one after the
other (scattering's bends, as a fit describes them); (3,): one straight track. Only the direction jumps at a joint:
the speed and the light per length depend on f alone.

Derivatives (start, direction, energy): the moving-source method on (place on the piece, azimuth) as for a
``CherenkovSteps`` list, the direction's own dependence on the place carried (``lumen.record.ChainStart`` df, dff, dfp).
A step list of the same track has a jump of the cone's angle at each node, whose rows carry most of a derivative's
noise; a straight track here has no joint, and a bent one the rows of its bends alone. Not in it: the bends inside a
piece, range straggling, the light of secondary electrons.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lumen._core.safe import safe_div
from lumen.params import Param
from lumen.record import ChainStart, Photons
from lumen.sources._base import CROSSINGS, DIRECTION, INF, POSITION, TIME, Source, photon_uniforms
from lumen.sources.cherenkov import (
    LAYOUT,
    CherenkovSegment,
    along_step,
    bounds,
    cone,
    cone_rows,
    mated,
    photons_per_length,
)
from lumen.units import C_VACUUM, CM_PER_M

NODES = 16385  # the table's nodes, uniform in the range
FINE = 40001  # the steps in log T its range and time are integrated on, GL_X and GL_W the points of each step
GL_X, GL_W = np.polynomial.legendre.leggauss(8)
PLACES = 1024  # the pieces of f's drawing density
sg = jax.lax.stop_gradient


@dataclasses.dataclass(frozen=True, eq=False)
class RangeTable:
    """Kinetic energy ``t`` (MeV), stopping power ``s`` (MeV/m), its slope ``ds`` = dS/dT (1/m) and the time ``tau``
    (ns) the charge takes from there to the first node, on nodes uniform in the range (spacing ``dr``, m).

    Two tables of the same numbers are equal: a source's table is part of its compiled program, and a table built again
    in each call of a fit's function reuses it."""

    dr: float
    t: Any
    s: Any
    ds: Any
    tau: Any
    mass: float

    @functools.cached_property
    def _digest(self) -> bytes:
        """The digest of its numbers, by which two tables compare."""
        h = hashlib.sha256(np.asarray([self.dr, self.mass], float).tobytes())
        for v in (self.t, self.s, self.ds, self.tau):
            h.update(np.ascontiguousarray(np.asarray(v, float)).tobytes())
        return h.digest()

    def __eq__(self, other):
        """Return whether the other table holds the same numbers."""
        return isinstance(other, RangeTable) and self._digest == other._digest

    def __hash__(self):
        """Return the hash of its numbers."""
        return hash(self._digest)

    @classmethod
    def of(cls, energy, dedx, density: float, mass: float) -> RangeTable:
        """Build it from kinetic energies (MeV) and total mass stopping powers (MeV cm^2/g): log S a natural cubic
        spline in log T, the range and the time its integrals from the first energy (Gauss-Legendre)."""
        from scipy.interpolate import CubicHermiteSpline, CubicSpline

        u = np.log(np.asarray(energy, float))
        log_s = CubicSpline(u, np.log(np.asarray(dedx, float) * density * CM_PER_M), bc_type="natural")

        def per_log_t(x):  # dR / d log T (m)
            return np.exp(x - log_s(x))

        def slowness(x):  # ns/m
            g = 1.0 + np.exp(x) / mass
            return 1.0 / (np.sqrt(1.0 - 1.0 / (g * g)) * C_VACUUM)

        fine = np.linspace(u[0], u[-1], FINE)
        half = 0.5 * (fine[1] - fine[0])
        x = fine[:-1, None] + half * (GL_X + 1.0)
        dr = half * GL_W * per_log_t(x)
        r, tau = (np.r_[0.0, np.cumsum(np.sum(v, 1))] for v in (dr, dr * slowness(x)))
        nodes = np.linspace(0.0, r[-1], NODES)
        lt = CubicHermiteSpline(r, fine, 1.0 / per_log_t(fine))(nodes)
        tn = CubicHermiteSpline(r, tau, slowness(fine))(nodes)
        s = np.exp(log_s(lt))
        return cls(float(nodes[1]), np.exp(lt), s, log_s(lt, 1) * s / np.exp(lt), tn, float(mass))

    def _at(self, r):
        x = r / self.dr
        i = sg(jnp.clip(jnp.floor(x).astype(jnp.int32), 0, NODES - 2))
        return i, x - i

    def _linear(self, v, r):
        i, f = self._at(r)
        v = jnp.asarray(v, jnp.result_type(r))
        return v[i] + f * (v[i + 1] - v[i])

    def _hermite(self, v, dv, r):
        i, f = self._at(r)
        v, d = jnp.asarray(v, jnp.result_type(r)), jnp.asarray(dv * self.dr, jnp.result_type(r))
        g = 1.0 - f
        return v[i] + f * f * (3.0 - 2.0 * f) * (v[i + 1] - v[i]) + f * g * (g * d[i] - f * d[i + 1])

    def stopping(self, r):
        """Return S (MeV/m) at the residual ranges ``r`` (m); its derivative is dS/dT S."""

        @jax.custom_jvp
        def f(x):
            return self._hermite(self.s, self.ds * self.s, x)

        f.defjvp(lambda p, t: (f(p[0]), self._linear(self.ds, p[0]) * f(p[0]) * t[0]))
        return f(r)

    def energy(self, r):
        """Return T (MeV) at the residual ranges ``r`` (m, from the table's first energy); its derivative is S."""

        @jax.custom_jvp
        def f(x):
            return self._hermite(self.t, self.s, x)

        f.defjvp(lambda p, t: (f(p[0]), self.stopping(p[0]) * t[0]))
        return f(r)

    def range(self, energy):
        """Return the residual range (m) at the kinetic energy ``energy`` (MeV): the inverse of ``energy``."""

        @jax.custom_jvp
        def f(e):
            t = jnp.asarray(self.t, jnp.result_type(e))
            r = jnp.interp(e, t, jnp.arange(NODES, dtype=t.dtype) * self.dr)
            for _ in range(2):
                r = r + (e - self.energy(r)) / self.stopping(r)
            return r

        def rule(p, t):
            r = f(p[0])
            return r, t[0] / self.stopping(r)

        f.defjvp(rule)
        return f(energy)

    def beta(self, energy):
        """Return the speed (c) at the kinetic energies ``energy`` (MeV)."""
        g = 1.0 + energy / self.mass
        return jnp.sqrt(1.0 - 1.0 / (g * g))

    def time(self, r):
        """Return the time (ns) from the residual ranges ``r`` (m) to the table's first energy."""

        @jax.custom_jvp
        def f(x):
            return self._hermite(self.tau, 1.0 / (np.sqrt(1.0 - 1.0 / (1.0 + self.t / self.mass) ** 2) * C_VACUUM), x)

        f.defjvp(lambda p, t: (f(p[0]), t[0] / (self.beta(self.energy(p[0])) * C_VACUUM)))
        return f(r)

    def threshold(self, n: float) -> float:
        """Return the kinetic energy (MeV) at which beta n = 1."""
        return float(self.mass * (1.0 / np.sqrt(1.0 - 1.0 / (n * n)) - 1.0))


@dataclasses.dataclass(frozen=True)
class StoppingTrack(Source):
    """A charge ``charge`` (e) of kinetic energy ``energy`` (MeV) at ``start`` (m) and ``time`` (ns) along the unit
    ``direction`` (3,), or bent: (N, 3), one per equal piece; slowing down in ``material`` by ``table`` to ``end``
    (MeV): see the module docstring."""

    material: str
    table: RangeTable
    end: float
    start: Any = (0.0, 0.0, 0.0)
    direction: Any = (0.0, 0.0, 1.0)
    energy: Any = 1.0
    charge: Any = 1.0
    time: Any = 0.0
    FIELDS = {"start": POSITION, "direction": DIRECTION, "energy": Param("MeV", (0.0, INF), method="moving_paths"),
              "charge": CherenkovSegment.FIELDS["charge"], "time": TIME}  # fmt: skip

    @property
    def cone(self) -> bool:
        """Return True: every photon is on the sharp cone about the track (``Source.cone``)."""
        return True

    def _outside(self, energy):
        """Return where the energy is not one the track can start at: above its end, at most the table's last."""
        return ~((energy > self.end) & (energy <= float(self.table.t[-1])))

    def outside(self, params=None):
        """Return 1 where the energy is outside (end, the table's last], else 0."""
        return self._outside(self.values(params)["energy"]).astype(jnp.int32)

    def check(self, params=None) -> None:
        """Refuse an energy outside (end, the table's last] or an end outside the table (a traced energy's light is NaN
        there, and counted in ``health.invalid``)."""
        lo, hi = float(self.table.t[0]), float(self.table.t[-1])
        if not lo <= self.end <= hi:
            raise ValueError(f"StoppingTrack: end {self.end:.6g} MeV is outside the table [{lo:.6g}, {hi:.6g}] MeV")
        e = self.values(params)["energy"]
        if jax.core.is_concrete(e) and bool(self._outside(e)):
            raise ValueError(f"StoppingTrack: energy {float(e):.6g} MeV is outside (end, the table's last energy] = "
                             f"({self.end:.6g}, {hi:.6g}] MeV")  # fmt: skip

    def reads(self) -> tuple:
        """Return the medium's RINDEX key."""
        return (f"materials/{self.material}/RINDEX",)

    def _track(self, energy):
        """Return (R(end), the length L) (m)."""
        r1 = sg(self.table.range(jnp.asarray(self.end, jnp.result_type(energy))))
        return r1, self.table.range(energy) - r1

    def _pieces(self, v):
        """Return (the pieces' unit axes (N, 3), their nodes (N + 1, 3) m, the length L of the whole track)."""
        axes = jnp.asarray(v["direction"]).reshape(-1, 3)
        length = self._track(v["energy"])[1]
        at = v["start"] + jnp.cumsum(axes * (length / axes.shape[0]), 0)
        return axes, jnp.concatenate([v["start"][None], at]), length

    def _places(self, ref):
        """Return (the drawing density of f at the places' nodes (mean 1), its cumulative shares), at the reference."""
        r1, length = self._track(sg(ref["energy"]))
        t = sg(ref[self.reads()[0]])
        r = r1 + jnp.linspace(1.0, 0.0, PLACES + 1, dtype=jnp.result_type(length)) * length
        g = jax.vmap(lambda b: photons_per_length((t.energy, t.value), b))(self.table.beta(self.table.energy(r)))
        c = jnp.concatenate([jnp.zeros(1, g.dtype), jnp.cumsum(0.5 * (g[1:] + g[:-1]))])
        total = jnp.where(c[-1] > 0.0, c[-1], 1.0)  # below threshold all along: no light
        return sg(g * PLACES / total), sg(c / total)

    def draw(self, v, ref, key, n, first_id, samples):
        """Return the Photons (see the module docstring); with the track's visible crossings (``CROSSINGS``, a moving
        run) its first chains on (place on the piece, azimuth) and a share of boundary rows (``cone_rows``)."""
        v = dict(v)
        cr = v.pop(CROSSINGS, None)
        tab, idx = self.table, v[self.reads()[0]]
        index = (idx.energy, idx.value)
        lo, hi = bounds(index)
        rand = LAYOUT.split(photon_uniforms(key, LAYOUT.n, n, first_id))
        r1 = self._track(v["energy"])[0]
        axes, nodes, length = self._pieces(v)
        pieces = axes.shape[0]
        g, c = self._places(ref)

        def at(f):  # f's piece of the drawing density and the place on it
            y = f * PLACES
            k = sg(jnp.clip(jnp.floor(y).astype(jnp.int32), 0, PLACES - 1))
            return k, y - k

        def density(f):
            k, z = at(f)
            return g[k] + z * (g[k + 1] - g[k])

        u = rand["pos"][:, 0]
        k = jnp.clip(jnp.searchsorted(c, u, side="right") - 1, 0, PLACES - 1)
        q = c[k + 1] - c[k]
        z = jnp.clip((u - c[k]) / jnp.where(q > 0.0, q, 1.0), 0.0, 1.0)
        f = sg((k + along_step(z, g[k], g[k + 1])) / PLACES)
        i = sg(jnp.clip(jnp.floor(f * pieces).astype(jnp.int32), 0, pieces - 1))  # a photon's piece, y its place on it
        y = f * pieces - i
        e, factor = None, 1.0
        if cr is not None:
            k, z = at(jnp.arange(pieces + 1) / pieces)
            k1 = jnp.minimum(k + 1, PLACES)
            share = jnp.diff(c[k] + z * (g[k] + 0.5 * z * (g[k1] - g[k])) / PLACES)  # of the photons, per piece
            # a piece wholly below threshold has no light and no density
            e = cone_rows(cr, key, n, first_id, samples, i, y, (nodes[:-1], nodes[1:]), share, share,
                          lambda j, x: safe_div(density((j + x) / pieces), pieces * share[j]))  # fmt: skip
            i, y, factor = e.i, e.f, e.factor
            f = (i + y) / pieces
            rand = mated(rand, e, axes)

        def beta(ff):
            return tab.beta(tab.energy(r1 + (1.0 - ff) * length))

        axis = axes[i]
        x, d, lam, w, er, _ = jax.vmap(lambda r, a, o, yy, ff: cone(dict(r, pos=yy[None] / pieces), index, o, a, length,
                                       beta(ff), v["charge"], lo, hi, samples))(rand, axis, nodes[i], y, f)  # fmt: skip
        dens = density(f)
        w = jnp.where(dens > 0.0, w / jnp.where(dens > 0.0, dens, 1.0), 0.0) * factor
        w = jnp.where(self._outside(sg(v["energy"])), jnp.nan, w)
        r0 = r1 + length
        t = v["time"] + tab.time(r0) - tab.time(r1 + (1.0 - f) * length)
        out = {}
        if e is not None:
            chain = self._chain(index, axis, length / pieces, lambda yy, ii: beta((ii + yy) / pieces), i, y, d, lam)
            by = e.stretch[:, None]
            out = dict(chain=chain._replace(axis=by * chain.axis, df=by * chain.df), edge=e.edge)
        return Photons(x=x, d=d, t=t, lam=lam, w=w, pol=jnp.stack([er, jnp.zeros_like(er)], 1), **out)

    @staticmethod
    def _chain(index, axis, length, beta, i, f, d, lam):  # noqa: PLR0913 -- the pieces and their photons
        """Return the photons' ``ChainStart`` at the places f of the pieces i (unit axes ``axis`` (n, 3), ``length``,
        speed ``beta(f, i)``): the derivatives of the direction d(f, phi) = cos theta a + sin theta e(phi), with
        cos theta = 1 / (beta(f) n) and e the azimuth's radial unit; the light at (f, lambda) is proportional to
        sin^2 theta."""
        from lumen.media import laws

        def one(ax, ii, ff, dd, lm):
            n = sg(laws.geant4_rindex()(dict(energy=index[0], value=index[1]), lm))
            lit = sg(beta(ff, ii) * n) > 1.0

            def cosine(y):  # no light: any cone, its derivatives held at 0
                return jnp.where(lit, 1.0 / (jnp.where(lit, beta(y, ii) * n, 2.0)), 0.5)

            c0 = cosine(ff)
            rad = (dd - c0 * ax) / jnp.sqrt(1.0 - c0 * c0)
            tan = jnp.cross(ax, rad)

            def direction(y, phi):
                c = cosine(y)
                return c * ax + jnp.sqrt(1.0 - c * c) * (jnp.cos(phi) * rad + jnp.sin(phi) * tan)

            d_f, zero = jax.jacfwd(direction), jnp.zeros_like(ff)
            hf = jax.grad(lambda y: jnp.log(1.0 - cosine(y) ** 2))(ff)
            dff, dfp = jax.jacfwd(d_f, (0, 1))(ff, zero)
            return d_f(ff, zero), sg(dff), sg(dfp), sg(hf), sg(length / (beta(ff, ii) * C_VACUUM))

        df, dff, dfp, hf, tf = jax.vmap(one)(axis, i, f, d, lam)
        return ChainStart(axis=length * axis, hf=hf, tf=tf, df=df, dff=dff, dfp=dfp)

    def emission_segments(self, v):
        """Return the track's pieces (starts (N, 3), ends (N, 3), lit (N,)) at the values ``v``
        (``lumen.transport.emission.crossings`` walks them)."""
        nodes = self._pieces({k: jnp.asarray(v[k], jnp.float32) for k in ("start", "direction", "energy")})[1]
        return nodes[:-1], nodes[1:], jnp.broadcast_to(jnp.asarray(v["charge"] != 0.0), nodes.shape[:1])[1:]

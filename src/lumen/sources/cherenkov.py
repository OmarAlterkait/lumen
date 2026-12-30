"""Cherenkov light of a straight charged segment (Frank-Tamm) with the medium's live index (``materials/<M>/RINDEX``).

    src = CherenkovSegment("Water", start=(0, 0, 0), direction=(0, 0, 1), length=0.1, beta=0.99)

cos theta = 1 / (beta n); the wavelength is drawn from the fixed proposal 1 / lam^2 (uniform in energy) over the span
of the medium's RINDEX table, as G4Cerenkov emits over [RINDEX's first energy, its last] (``bounds``; a table of one
knot spans none: no light, as Geant4's photon number is then 0). The weight
2 pi alpha z^2 L (1 - 1 / (beta n)^2)_+ (1 / lam_min - 1 / lam_max) / samples carries the index. The cone is sharp
(Geant4's, about the step's direction); the polarisation Geant4's; a photon starts uniformly along the segment when
the charge passes (random numbers: lam, pos, phi). A tangent on a field that moves the photons runs the moving-source
method with each photon's first chain on (place, azimuth) (``Source.cone``, ``cone_rows``): its field moves the place,
so the emission layer adds the flux through each segment's ends and visible crossings (``lumen.transport.emission``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp

from lumen._core import frames, rng
from lumen._core.safe import safe_div, safe_sqrt, sanitize
from lumen.media import laws
from lumen.params import Param
from lumen.record import ChainStart, Photons
from lumen.sources._base import CROSSINGS, DIRECTION, INF, POSITION, TIME, Source, photon_uniforms
from lumen.surfaces import polar
from lumen.transport import emission
from lumen.units import C_VACUUM, FINE_STRUCTURE, HC, NM_PER_M, TWO_PI

LAYOUT = rng.Layout(lam=1, pos=1, phi=1)  # a photon's uniforms: its wavelength, place along the segment, azimuth


def cone(rand, index, start, axis, length, beta, charge, lam_min, lam_max, samples):  # noqa: PLR0913 -- the photon's pieces
    """Return one photon (x, d, lam, w, polarisation, its distance along the segment) at uniforms rand (``LAYOUT``).

    ``index``: the medium's RINDEX (energies eV, values); ``samples``: the photons the light is spread over.
    """
    z2 = charge * charge
    zq = 1.0 / lam_min - 1.0 / lam_max
    lam = jax.lax.stop_gradient(1.0 / (1.0 / lam_min - rand["lam"][0] * zq))  # ~ 1 / lam^2; zq = 0 (one knot): no light
    n = laws.geant4_rindex()(dict(energy=index[0], value=index[1]), lam)
    # below threshold (beta n <= 1, beta 0 included) the photon carries weight 0 and a tangent of exactly 0: 1 / (beta
    # n) is taken only where it emits (at beta n -> 0 its tangent overflows, and a max's mask times it is NaN)
    emits = jax.lax.stop_gradient(1.0 - 1.0 / (beta * beta * n * n)) > 0.0
    b_, n_ = sanitize(emits, beta, 1.0), sanitize(emits, n, 2.0)
    s = jnp.where(emits, 1.0 - 1.0 / (b_ * b_ * n_ * n_), 0.0)
    w = TWO_PI * FINE_STRUCTURE * z2 * length * s * zq / samples * NM_PER_M  # lam in nm: 1/nm -> 1/m
    cos_c = jnp.where(emits, 1.0 / (b_ * n_), 1.0)
    sin_c = safe_sqrt(1.0 - cos_c * cos_c)
    phi = TWO_PI * rand["phi"][0]
    d = frames.to_world(jnp.stack([sin_c * jnp.cos(phi), sin_c * jnp.sin(phi), cos_c]), axis)
    xs = rand["pos"][0] * length
    return start + xs * axis, d, lam, w, polar.cherenkov(d, axis), xs


def cone_rows(cr, key, n, first_id, samples, i, f, seg, light, p, density):  # noqa: PLR0913 -- crossings, draws, segments
    """Return the photons' ``lumen.transport.emission.Rows`` along the segments ``seg`` = (starts, ends) with the
    visible crossings ``cr`` (``lumen.transport.emission.cone_boundary``; ``i``, ``f`` the source's own draws,
    ``density(j, f)`` the density of f on segment j, ``samples`` the run's photons: rows come in pairs)."""
    pair = emission.pairs(n, first_id, samples)
    return emission.cone_boundary(emission.uniforms(key, n, first_id), i, f, cr, *seg, light, p, density, pair)


def _turn(a, b, v):
    """Return v turned by the minimal rotation taking the unit a to the unit b (Rodrigues; a = -b: v)."""
    w, c = jnp.cross(a, b), jnp.sum(a * b)
    k = jnp.where(1.0 + c > 0.0, 1.0 / jnp.where(1.0 + c > 0.0, 1.0 + c, 1.0), 0.0)
    return v + jnp.cross(w, v) + k * jnp.cross(w, jnp.cross(w, v))


def mated(rand, e, axes):
    """Return the photons' uniforms ``rand`` (``LAYOUT``) with each pair's second side (``EdgeRow.mate``) at its first
    side's: the same wavelength, and the azimuth carried from the first side's axis to its own by the minimal rotation
    between them (the first side's frame turned onto its own: a collinear pair has the same direction, a kink of angle
    alpha turns it by O(alpha)). ``axes`` (N, 3): the segments' unit axes; ``e``: ``cone_rows``. Values only (a random
    number has no tangent)."""
    n = e.i.shape[0]
    prev = jnp.maximum(jnp.arange(n) - 1, 0)
    axes = jax.lax.stop_gradient(axes)
    a1, a2 = axes[e.i[prev]], axes[e.i]
    t1, _ = frames.basis(a1)
    r1 = jax.vmap(_turn)(a1, a2, t1)
    u1, u2 = frames.basis(a2)
    psi = jnp.arctan2(jnp.sum(r1 * u2, -1), jnp.sum(r1 * u1, -1))
    phi0 = rand["phi"][prev, 0]
    same = jnp.all(a1 == a2, -1)  # the same axis: the same uniform, bitwise
    phi = jnp.where(same, phi0, jnp.mod(phi0 + psi / TWO_PI, 1.0))
    m = e.edge.mate
    return dict(rand, lam=jnp.where(m[:, None], rand["lam"][prev], rand["lam"]),
                phi=jnp.where(m[:, None], phi[:, None], rand["phi"]))  # fmt: skip


def bounds(index):
    """Return (lam_min, lam_max) nm: the span of the RINDEX table ``index`` (energies eV, values), the range G4Cerenkov
    emits over (G4Cerenkov 10.7.4 PostStepDoIt: Pmin = Rindex->GetMinLowEdgeEnergy(), Pmax = GetMaxLowEdgeEnergy();
    one knot: Pmin = Pmax, no light)."""
    e = jnp.atleast_1d(jax.lax.stop_gradient(jnp.asarray(index[0])))
    return HC / jnp.max(e), HC / jnp.min(e)


@dataclasses.dataclass(frozen=True)
class CherenkovSegment(Source):
    """A charge ``charge`` (e) from ``start`` (m) along the unit ``direction`` for ``length`` (m) at ``beta``, at
    ``start`` at ``time`` (ns), in ``material``; its light over the RINDEX table's span."""

    material: str
    start: Any = (0.0, 0.0, 0.0)
    direction: Any = (0.0, 0.0, 1.0)
    length: Any = 1.0
    beta: Any = 1.0
    charge: Any = 1.0
    time: Any = 0.0
    FIELDS = {"start": POSITION, "direction": DIRECTION, "length": Param("m", (0.0, INF), method="moving_paths"),
              "beta": Param("", (0.0, 1.0), method="moving_paths"),
              "charge": Param("e", (-INF, INF), method="reweight"),
              "time": TIME}  # fmt: skip

    @property
    def cone(self) -> bool:
        """Return True: every photon is on the sharp cone about the segment (``Source.cone``)."""
        return True

    def reads(self) -> tuple:
        """Return the medium's RINDEX key."""
        return (f"materials/{self.material}/RINDEX",)

    def draw(self, v, ref, key, n, first_id, samples):
        """Return the Photons (see the module docstring); with the segment's visible crossings (``CROSSINGS``, a moving
        run) its first chains on (place, azimuth) and a share of boundary rows (``cone_rows``)."""
        v = dict(v)
        cr = v.pop(CROSSINGS, None)
        t = v[self.reads()[0]]
        a = [v[k] for k in ("start", "direction", "length", "beta", "charge")] + list(bounds((t.energy, t.value)))
        rand = LAYOUT.split(photon_uniforms(key, LAYOUT.n, n, first_id))
        e = None
        if cr is not None:
            one = jnp.ones(1, jnp.float32)
            seg = (v["start"][None], (v["start"] + v["length"] * v["direction"])[None])
            e = cone_rows(cr, key, n, first_id, samples, jnp.zeros(n, jnp.int32), rand["pos"][:, 0], seg, one, one,
                          lambda j, f: jnp.ones((), jnp.float32))  # fmt: skip
            rand = dict(mated(rand, e, v["direction"][None]), pos=e.f[:, None])
        x, d, lam, w, er, xs = jax.vmap(lambda r: cone(r, (t.energy, t.value), *a, samples))(rand)
        tm = v["time"] + safe_div(xs, v["beta"] * C_VACUUM)  # (at rest: no light)
        out = {}
        if e is not None:
            axis = e.stretch[:, None] * v["length"] * v["direction"]
            tf = jnp.broadcast_to(safe_div(v["length"], v["beta"] * C_VACUUM), (n,))
            out = dict(chain=ChainStart(axis=axis, hf=jnp.zeros(n, jnp.float32), tf=tf), edge=e.edge)
            w = w * e.factor
        return Photons(x=x, d=d, t=tm, lam=lam, w=w, pol=jnp.stack([er, jnp.zeros_like(er)], 1), **out)

    def emission_segments(self, v):
        """Return the segment the light is emitted along (start (1, 3), end (1, 3), lit (1,)) at the values ``v``
        (``lumen.transport.emission.crossings`` walks it)."""
        x0 = jnp.asarray(v["start"], jnp.float32)
        x1 = x0 + jnp.asarray(v["length"], jnp.float32) * jnp.asarray(v["direction"], jnp.float32)
        return x0[None], x1[None], jnp.asarray(v["charge"] != 0.0)[None]


def photons_per_length(index, beta):
    """Return G4Cerenkov's mean photon number per length at ``beta`` (GetAverageNumberOfPhotons, Geant4 10.7.4), but
    for the constant 369.81 / (eV cm) z^2: dp - CAI / beta^2 over the energies where beta n > 1, CAI the trapezoid
    integral of 1 / n^2 on the RINDEX knots (BuildPhysicsTable), the threshold energy the table's inverse
    interpolation (G4PhysicsVector::GetEnergy, n ascending in energy). Values only (stop-gradient)."""
    e, n = (jnp.atleast_1d(jax.lax.stop_gradient(jnp.asarray(x))) for x in index)
    inv2 = 1.0 / (n * n)
    cai = jnp.concatenate([jnp.zeros(1, e.dtype), jnp.cumsum(jnp.diff(e) * 0.5 * (inv2[1:] + inv2[:-1]))])
    binv = 1.0 / jnp.where(beta > 0.0, beta, 1.0)  # at rest: no light, and a tangent of exactly 0
    p_thr = jnp.interp(binv, n, e)
    full = jnp.min(n) > binv
    dp = jnp.where(full, e[-1] - e[0], e[-1] - p_thr)
    ge = jnp.where(full, cai[-1], cai[-1] - jnp.interp(p_thr, e, cai))
    return jnp.where((jnp.max(n) < binv) | (beta <= 0.0), 0.0, dp - ge * binv * binv)


def along_step(u, n1, n2):
    """Return the fraction along a step at uniform ``u`` drawn from the density linear between the pre-step and
    post-step photon numbers ``n1``, ``n2`` (G4Cerenkov's rejection sampling, by its inverse CDF)."""
    den = n1 + jnp.sqrt(n1 * n1 + u * (n2 * n2 - n1 * n1))
    return jnp.where(den > 0.0, u * (n1 + n2) / jnp.where(den > 0.0, den, 1.0), u)

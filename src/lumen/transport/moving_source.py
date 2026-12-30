"""The moving-source method: derivatives for parameters that move where light starts (a source's position, direction).

The expected count is an integral over paths in the variables each density was drawn on; its derivative is the
integrand's at fixed variables plus a boundary term for every discontinuity (a sensor's rim, a wall, the switch between
scattering and reaching a wall) that moves in them. Moving a source with its variables held moves every vertex. This
method moves the variables instead, by a field V (value 0) that holds each vertex where it was drawn: a fixed
discontinuity stays fixed, and the weight takes the change of measure exp(div V + h . V), h the drawn density's log
gradient. ONE rule: every sampled density is evaluated on the variables it was drawn on, at the moved point.

A vertex whose direction is drawn starts a CHAIN with 2 free variables u (the direction's tangent coordinates; a sharp
cone's first: its place and azimuth). Through the deterministic outcomes after it (straight, refraction, mirror) the
photon carries its path's sensitivities to u (``Chain``). At the chain's END (a deposit, the next drawn vertex) u is
moved so that the end stays where it was drawn (``lumen.transport.pin``). Every correction is exactly 0 in value.

Float32: u is re-anchored at every deterministic vertex (``anchor_field``, ``rebase``), a value-zero move that pins the
vertex just met, so every carried tangent stays O(1) (a convex mirror multiplies dy/du ~100 per bounce). Where a later
end is tapered it keeps its share of that move, whose divergence it pays (``Chain.DU``).

Two rules bound what focusing optics (a dome, a PMT's glass, mirrors) do to a beam. Near a focus no move of u holds the
end: an end lets the focused direction go and falls back to the last anchor that holds it (``pin.near_focus``). A beam
that curved surfaces widen past ``MAGNIFICATION`` times straight light (or out of float32) keeps no derivative further
on: its last vertex is its end, whose divergence it pays (``forget``; its detected light is ``Health.unheld``).

Limits: docs/explanation/position-derivatives.md. Reasons: docs/dev/decisions.md, 34.
"""

# ruff: noqa: N803 -- the module docstring's math names (A, B, CA, CB, Y, ...) as arguments
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from lumen._core import frames
from lumen.rules.choices import ANCHOR_ULPS, EPS32
from lumen.transport import pin

sg = jax.lax.stop_gradient
PAIRS = ((0, 0), (0, 1), (1, 1))
ANCHOR_COND = ANCHOR_ULPS * EPS32  # the anchor's 2x2 determinant, relative to |A1| |A2|, below which the gauge stays


class Chain(NamedTuple):
    """The chain's sensitivities to its free variables u (see the module docstring); ``xo`` its live origin; ``DU``
    (value 0) dU/du of the anchors' composed move U, which the next end that is not pinned pays (``anchor_field``);
    ``Vf`` (value 0) the move of the source's place variable f its anchors made, and ``Lf`` (2,) df/du (0 unless the
    chain's variables include f: a sharp cone's first chain, ``cone_start``). At an end with move du the source's f
    moved by Vf + Lf . du (``place_move``): the flux of the field through the emission domain's boundary
    (``lumen.transport.emission``); after a drawn vertex Vf is held at the move of the end that drew it. ``Ao``
    (3, 2) d xo / du (values): 0 where the direction is drawn at a fixed point, the place's column where the origin
    moves with u (a sharp cone's, ``cone_start``); the pins' taper measures the end's distance from the origin at the
    moved u (``lumen.transport.pin``)."""

    A: jax.Array  # (3, 2) dx / du
    B: jax.Array  # (3, 2) dd / du
    CA: jax.Array  # (3, 3) d2x / du_i du_j, pairs 11, 12, 22 (values)
    CB: jax.Array  # (3, 3) d2d / du_i du_j
    h: jax.Array  # (2,) d log(weight) / du (values)
    ht: jax.Array  # (2,) d time / du (values)
    Er: jax.Array  # (3, 2) d er / du
    Ei: jax.Array  # (3, 2) d ei / du
    xo: jax.Array  # (3,)
    DU: jax.Array  # (2, 2) dU_i / du_j
    Vf: jax.Array  # ()
    Lf: jax.Array  # (2,)
    Ao: jax.Array  # (3, 2) d xo / du (values)
    G: jax.Array  # (2,) its segments' squared widths along u0, summed (values; ``lumen.transport.pin.spread``)
    No: jax.Array  # (3,) |straight light's end columns|^2 at distance r: (No0 + r^2 No1, r^2 No2) (``pin.near_focus``)
    Q: jax.Array  # (2, 2) d u / d u0 (values): u0 the variables the chain started with (``regauge``)
    L: jax.Array  # (): the path's length since the chain's start (a value)


class FreePathEnd(NamedTuple):
    """The free path's end: weight factor, length s (m), direction, Jones vector, time shift dt (ns), position x (m),
    the source's place move ``vf`` (``place_move``)."""

    f: Any
    s: Any
    wi: Any
    er: Any
    ei: Any
    dt: Any
    x: Any
    vf: Any


def col(fs, k):
    """Return the jets' field k stacked along u: (..., 2) from [f_1, f_2] (or 3 from the second derivatives)."""
    return jnp.stack([f[k] for f in fs], -1)


def no_sensitivities():
    """Return the sensitivities of an outcome with no free direction: (log density gradient, Er, Ei), zeros."""
    z = jnp.zeros((3, 2), jnp.float32)
    return (jnp.zeros(3, jnp.float32), z, z)


def sensitivity(state_fn, d):
    """Return d(er, ei)/du of a polarisation state_fn(d) -> (er, ei) along drawn_start's coordinates of d (values)."""
    e1, e2 = frames.basis(sg(d))
    tans = [jax.jvp(state_fn, (sg(d),), (e,))[1] for e in (e1, e2)]
    return tuple(sg(jnp.stack([t[c] for t in tans], 1)) for c in range(2))


def drawn_start(x, d, g=None, E=None, vf=None):
    """Return the chain of a direction d drawn from a density in solid angle at x.

    u are the tangent-plane coordinates of d(u) = unit(d + u1 e1 + u2 e2); g the drawing density's log gradient in
    the outgoing direction (None: isotropic); E = (Er, Ei) the polarisation's sensitivity to the direction (None: none);
    ``vf`` the source's place move held from the end that drew it (None: 0).
    """
    d = sg(d)
    e1, e2 = frames.basis(d)
    z3 = jnp.zeros(3, d.dtype)
    h = jnp.zeros(2, d.dtype) if g is None else jnp.stack([jnp.sum(g * e1), jnp.sum(g * e2)])
    Er, Ei = (jnp.zeros((3, 2), d.dtype),) * 2 if E is None else E
    return Chain(A=jnp.zeros((3, 2), d.dtype), B=jnp.stack([e1, e2], 1), CA=jnp.zeros((3, 3), d.dtype),
                 CB=jnp.stack([-d, z3, -d], 1), h=h, ht=jnp.zeros(2, d.dtype), Er=Er, Ei=Ei, xo=x,
                 DU=jnp.zeros((2, 2), d.dtype), Vf=jnp.zeros((), d.dtype) if vf is None else jnp.asarray(vf, d.dtype),
                 Lf=jnp.zeros(2, d.dtype), Ao=jnp.zeros((3, 2), d.dtype), G=jnp.zeros(2, d.dtype),
                 No=jnp.ones(3, d.dtype).at[0].set(0.0),
                 Q=jnp.eye(2, dtype=d.dtype), L=jnp.zeros((), d.dtype))  # fmt: skip


def cone_start(x, d, axis, hf, tf, pol, turn=None):  # noqa: PLR0913 -- the photon and its segment
    """Return the chain of a photon drawn on a sharp cone about ``axis`` at place f along a segment: u = (f, phi).

    ``axis`` = dx/df (the segment's direction times its length), d(phi) on the cone about it (dd/dphi = a x d, a the
    unit axis; d2d/dphi2 = (a . d) a - d), ``hf`` d log(density of f)/df, ``tf`` d(emission time)/df, ``pol(d)`` the
    Jones vector (er, ei) as a function of the direction (its phi-derivative along dd/dphi). Lf = (1, 0): the source's
    place variable is u_1. The columns A, B are live (``jet``): a segment that turns or stretches moves them, unlike an
    isotropic start's (its direction's tangent frame and A = 0 move with nothing). ``turn`` = (dd/df live, d2d/df2,
    d2d/(df dphi)): the direction's own dependence on the place where the cone's angle changes along the segment (None:
    0).
    """
    ln = jnp.sqrt(jnp.sum(axis * axis))
    a = axis / jnp.where(sg(ln) > 0.0, ln, 1.0)
    b2 = jnp.cross(a, d)
    ds, a_s, b2s = sg(d), sg(a), sg(b2)
    z3, z = jnp.zeros(3, ds.dtype), jnp.zeros((), ds.dtype)
    er1, ei1 = jax.jvp(pol, (ds,), (b2s,))[1]
    b1, c11, c12 = (z3, z3, z3) if turn is None else (turn[0], sg(turn[1]), sg(turn[2]))
    er0, ei0 = (z3, z3) if turn is None else jax.jvp(pol, (ds,), (sg(b1),))[1]
    ax, dx = sg(axis), jnp.sum(sg(axis) * ds)  # the place's width across the ray: the chain's first increment
    G = jnp.zeros(2, ds.dtype).at[0].set(jnp.sum(ax * ax) - dx * dx)
    return Chain(A=jnp.stack([axis, z3], 1), B=jnp.stack([b1, b2], 1), CA=jnp.zeros((3, 3), ds.dtype),
                 CB=jnp.stack([c11, c12, jnp.sum(a_s * ds) * a_s - ds], 1), h=jnp.stack([sg(hf), z]),
                 ht=jnp.stack([sg(tf), z]), Er=sg(jnp.stack([er0, er1], 1)), Ei=sg(jnp.stack([ei0, ei1], 1)), xo=x,
                 DU=jnp.zeros((2, 2), ds.dtype), Vf=z, Lf=jnp.stack([jnp.ones((), ds.dtype), z]),
                 Ao=sg(jnp.stack([axis, z3], 1)), G=G,
                 No=sg(jnp.stack([jnp.sum(ax * ax) - dx * dx, z, jnp.sum(b2s * b2s)])),
                 Q=jnp.eye(2, dtype=ds.dtype), L=z)  # fmt: skip


def place_move(ch, du):
    """Return the source's place move at an end of the chain whose variables move by du: Vf + Lf . du (value 0)."""
    return ch.Vf + jnp.sum(sg(ch.Lf) * du)


def jet(f, x, d, ch):
    """Return (f, [f_1, f_2], [f_11, f_12, f_22]) of f(x, d) along the chain's columns.

    First derivatives live (their parameter dependence is carried), second derivatives values (they only multiply
    zero-valued corrections).
    """
    V = [(ch.A[:, i], ch.B[:, i]) for i in range(2)]
    C = [(ch.CA[:, k], ch.CB[:, k]) for k in range(3)]
    out = f(x, d)
    F1 = [jax.jvp(f, (x, d), v)[1] for v in V]
    xs, ds = sg(x), sg(d)
    Vs = [(sg(a), sg(b)) for a, b in V]
    F2 = []
    for k, (i, j) in enumerate(PAIRS):

        def inner(x_, d_, i=i):
            return jax.jvp(f, (x_, d_), Vs[i])[1]

        t2 = jax.jvp(inner, (xs, ds), Vs[j])[1]
        t1 = jax.jvp(f, (xs, ds), (sg(C[k][0]), sg(C[k][1])))[1]
        F2.append(jax.tree_util.tree_map(lambda a, b: a + b, t2, t1))
    return out, F1, F2


def motion(ch, t):
    """Return (2,) the motions a segment of length t sums into its end's columns, |A_i| + |t| |B_i| (values): the scale
    against which the end's Jacobian is resolved (``lumen.transport.pin``)."""
    return jnp.sqrt(jnp.sum(sg(ch.A) ** 2, 0)) + jnp.abs(sg(t)) * jnp.sqrt(jnp.sum(sg(ch.B) ** 2, 0))


def surface_end(ch, d, y, n, Y, Y2, valid, t, r0, free=False):  # noqa: PLR0913 -- the end and its segment
    """Return (du, weight factor) that pin the end y (live, on a fixed surface of normal n) by moving u.

    Y = (dy/du_1, dy/du_2) live, Y2 the second derivatives (values), t the segment's length (the columns' ``motion``),
    ``r0`` (m) the taper's radius; ``free``: the ray lies in the surface (``lumen.geometry.surface_id.in_face``), so Y
    does not and no move of u holds the end: it co-moves, and pays the anchors' divergence whole;
    du has value 0, the factor value 1. The field is the exact pin tapered to co-moving near the chain's origin
    (``lumen.transport.pin``); the factor is exp(div V + h . V) and the anchors' divergence times the end's co-moving
    share (``Chain.DU``).
    """
    held = valid & jnp.logical_not(free)
    (V0, dV), w0, ok = pin.surface_reference(ch, d, list(Y), list(Y2), y, n, held, motion(ch, t), r0)
    du = jnp.where(ok, V0, 0.0)
    lw = jnp.where(ok, dV[0, 0] + dV[1, 1] + jnp.sum(sg(ch.h) * du), 0.0) + _anchor_share(ch, w0, ok, valid)
    return du, jnp.where(ok | valid, jnp.exp(lw - sg(lw)), 1.0)


def anchor_field(ch, y, n, valid, mo, seg, r0):  # noqa: PLR0913 -- the vertex and its segment
    """Return (du, DU): the anchor's value-zero move of u at a deterministic vertex y (on the fixed surface of normal
    n) and the derivative (2, 2) of the composed move so far (value 0); ``mo`` the motions that formed the vertex's
    columns (``motion`` of the segment that met it), ``seg`` that segment's (chain, direction) at its start, ``r0`` the
    surface end's taper radius.

    The move V is surface_end's field without its weight factor, but holds a focused direction longer (``pin``). A move
    of u evaluated at the sample is a field over u, not a constant translation: where a later end co-moves the composed
    field U' = V + C U keeps the share C of the moves before, and their divergence is that end's to pay
    (``surface_end`` / ``volume_end``: tr(C dU/du)). Where the later end is pinned exactly the move is a pure gauge.
    """
    Ys = [sg(ch.A[:, i]) for i in range(2)]
    t1, t2 = frames.basis(sg(n))
    M = jnp.stack([jnp.stack([jnp.sum(t * v) for v in Ys]) for t in (t1, t2)])
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    scale = jnp.sqrt(jnp.sum(Ys[0] * Ys[0]) * jnp.sum(Ys[1] * Ys[1]))  # |A1| |A2|: det's own units
    ok = valid & (jnp.abs(det) > ANCHOR_COND * scale) & (scale > 0.0)
    Y2 = [ch.CA[:, k] for k in range(3)]
    (V0, dV), w0, ok2 = pin.surface_reference(*seg, [ch.A[:, 0], ch.A[:, 1]], Y2, y, n, ok, mo, r0, anchor=True)
    ok = ok & ok2
    return jnp.where(ok, V0, 0.0), jnp.where(ok, dV, 0.0) + jnp.where(ok, w0, jnp.eye(2, dtype=w0.dtype)) @ ch.DU


def _anchor_share(ch, w0, ok, valid):
    """Return the anchors' divergence the end pays: its co-moving share (1 where valid but not pinned) of
    dU/du, traced."""
    return jnp.where(valid, jnp.sum(jnp.where(ok, w0, jnp.eye(2, dtype=w0.dtype)) * ch.DU.T), 0.0)


def rebase(ch, du):
    """Return the chain's first-order fields at u + du (A, B moved by CA, CB; value unchanged, du of value 0), the
    source's place moved with it (``Vf``).

    A chain whose second derivatives left float32 is forgotten after this (``widening``, ``forget``), by a ``where`` on
    its columns: in reverse mode their zero cotangents would still meet CA, CB here (0 * inf). It is moved by du's
    value only.
    """
    CA, CB = sg(ch.CA), sg(ch.CB)
    held = jnp.all(jnp.isfinite(CA)) & jnp.all(jnp.isfinite(CB))
    dx = jnp.where(held, du, sg(du))

    def m(C):
        return jnp.stack([C[:, 0] * dx[0] + C[:, 1] * dx[1], C[:, 1] * dx[0] + C[:, 2] * dx[1]], 1)

    return ch._replace(A=ch.A + m(CA), B=ch.B + m(CB), Vf=place_move(ch, du))


def regauge(ch):
    """Return the chain in coordinates u = L u' whose first-order columns K = [A; B] (6 x 2) are orthonormal.

    A value-neutral linear change of u: the field V is defined geometrically (the end held in space) and div V and h . V
    are invariant under it. L is the inverse of K's Gram-Schmidt factor, a stop-gradient function of the values. A chain
    carried through many deterministic vertices grows by the paths' magnification at each (past float32's range after
    ~20 bounces between convex windows) and turns its two columns towards one direction (grazing reflections), where a
    pinned end's solve reads rounding. Columns (A, B, Er, Ei, Ao, the row Lf) transform as X L, the second derivatives
    as L^T C L per row, the covectors h, ht as L^T h, DU as L^-1 DU L, Q as L^-1 Q. Columns with no finite,
    independent directions stay. G is kept along u0, which no gauge changes.
    """
    K = jnp.concatenate([sg(ch.A), sg(ch.B)], 0)
    m = jnp.max(jnp.abs(K))
    ok = (m > 0.0) & jnp.isfinite(m)
    m = jnp.where(ok, m, 1.0)
    k1, k2 = K[:, 0] / m, K[:, 1] / m
    n1 = jnp.sqrt(jnp.sum(k1 * k1))
    a = jnp.sum(k1 * k2) / jnp.where(n1 > 0.0, n1 * n1, 1.0)
    r = k2 - a * k1
    n2 = jnp.sqrt(jnp.sum(r * r))
    ok = ok & (n1 > 0.0) & (n2 > 0.0)
    c1, c2 = 1.0 / jnp.where(ok, n1 * m, 1.0), 1.0 / jnp.where(ok, n2 * m, 1.0)
    a = jnp.where(ok, a, 0.0)

    def cols(X):
        return jnp.stack([X[..., 0] * c1, (X[..., 1] - a * X[..., 0]) * c2], -1)

    def sec(C):  # pairs 11, 12, 22
        c12 = C[:, 1] - a * C[:, 0]
        return jnp.stack([C[:, 0] * c1 * c1, c12 * c1 * c2, (C[:, 2] - a * (C[:, 1] + c12)) * c2 * c2], 1)

    def rows(X):  # L^-1 X
        return jnp.stack([(X[0] + a * X[1]) / c1, X[1] / c2])

    return ch._replace(A=cols(ch.A), B=cols(ch.B), CA=sec(ch.CA), CB=sec(ch.CB), h=cols(ch.h), ht=cols(ch.ht),
                       Er=cols(ch.Er), Ei=cols(ch.Ei), Lf=cols(ch.Lf), Ao=cols(ch.Ao),
                       DU=rows(cols(ch.DU)), Q=rows(ch.Q))  # fmt: skip


def widening(ch):
    """Return the beam's mean accumulated width at the chain's vertex against straight light's after the same path (a
    value; at most 1 in empty space, whatever the detector's size); inf where float32 no longer holds the chain."""
    no, l2 = sg(ch.No), sg(ch.L) ** 2
    n2 = jnp.stack([no[0] + l2 * no[1], l2 * no[2]])  # straight light's columns, squared (``pin.near_focus``)
    w2 = jnp.sum(sg(ch.G) / jnp.where(n2 > 0.0, n2, 1.0) * (n2 > 0.0)) / 2.0
    on = jnp.isfinite(w2)
    for a in (ch.A, ch.B, ch.CA, ch.CB, ch.DU):
        on = on & jnp.all(jnp.isfinite(sg(a)))
    return jnp.where(on, jnp.sqrt(jnp.where(on, w2, 1.0)), jnp.inf)


def forget(ch):
    """Return the chain of a ray that no longer depends on its variables (every column 0: its ends do not move)."""
    z = jax.tree_util.tree_map(jnp.zeros_like, ch)
    return z._replace(xo=sg(ch.xo), Vf=ch.Vf, Q=sg(ch.Q), No=sg(ch.No), L=sg(ch.L))


def forgotten(ch):
    """Return whether the chain was forgotten (a live chain's direction always depends on its variables)."""
    return jnp.all(sg(ch.B) == 0.0)


def volume_end(ch, x, d, s, valid, r0, sn=None, tex=None):  # noqa: PLR0913 -- the end and its context
    """Return (du, ds, factor) that pin the free-path end x + s d (in the world frame) by moving (u, s).

    The exact pin tapered to co-moving near the chain's origin (``lumen.transport.pin.volume_reference``); the factor is
    exp(div V + h . V_u) (the free path's own density is read live at s + ds by the step). ``sn``: the normal of the
    fixed surface the segment starts on, or None (in the volume); ``tex``: (distance from x to the next surface along
    d, its u-derivative), the wall factor's wall.
    """
    (V0, dV), w0, ok = pin.volume_reference(ch, x, d, s, valid, r0, sn, tex)
    du, dsv = jnp.where(ok, V0[:2], 0.0), jnp.where(ok, V0[2], 0.0)
    lw = jnp.where(ok, dV[0, 0] + dV[1, 1] + dV[2, 2] + jnp.sum(sg(ch.h) * du), 0.0) + _anchor_share(ch, w0, ok, valid)
    return du, dsv, jnp.where(ok | valid, jnp.exp(lw - sg(lw)), 1.0)


def moved(v, dv_du, du):
    """Return a quantity at the chain's end with u moved: v + (dv/du) du (value v)."""
    return v + jnp.sum(sg(dv_du) * du, -1)


def fresh_state(ch, d, er0, ei0, unpolarised):
    """Return the chain with a state just drawn for an unpolarised photon carried along d (its sensitivity)."""

    def tr(E):
        return -sg(d)[:, None] * jnp.sum(sg(E)[:, None] * ch.B, 0)[None, :]

    return ch._replace(Er=jnp.where(unpolarised, tr(er0), ch.Er), Ei=jnp.where(unpolarised, tr(ei0), ch.Ei))


def free_path_end(ch, ray, s, pol0, valid, r0, sn=None, tex=None):  # noqa: PLR0913 -- the end and its context
    """Return the FreePathEnd pinned in the volume (``volume_end``; ``sn`` the normal of the surface the segment starts
    on, None in the volume; ``tex`` the wall factor's wall).

    ``ray`` = (x, d); ``pol0`` = (er0, ei0). The end's position carries its remaining motion (the drawn value, the
    moved point's derivative): zero where it is pinned completely, the co-moving share where the taper is open (the
    next chain's origin moves with it).
    """
    x, d = ray
    s = jnp.where(valid, s, 0.0)  # no free path (up to 1e30 m in a clear medium): no arithmetic on it (reverse mode)
    y_s = x + s * d
    du_s, ds_s, f_s = volume_end(ch, x, d, s, valid, r0, sn, tex)
    er0, ei0 = pol0
    Y = ch.A + s * ch.B
    y_m = moved(y_s, Y, du_s) + sg(d) * ds_s
    return FreePathEnd(f=f_s, s=s + ds_s, wi=moved(d, ch.B, du_s), er=moved(er0, ch.Er, du_s),
                       ei=moved(ei0, ch.Ei, du_s), dt=jnp.sum(sg(ch.ht) * du_s),
                       x=sg(y_s) + jnp.where(valid, y_m - sg(y_m), 0.0), vf=place_move(ch, du_s))  # fmt: skip

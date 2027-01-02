"""The moving-source method's end field: the exact pin of a chain's end, tapered to co-moving near the chain's origin.

At a chain's end (a surface crossing, a free-path end) the variables u (and the free path s) are moved by the field

    V(v) = -(1 - c(v)) J(v)^-1 m(v),     w(r) = (1 - (r / R0)^2)^2 for r < R0, else 0,

of value 0, J the end's Jacobian over the variables (a surface end: its in-plane 2 x 2 over u; a free-path end: 3 x 3
over (u, s)), m the end's motion at fixed variables and c its co-moving share: the taper w(r) of the end's distance r
from the chain's origin, times (a free-path end) the wall factor (1 - (s / t_ex)^2)^2, t_ex the distance to the next
wall along the segment. Where c = 0 the end is fixed in space and so is every edge it can meet; where c = 1 it moves
with the source. The weight takes exp(div V + h . V), h the drawn density's log gradient.

- The taper keeps the variance finite where the end approaches its moving origin (the end's density has a 1 / r^2
  there). Its radius R0 is a fixed share of the geometry's size (``Model.taper``), one number for every sample.
  A free-path end needs it always (its distance has a density at 0: variance ~ mu / R0) and may take it wide: the wall
  factor holds the only edge it can meet. A surface end needs it only where the origins reach the surface (a track that
  crosses it: variance ~ 1 / R0; a point at height h has 1 / h^2 without it), and an edge inside its ball leaves its
  term out (docs/explanation/position-derivatives.md): so its radius is small.
- The wall factor holds an end that meets the next wall: a co-moving share there would leave the scattering / wall
  switch's own term out.
- c is ONE function of the chain's variables, so r is measured at the moved u, the origin's motion with u included
  (``Chain.Ao``: a sharp cone's place): an origin held at the sample gives the divergence a spurious term.
- J is inverted only where its determinant is resolved against J's own size (columns not parallel) and against the
  motions that formed them (``PIN_DET_REL``): an end that does not move with the variables, a path that retraces itself
  to the origin, co-moves.
- Near a focus of the light the end co-moves in the focused direction (``near_focus``), a 2 x 2 share.
"""

# ruff: noqa: N803 -- the module docstring's math names (J, M, Y, C) as arguments
from __future__ import annotations

import jax
import jax.numpy as jnp

from lumen._core import frames
from lumen.rules.choices import FOCUS, PIN_DET_REL

sg = jax.lax.stop_gradient
F32 = jnp.float32


def taper(r, r0):
    """Return w(r) = (1 - (r / r0)^2)^2 for r < r0, 0 beyond (C1 at r0); a radius never carries a derivative."""
    z = jnp.minimum(r / r0, 1.0)
    return (1.0 - z * z) ** 2


def _dist(p):
    q = jnp.sum(p * p)
    return jnp.sqrt(jnp.where(q > 0.0, q, 1.0)) * (q > 0.0)


def _pow2(M):
    """Return 2^-k (stop-gradient, exact) that brings max |M| to [1/2, 1): the inverse is formed in the matrix's own
    scale. Unscaled, the quotient rule's 1 / det^2 of a 2 x 2 with entries ~1e-11 (a segment of 1e-11 m: columns t B)
    is ~1e43, past float32's range, while J^-1 and its derivative are ~1e11: inf times a zero co-moving share is NaN.
    A power of 2 changes no bit of the inverse, its derivative or the decision (away from overflow and underflow)."""
    m = jnp.max(jnp.abs(sg(M)))
    _, e = jnp.frexp(jnp.where((m > 0.0) & jnp.isfinite(m), m, 1.0))
    return sg(jnp.ldexp(jnp.ones((), M.dtype), -e))


def _inv2(M, scale):
    """Return (M^-1, ok): ok where |det M| exceeds PIN_DET_REL times both |M|_F^2 (its columns not parallel) and
    ``scale``, the product of the motions that formed them (M not vanishing; ``moving_source.motion``; module
    docstring). Formed as (M s)^-1 s, s = ``_pow2(M)``: every intermediate in M's own scale."""
    s = _pow2(M)
    Mn = M * s
    det = Mn[0, 0] * Mn[1, 1] - Mn[0, 1] * Mn[1, 0]
    ok = jnp.isfinite(det) & (jnp.abs(det) > PIN_DET_REL * jnp.maximum(jnp.sum(Mn * Mn), (scale * s) * s))
    d = jnp.where(ok, det, 1.0)
    return (jnp.stack([jnp.stack([Mn[1, 1], -Mn[0, 1]]), jnp.stack([-Mn[1, 0], Mn[0, 0]])]) / d) * s, ok


def _inv3(J, scale):
    """Return (J^-1, ok) as ``_inv2`` for a 3 x 3, formed as (J s)^-1 s."""
    s = _pow2(J)
    Jn = J * s
    c0, c1, c2 = jnp.cross(Jn[:, 1], Jn[:, 2]), jnp.cross(Jn[:, 2], Jn[:, 0]), jnp.cross(Jn[:, 0], Jn[:, 1])
    det = jnp.dot(Jn[:, 0], c0)
    m2 = jnp.sum(Jn * Jn)
    ok = jnp.isfinite(det) & (jnp.abs(det) > PIN_DET_REL * jnp.maximum(m2 * jnp.sqrt(m2), ((scale * s) * s) * s))
    return (jnp.stack([c0, c1, c2]) / jnp.where(ok, det, 1.0)) * s, ok


def _along(C, v):
    """Return sum_k C_(i k) v_k as a (3, 2): the columns' derivative along v, C the pairs 11, 12, 22."""
    return jnp.stack([C[:, 0] * v[0] + C[:, 1] * v[1], C[:, 1] * v[0] + C[:, 2] * v[1]], 1)


def _across(X, d):
    return X - d[:, None] * (d @ X)[None, :]


def tube(ch, d, Y, Y2, v):
    """Return (J (3, 2), the ray's direction) at a segment's end with u moved by v: the end's columns across the ray.

    ``Y`` (3, 2), ``Y2`` (3, 3) the end's columns and their derivatives, ``ch``, ``d`` the chain and the direction at
    the segment's start (values).
    """
    dv = d + ch.B @ v
    dv = dv / jnp.sqrt(jnp.sum(dv * dv))
    return _across(Y + _along(Y2, v), dv), dv


def spread(ch, d, t):
    """Return ``Chain.G`` at the end of a segment of length t (values): the segment's own squared widths across the
    ray, |t B|^2 along each variable the chain started with (``Chain.Q``), added to those before it.

    Along u0, segment by segment: in the gauge's coordinates the azimuth's width of a track that crosses a thin film
    (t ~ 10 um) is the small difference of terms as wide as the segment, and what is left of it is rounding.
    """
    b = sg(_across(t * (ch.B @ ch.Q), d))
    return sg(ch.G) + jnp.sum(b * b, 0)


def near_focus(J, m, r, ch, anchor=False):
    """Return (near, V, C): whether a direction of u is near a focus, the pin's move V of u for the end's motion m
    (across the ray) and its co-moving share C (2, 2).

    J^-1 grows near a focus (a caustic) as 1 / rho and the weight's div V as 1 / rho^2, rho the beam's width at the end
    in a direction, whose mean over directions does not exist. So a direction with rho < F (``FOCUS``) is let go, and
    only it. Widths are X = J Qn, in units of light straight from the chain's origin at the end's distance ``r``
    (``Chain.No``; Qn also undoes the chain's gauges, ``Chain.Q``): 1 in empty space. They are not compared with the
    beam's own width in other directions: a convex mirror stretches a beam in one direction and leaves the other as it
    was, which is no focus (Super-K). With K = X^T X (eigenvalues rho^2), C = f(K) and V = (1 - C) J^-1 m = h(K) X^T m,
    h(z) = (1 - f(z)) / z, in u's coordinates: nothing is divided by a small rho^2, and equal eigenvalues are the
    matrix's own polynomials.

    An end: f(z) = (1 - z / F^2)^2 below F^2, 0 beyond. An ``anchor``, the vertex the ends let go fall back to: f = 1
    below F^2 and falls to 0 at 4 F^2 (as 1 - w^2 (3 - 2 w)). Were it the end's own f, each of the vertices a path
    meets inside one focus would hold another share of the motion the last had let go, and after a few the end would be
    held at the focus after all.
    """
    one, top = jnp.eye(2, dtype=J.dtype), 4.0  # top: an anchor holds the direction beyond it, in units of F^2
    no, r2 = sg(ch.No), jnp.where(r > 0.0, r * r, 1.0)  # at the origin itself the end co-moves
    n2 = jnp.stack([no[0] + r2 * no[1], r2 * no[2]])  # straight light's columns, squared
    Qn = sg(ch.Q) / jnp.sqrt(jnp.where(n2 > 0.0, n2, 1.0))
    dq = Qn[0, 0] * Qn[1, 1] - Qn[0, 1] * Qn[1, 0]
    on = jnp.all(n2 > 0.0) & jnp.isfinite(1.0 / sg(dq))
    Qn = jnp.where(on, Qn, one)
    X = J @ Qn / FOCUS
    on = on & jnp.isfinite(sg(jnp.sum(X * X)) ** 2)  # (so are K's eigenvalues and their squares)
    X = jnp.where(on, X, 0.0)
    K, Km = jnp.where(on, X.T @ X, 2.0 * top * one), X.T @ m / FOCUS
    a = jnp.cross(X[:, 0], X[:, 1])
    t, p = 0.5 * (K[0, 0] + K[1, 1]), jnp.where(on, jnp.sum(a * a), (2.0 * top) ** 2)  # det K without its cancellation
    q = t * t - p
    hi = t + jnp.where(q > 0.0, jnp.sqrt(jnp.where(q > 0.0, q, 1.0)), 0.0)
    lo = p / jnp.where(hi > 0.0, hi, 1.0)
    Qi = _adj(Qn) / jnp.where(on, dq, 1.0)
    if not anchor:
        near = on & (lo < 1.0)
        # each branch's inputs replaced where it is not taken (surface_reference): a stretched beam's overflow there
        K, lo, hi = jnp.where(near, K, one), jnp.where(near, lo, 0.0), jnp.where(near, hi, 0.0)
        both = hi < 1.0
        Kb = jnp.where(both, K, one)
        hs, gap = jnp.where(both, 2.0, hi), jnp.where(both | (hi <= lo), 1.0, hi - lo)  # one below F^2, one above
        C = jnp.where(both, (one - Kb) @ (one - Kb), (1.0 - lo) ** 2 / gap * (hs * one - K))
        g = jnp.where(both, 2.0 * one - Kb, (2.0 - lo) * one + (1.0 / hs - 2.0 + lo) / gap * (K - lo * one))
        return near, Qn @ (g @ Km), Qn @ C @ Qi

    def held(z):  # 1 - f between the two ends of the fall, z a number or a matrix's
        unit = one if jnp.ndim(z) else 1.0
        w = (z - unit) / (top - 1.0)
        return w @ w @ (3.0 * unit - 2.0 * w) if jnp.ndim(z) else w * w * (3.0 - 2.0 * w)

    near, low = on & (lo < top), lo < 1.0
    # both let go (P = 0): nothing reads the eigenvalues, as above. An anchor ~1e-7 m from the chain's origin has both
    # near 0 and equal to rounding, where the derivative's 1 / gap^2 leaves float32: inf times ph = 0
    both = hi < 1.0
    K, lo, hi = jnp.where(both, one, K), jnp.where(both, 0.0, lo), jnp.where(both, 1.0, hi)
    split = (lo < 1.0) | (hi > top)  # the eigenvalues in different pieces: P by their projectors
    gap = jnp.where(split & (hi > lo), hi - lo, 1.0)
    ph = jnp.where(hi < 1.0, 0.0, jnp.where(hi > top, 1.0, held(jnp.clip(hi, 1.0, top))))
    P1 = ph / gap * (K - lo * one)  # lo let go completely
    P2 = one - (1.0 - held(jnp.clip(lo, 1.0, top))) / gap * (hi * one - K)  # hi held completely
    P = jnp.where(low, P1, jnp.where(split, P2, held(jnp.where(split, one, K))))
    Ki = _adj(K) / jnp.where(low, 1.0, p)
    g = jnp.where(low, P1 / jnp.where(hi > 1.0, hi, 1.0), P @ Ki)
    return near, Qn @ (g @ Km), Qn @ (one - P) @ Qi


def _adj(M):
    return jnp.stack([jnp.stack([M[1, 1], -M[0, 1]]), jnp.stack([-M[1, 0], M[0, 0]])])


def surface_reference(ch, d, Y, Y2, y, n, on, motion, r0, anchor=False):  # noqa: PLR0913 -- the end, chain
    """Return ((V0 (2,), dV (2, 2)), w0, ok): the tapered exact pin of a surface end and the taper and solve's state.

    ``ch``, ``d``: the chain and the direction at the segment's start. Y = [y_1, y_2] the end's columns along u
    (live), Y2 its second derivatives (pairs 11, 12, 22; values), y the end (live), n the surface's normal,
    ``motion`` (2,) the motions that formed the columns (``moving_source.motion``: J is solved only where it does not
    vanish against them). ``on`` False: zero, w0 = 1 (co-moving). The taper (radius ``r0``, m) is a function
    of the end's distance from the chain's origin, both at the moved u (one field over u for every sample). w0 (2, 2)
    is the share of the chain's earlier move the end keeps; ``anchor``: the end is an anchor (``near_focus``).
    """
    T = jnp.stack(frames.basis(sg(n)))
    Ys = [sg(c) for c in Y]
    Y2s = [sg(c) for c in Y2]
    pair = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}
    M = T @ jnp.stack(Ys, 1)
    dM = [T @ jnp.stack([Y2s[pair[(0, k)]], Y2s[pair[(1, k)]]], 1) for k in range(2)]
    r = T @ (y - sg(y))
    dr = [T @ (Y[k] - Ys[k]) for k in range(2)]
    y0, x0 = sg(y), sg(ch.xo)
    # off (no pin) or not finite: every input replaced before any arithmetic, so that no masked branch holds an inf or
    # NaN (reverse mode would multiply it by the mask's zero cotangent)
    fin = jnp.all(jnp.isfinite(M)) & jnp.all(jnp.isfinite(jnp.stack(dM))) & jnp.all(jnp.isfinite(y0))
    on = on & fin & jnp.all(jnp.isfinite(sg(r))) & jnp.all(jnp.isfinite(sg(jnp.stack(dr))))
    M = jnp.where(on, M, jnp.eye(2, dtype=M.dtype))
    dM = [jnp.where(on, a, 0.0) for a in dM]
    held = jax.tree_util.tree_map(lambda a: jnp.where(on, sg(a), jnp.zeros_like(a)), ch)
    ds = jnp.where(on, sg(d), jnp.zeros_like(d).at[2].set(1.0))
    Y2o = jnp.where(on, jnp.stack(Y2s, 1), 0.0)
    r = jnp.where(on, r, 0.0)
    dr = [jnp.where(on, a, 0.0) for a in dr]
    y0 = jnp.where(on, y0, x0)
    Ys = [jnp.where(on, a, 0.0) for a in Ys]
    Xo = [jnp.where(on, sg(ch.Ao[:, k]), 0.0) for k in range(2)]
    scale = sg(motion[0] * motion[1])
    ok = _inv2(M, scale)[1] & on
    M = jnp.where(ok, M, jnp.eye(2, dtype=M.dtype))  # a singular, vanishing or overflowing J: no inverse (masked)

    m0 = jnp.where(on, y - sg(y), 0.0)
    dm = jnp.where(on, jnp.stack([Y[k] - sg(Y[k]) for k in range(2)], 1), 0.0)
    Yo, one = jnp.stack(Ys, 1), jnp.eye(2, dtype=M.dtype)

    def dist(v):
        return _dist(y0 + (Ys[0] - Xo[0]) * v[0] + (Ys[1] - Xo[1]) * v[1] - x0)

    def focus(v):  # the end's whole motion: a curved surface's tangent plane turns with v
        J, dv = tube(held, ds, Yo, Y2o, v)
        return near_focus(J, _across((m0 + dm @ v)[:, None], dv)[:, 0], dist(v), held, anchor)

    def f(v):
        Mv = M + dM[0] * v[0] + dM[1] * v[1]
        rv = r + dr[0] * v[0] + dr[1] * v[1]
        w = taper(dist(v), r0)
        Mi, okv = _inv2(Mv, scale)
        near, Vf, _ = focus(v)
        return -(1.0 - w) * jnp.where(near, Vf, jnp.where(okv, Mi @ rv, 0.0))

    z = jnp.zeros(2, F32)
    near, _, C = focus(z)
    w0 = jnp.where(ok, one - (1.0 - taper(_dist(y0 - x0), r0)) * (one - jnp.where(near, C, 0.0)), one)
    zero = lambda a: jnp.where(ok, a, 0.0)  # noqa: E731
    return (zero(f(z)), zero(jax.jacfwd(f)(z))), w0, ok


def volume_reference(ch, x, d, s, on, r0, sn=None, tex=None):  # noqa: PLR0913, PLR0915 -- one field
    """Return ((V0 (3,), dV (3, 3)), w0, ok): the tapered exact pin of a free-path end y = x + s d over (u, s).

    The chain's columns A, B (live) and CA, CB (values) give the end's columns Y_u = A + s B, Y_s = d and their
    derivatives (d Y_u / d u_k = CA_k + s CB_k, d Y_u / d s = B, d Y_s / d u_k = B_k); m the live offsets. ``on`` False:
    zero, w0 = 1 (co-moving). w0 is the end's co-moving share (the anchors' divergence is paid with it:
    ``moving_source._anchor_share``).

    ``sn`` (3,) or None: the normal of the fixed surface the segment starts on (None: it starts in the volume, at a
    chain's origin). A point that stays on a fixed surface moves in its tangent plane, and so do its u-columns: their
    normal components (start's offset and A's values) are exactly 0, and the solve is made in the frame (t1, t2, sn)
    with those two set to 0 instead of float32 rounding (~1e-7 of the start's motion). The free path's change ds is
    then O(s) as it is exactly; with the rounding kept, the end's density term -mu ds is rounding times mu, which an
    optically thick medium (a 25 um wavelength-shifting film, mu ~ 1e14 /m) turns into ~1e7 per unit motion.

    ``r0``: the taper's radius (m). ``tex``: (t_ex, dt_ex/du) the next wall along the segment (None: none), for the
    wall factor (module docstring).
    """
    s = jnp.where(on & jnp.isfinite(s), s, 0.0)  # off: no arithmetic on a masked free path (see surface_reference)
    A, B, CA, CB = ch.A, ch.B, sg(ch.CA), sg(ch.CB)
    Ao = jnp.where(on, sg(ch.Ao), 0.0)  # the origin's columns: the distance to it at the moved u (surface_reference)
    fin = jnp.all(jnp.isfinite(sg(A))) & jnp.all(jnp.isfinite(sg(B))) & jnp.all(jnp.isfinite(CA)) \
        & jnp.all(jnp.isfinite(CB)) & jnp.all(jnp.isfinite(sg(x))) & jnp.all(jnp.isfinite(sg(d)))  # fmt: skip
    on = on & fin
    z = lambda a: jnp.where(on, a, jnp.zeros_like(a))  # noqa: E731
    A, B, CA, CB, x = z(A), z(B), z(CA), z(CB), z(x)
    d = jnp.where(on, d, jnp.zeros_like(d).at[2].set(1.0))  # (derived from d: no constant baked into the kernel)
    As, Bs, ds_ = sg(A), sg(B), sg(d)
    xs = sg(x)
    y0 = xs + s * ds_
    x0 = jnp.where(on, sg(ch.xo), y0)
    if sn is None:
        T, keep, T_on = jnp.eye(3, dtype=As.dtype), jnp.ones(3, As.dtype), jnp.bool_(False)
    else:
        n_ = sg(sn)
        n_ok = jnp.all(jnp.isfinite(n_)) & (jnp.sum(n_ * n_) > 0.5)
        n_ = jnp.where(n_ok, n_, jnp.zeros_like(n_).at[2].set(1.0))
        T = jnp.where(n_ok, jnp.stack([*frames.basis(n_), n_]), jnp.eye(3, dtype=As.dtype))
        T_on = n_ok
        keep = jnp.where(n_ok, jnp.ones(3, As.dtype).at[2].set(0.0), 1.0)  # the start's normal row: exactly 0
        # (built from ops, not a literal array: the photon loop closes over no float array)

    # in the frame T (rows t1, t2, sn): the start's offset and A's value columns without their normal components
    xt_f = keep * (T @ (x - xs))
    As_f = keep[:, None] * (T @ As)
    Bs_f, d_f = T @ Bs, T @ ds_
    CA_f, CB_f = T @ CA, T @ CB
    Yu_t_f = T @ ((A - As) + s * (B - Bs))  # the columns' live parts (value 0)
    d_t_f = T @ (d - ds_)
    J0 = jnp.concatenate([As_f + s * Bs_f, d_f[:, None]], 1)
    # the motions that formed the columns: |A_i| + s |B_i| (u), |d| = 1 (s)
    scale = jnp.prod(jnp.sqrt(jnp.sum(As * As, 0)) + s * jnp.sqrt(jnp.sum(Bs * Bs, 0)))
    ok = _inv3(J0, scale)[1] & on
    eye = jnp.eye(3, dtype=J0.dtype)
    if tex is None:
        t_ex0, t_u = jnp.asarray(jnp.inf, As.dtype), jnp.zeros(2, As.dtype)
    else:
        t_ex0, t_u = sg(tex[0]), sg(tex[1])
        far = on & jnp.isfinite(t_ex0) & (t_ex0 > 0.0) & jnp.all(jnp.isfinite(t_u))
        t_ex0, t_u = jnp.where(far, t_ex0, jnp.inf), jnp.where(far, t_u, 0.0)

    def wall(v):
        """(1 - (s / t_ex)^2)^2 of the moved end: 0 where it meets the next wall, 1 with no wall."""
        te = t_ex0 + jnp.sum(t_u * v[:2])
        okt = jnp.isfinite(te) & (te > 0.0)
        z_ = jnp.clip(jnp.where(okt, (s + v[2]) / jnp.where(okt, te, 1.0), 0.0), 0.0, 1.0)
        return (1.0 - z_ * z_) ** 2

    I2 = jnp.eye(2, dtype=As.dtype)
    e_f = T @ jnp.where(T_on, T[2], ds_)  # the coordinate the free path holds whatever u does (frame T)

    def dist(v):
        return _dist(y0 + (As + s * Bs - Ao) @ v[:2] + ds_ * v[2] - x0)

    def focus(v, m):  # m the end's motion (frame T)
        dv = ds_ + Bs @ v[:2]
        dv = dv / jnp.sqrt(jnp.sum(dv * dv))
        J = _across(As + _along(CA, v[:2]) + (s + v[2]) * (Bs + _along(CB, v[:2])), dv)
        return near_focus(J, _across((m @ T)[:, None], dv)[:, 0], dist(v), ch)

    def f(v):
        vu, vs = v[:2], v[2]
        Yu = As_f + _along(CA_f, vu) + (s + vs) * (Bs_f + _along(CB_f, vu))
        Ysv = d_f + Bs_f @ vu
        J = jnp.where(ok, jnp.concatenate([Yu, Ysv[:, None]], 1), eye)  # masked: no inverse of a bad J taken
        m = xt_f + s * d_t_f + Yu_t_f @ vu + d_t_f * vs
        share = taper(dist(v), r0) * wall(v)  # co-moving
        Ji, okv = _inv3(J, scale)
        near, Vu, _ = focus(v, m)
        es = jnp.dot(e_f, Ysv)  # near a focus the free path holds the end's coordinate along e_f
        Vs = (jnp.dot(e_f, m) - jnp.dot(e_f, Yu @ Vu)) / jnp.where(es != 0.0, es, 1.0)
        V = jnp.where(near, jnp.concatenate([Vu, Vs[None]]), jnp.where(okv, Ji @ m, 0.0))
        return -(1.0 - share) * V

    z = jnp.zeros(3, F32)
    w0 = jnp.where(on, taper(_dist(y0 - x0), r0), 1.0)
    near, _, C = focus(z, jnp.zeros(3, As.dtype))
    w0 = jnp.where(on & ok, I2 - (1.0 - w0 * wall(z)) * (I2 - jnp.where(near, C, 0.0)), I2)  # the end's co-moving share
    zero = lambda a: jnp.where(ok, a, 0.0)  # noqa: E731
    return (zero(f(z)), zero(jax.jacfwd(f)(z))), w0, ok

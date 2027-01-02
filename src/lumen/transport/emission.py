"""The emission layer's boundary term: the derivative of light emitted along segments that cross visible boundaries.

A source along straight segments draws each photon's segment i and place f in (0, 1) on it: its light is
sum_i int_0^1 W_i rho_i(f) F(x_i(f)) df, F a photon's expected deposit from its emission point. F jumps where x_i(f)
crosses a visible boundary (a film, a wall), at places f_k(theta) that move with the segments. For any smooth field V(f)
by which the places move (value 0), the derivative is the photons' own, moved by V and weighted by its divergence, plus
its flux through every boundary b of f's domain: sum_b (df_b/dtheta - V(f_b)) [W rho F]_b.

    cr = crossings(model64, ops64, starts, ends, lit)        # at the run's values, once per run, in float64
    e = boundary(u, i, f, cr, a, b, light, p)                # each photon: its segment, place (moved), weight factor

The field (``comoving``): on a segment with crossings the photons move with them, elsewhere they stay. So no crossing
term remains, an optically thick film's boundary layer moves with its photons, and no divergence grows near a segment's
end. The flux through those segments' two ends is estimated by rows: a share of the photons emitted there, 0 in value.
A sharp cone (``cone_boundary``) moves its photons' places further by its pin's field
(``lumen.transport.moving_source.cone_start``), so its rows sit at every segment's ends and on both sides of every
crossing; the two sides of a crossing and of a step list's joint are a photon pair at common random numbers. A row at a
face starts on it as a photon that has just met it does, in its side's volume with the face's code and normal, and is
read as that side's one-sided limit (``lumen.transport.step``). Reasons: docs/dev/decisions.md, 34.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from lumen._core import rng
from lumen._core.rng import EDGE_STREAM, EDGE_UNIFORMS
from lumen._core.safe import safe_div, traced
from lumen.record import EdgeRow
from lumen.rules import navigation
from lumen.rules.choices import CONE_BOUNDARY_SHARE as CONE_SHARE
from lumen.rules.choices import EMISSION_BOUNDARY_SHARE as SHARE
from lumen.rules.choices import EMISSION_SEGMENT_CROSSINGS as SEGMENT_CROSSINGS

F32, I32 = jnp.float32, jnp.int32
_CODES = ("vb", "va", "v0", "v1", "srf", "srf0", "srf1")  # crossings' volumes and faces (padding: -1, none)
sg = jax.lax.stop_gradient


def _axes(a, b):
    """Return (unit axes, lengths) of the segments a -> b."""
    ln = jnp.linalg.norm(b - a, axis=-1)
    return (b - a) / jnp.where(ln > 0.0, ln, 1.0)[..., None], ln


def crossings(model, ops, starts, ends, lit=None, backend="auto"):  # noqa: PLR0915
    """Return the visible crossings of the segments ``starts`` -> ``ends`` (N, 3), decided in float64.

    ``model``, ``ops``: the run's detector with its navigator in float64 (``lumen.api._crossings``, which also turns
    JAX's 64-bit mode on for the walk). Each segment is walked by that navigator's query from its start (the start's
    volume located there, a face the start lies on decided by the direction, as the navigator decides every start) to
    past its end, ``r`` the float64 navigator's own on-face reach at the segment's scale (``K_ON`` bands of float64: ~4
    nm). A face it meets at arc s is
    - behind the start (s <= r: the start lies on it to float64; the start's piece is the volume after it),
    - at the end (s >= L - r: the end lies on it),
    - else a crossing of the segment (r < s < L - r), with the volumes before and after it.
    No margin before the start, no capture of a face near an end, no back-off: a face near an end is the end's (the
    piece's side is its own, one-sided), or a crossing strictly inside the segment, decided to float64. A face at a node
    (within r of the place where one segment ends and the next starts, their volumes there different) is the later
    segment's crossing at s = 0 (one owner; the derivative at that kink lies between its one-sided ones). Faces behind a
    start are found by one float64 query from the start backwards (``_behind``).
    The photons' places are float32, on either side of a face within one float32 band of it (``navigation.band``: a few
    ulps): a photon from a segment's end that close to a face is on it, in the volume the walk gave that end, so the
    nearest such face is named. The distance is the end's from the face's plane, as the navigator's on-face rule reads
    it, not the one along the track: that is 1 / sin(angle) longer, so the walk and the query backwards reach ``GRAZE``
    bands, the shallowest angle the navigator still recognises a start's face at.
    Keys: ``s`` (N, K) arc lengths (float32 of the float64 arcs), ``count`` (N,), ``vb``, ``va`` (N, K) the volumes
    before / after each crossing, ``v0``, ``v1`` (N,) the volumes of each segment's first and last piece; the faces,
    each the navigator's code of the surface met with the normal its query gave (``Photon.srf``, ``sn``; the codes are
    the same in both precisions): ``srf`` (N, K), ``n`` (N, K, 3) each crossing's, ``srf0``, ``n0``, ``srf1``, ``n1``
    the one a segment's start / end lies on (-1: none). Eager only (the decisions are host values); every output is
    detached.
    """
    import numpy as np

    from lumen import run as runner  # the photon loop's engine (it imports the transport)

    starts, ends = sg(jnp.asarray(starts, F32)), sg(jnp.asarray(ends, F32))
    if traced(starts) or traced(ends):
        raise NotImplementedError("simulate: the position derivative of a source along segments finds the segments' "
                                  "crossings on the host, so its positions must be concrete: take jax.jvp, "
                                  "jax.jacfwd or jax.grad of simulate outside jax.jit and outside a jax.vmap over the "
                                  "positions")  # fmt: skip
    F64 = jnp.float64
    a = np.asarray(starts, np.float32).astype(np.float64)
    b = np.asarray(ends, np.float32).astype(np.float64)
    nseg = a.shape[0]
    ln = np.linalg.norm(b - a, axis=1)
    u = (b - a) / np.where(ln > 0.0, ln, 1.0)[:, None]
    # a traced ``lit`` (a jax.vmap over a charge, an energy): every segment is walked; a dark one's boundaries weigh 0
    act = ln > 0.0 if lit is None or traced(lit) else (ln > 0.0) & np.asarray(sg(jnp.asarray(lit)), bool)
    r = navigation.K_ON * navigation.band(np.max(np.abs(a), -1) + ln, navigation.FLOAT64)  # float64's on-face reach
    near = navigation.band(np.max(np.abs(a), -1) + ln, navigation.FLOAT32)  # a float32 place's
    rows = dict(x0=jnp.asarray(a, F64), axis=jnp.asarray(u, F64), length=jnp.asarray(ln, F64),
                r=jnp.asarray(navigation.GRAZE * near, F64), active=jnp.asarray(act))  # fmt: skip

    def walk(k):
        return runner.per_segment(_walk, model, ops, rows, static=(k,), steps=k + 2, backend=backend)

    k = SEGMENT_CROSSINGS
    out = walk(k)
    while bool(jnp.any(out["over"])):  # room for every face of every segment
        k *= 2
        out = walk(k)
    t, cnt = np.asarray(out["t"], np.float64), np.asarray(out["count"])
    nn, fc = np.asarray(out["n"], np.float64), np.asarray(out["srf"], np.int32)
    vb, va, vs = np.asarray(out["vb"]), np.asarray(out["va"]), np.asarray(out["vs"])
    kw = t.shape[1]
    valid = np.arange(kw)[None] < cnt[:, None]
    behind = valid & (t <= r[:, None])
    at_end = valid & ~behind & (t >= (ln - r)[:, None])
    real = valid & ~behind & ~at_end  # (a face past the end only names the end's)
    last_b = np.where(behind.any(1), kw - 1 - np.argmax(behind[:, ::-1], 1), -1)
    v0 = np.where(last_b >= 0, va[np.arange(nseg), np.maximum(last_b, 0)], vs)
    back = runner.per_segment(
        _behind,
        model,
        ops,
        dict(x0=rows["x0"], axis=rows["axis"], r=rows["r"], v0=jnp.asarray(v0, I32), active=rows["active"]),
        steps=1 + 2,
        backend=backend,
    )
    back = {key: np.asarray(v) for key, v in back.items()}
    srf0, n0, srf1, n1 = _end_faces(act, t, u, ln, near, fc, nn, behind, real, last_b, valid, back)
    keep = [list(np.nonzero(real[j])[0]) for j in range(nseg)]
    # a face at a node is where the piece before it and the piece after it lie in different volumes (never told by the
    # face's code: two touching bodies' faces are one place with two codes): the later segment's crossing at s = 0
    extra = {}
    last_v = np.array([va[j, keep[j][-1]] if keep[j] else v0[j] for j in range(nseg)], np.int32)
    nodes = np.zeros(nseg, bool)
    if nseg > 1:
        nodes[:-1] = np.all(np.asarray(starts)[1:] == np.asarray(ends)[:-1], -1) & act[:-1] & act[1:]
    for j in np.nonzero(nodes & ((srf1 >= 0) | (np.roll(srf0, -1) >= 0)) & (last_v != np.roll(v0, -1)))[0]:
        if srf1[j] >= 0:  # one face for the crossing and for the later segment's start
            srf0[j + 1], n0[j + 1] = srf1[j], n1[j]
        extra[j + 1] = (n0[j + 1], srf0[j + 1], last_v[j], v0[j + 1])
    count = np.array([len(keep[j]) + (j in extra) for j in range(nseg)], np.int32)
    most = int(count.max()) if nseg else 0
    kk = 1 << max(most - 1, 0).bit_length()  # the most any segment has, as a power of two (few shapes to compile)
    s_o, n_o = np.zeros((nseg, kk), np.float64), np.zeros((nseg, kk, 3), np.float64)
    vb_o, va_o, fc_o = (np.full((nseg, kk), -1, np.int32) for _ in range(3))
    v1 = v0.copy()
    for j in range(nseg):
        ks, m = keep[j], 0
        if j in extra:
            n_o[j, 0], fc_o[j, 0], vb_o[j, 0], va_o[j, 0] = extra[j]
            v0[j], m = extra[j][2], 1
        for q_ in ks:
            s_o[j, m], n_o[j, m] = t[j, q_], nn[j, q_]
            vb_o[j, m], va_o[j, m], fc_o[j, m] = vb[j, q_], va[j, q_], fc[j, q_]
            m += 1
        v1[j] = va_o[j, m - 1] if m else v0[j]
    c32 = lambda x_, dt=F32: jnp.asarray(np.asarray(x_), dt)  # noqa: E731
    return dict(s=c32(s_o), n=c32(n_o), count=c32(count, I32), vb=c32(vb_o, I32), va=c32(va_o, I32), v0=c32(v0, I32),
                v1=c32(v1, I32), srf=c32(fc_o, I32), srf0=c32(srf0, I32), srf1=c32(srf1, I32),
                n0=c32(np.where((srf0 >= 0)[:, None], n0, 0.0)),
                n1=c32(np.where((srf1 >= 0)[:, None], n1, 0.0)))  # fmt: skip


def _end_faces(act, t, u, ln, near, fc, nn, behind, real, last_b, valid, back):  # noqa: PLR0913 -- the walk's
    """Return the nearest face within ``near`` of each segment's start and of its end: (code, normal), -1: none; the
    distance is the one from the face's plane, |arc| |n . u|.

    A start's: the last face the walk met behind it, its first crossing, or the one ``back`` met; an end's: its last
    crossing or the first face met past it (the faces of its last piece)."""
    import numpy as np

    nseg = len(ln)
    srf0, srf1, n0, n1 = *np.full((2, nseg), -1, np.int32), *np.zeros((2, nseg, 3))
    for j in np.nonzero(act)[0]:
        first, last = np.nonzero(real[j])[0][:1], np.nonzero(real[j])[0][-1:]
        ahead = [(abs(t[j, q]), fc[j, q], nn[j, q]) for q in first]  # (distance, code, normal)
        if last_b[j] >= 0:
            ahead.insert(0, (0.0, fc[j, last_b[j]], nn[j, last_b[j]]))
        if back["hit"][j]:
            ahead.append((float(back["t"][j]), int(back["srf"][j]), back["n"][j]))
        met = [*last, *np.nonzero(valid[j] & ~behind[j] & ~real[j])[0][:1]]
        past = [(abs(t[j, q] - ln[j]), fc[j, q], nn[j, q]) for q in met]
        for srf, n, faces in ((srf0, n0, ahead), (srf1, n1, past)):
            faces = [(d * abs(m @ u[j]), code, m) for d, code, m in faces]
            d, code, normal = min(faces, key=lambda f: f[0], default=(np.inf, -1, 0.0))
            if d <= near[j]:
                srf[j], n[j] = code, normal
    return srf0, n0, srf1, n1


def _behind(geom, reach, row):
    """Return whether a face lies behind a segment's start within ``row["r"]``: one query from the start backwards in
    the start piece's volume (hit, its distance t, normal n (3,), code srf)."""
    F = geom.nav.F
    q = geom.query(row["x0"], -row["axis"], jnp.asarray(reach, F), vol=row["v0"], last=-1, sn=jnp.zeros(3, F))
    hit = row["active"] & q["hit"] & (q["t"].astype(F) <= row["r"])
    return dict(hit=hit, t=q["t"].astype(F), n=q["normal"].astype(F), srf=q["item"].astype(I32))


def _walk(geom, reach, row, k: int):
    """Return one segment's float64 walk (``crossings``): every face along its axis from its start to ``row["r"]``
    past its end: arc t (k,), normal n (k, 3), code srf, volumes before / after (k,), the start's volume ``vs``,
    ``count`` and ``over`` (it met one more than k). Each query reaches as far as a photon's (``reach``). The walk ends
    after ``ZERO_STEPS_BEFORE_KILL`` zero-length crossings in a row (the step's stuck rule)."""
    F = geom.nav.F
    a, length, r = row["axis"], row["length"], row["r"]
    span = length + r
    reach = jnp.asarray(reach, F)

    def body(c):
        it, x, vol, last, sn, done, _, count, over, t_out, n_out, nz, vb_out, va_out, vs, srf_out = c
        q = geom.query(x, a, reach, vol=vol, last=last, sn=sn)
        t = q["t"].astype(F)
        vs = jnp.where(it == 0, q["vol_start"], vs).astype(I32)
        hit = q["hit"] & (t <= span - done)
        at = done + jnp.where(hit, t, 0.0)
        rec = hit & (count < k)
        slot = (jnp.arange(k) == count) & rec
        t_out = jnp.where(slot, at, t_out)
        n_out = jnp.where(slot[:, None], q["normal"].astype(F)[None], n_out)
        vb_out = jnp.where(slot, q["vol_before"].astype(I32), vb_out)
        va_out = jnp.where(slot, q["vol_after"].astype(I32), va_out)
        srf_out = jnp.where(slot, q["item"].astype(I32), srf_out)
        over = over | (hit & (count >= k))
        x = jnp.where(hit, x + jnp.where(hit, t, 0.0) * a, x)
        vol = jnp.where(hit, q["vol_after"], vol).astype(I32)
        last = jnp.where(hit, q["item"], last).astype(I32)
        sn = jnp.where(hit, q["normal"].astype(F), sn)
        nz = jnp.where(hit & (t <= navigation.ZERO_STEP_BANDS * navigation.step_band(x, geom.nav.prec)), nz + 1,
                       0).astype(I32)  # fmt: skip
        live = hit & ~over & (nz < navigation.ZERO_STEPS_BEFORE_KILL)
        return (it + 1, x, vol, last, sn, at, live, count + rec.astype(I32), over, t_out, n_out, nz, vb_out, va_out,
                vs, srf_out)  # fmt: skip

    m1, z = I32(-1), I32(0)
    c0 = (z, row["x0"], m1, m1, jnp.zeros(3, F), F(0.0), row["active"], z, jnp.bool_(False), jnp.zeros(k, F),
          jnp.zeros((k, 3), F), z, jnp.full(k, -1, I32), jnp.full(k, -1, I32), m1, jnp.full(k, -1, I32))  # fmt: skip
    c = jax.lax.while_loop(lambda c: c[6] & (c[0] <= k), body, c0)
    return dict(t=c[9], n=c[10], count=c[7], over=c[8], vb=c[12], va=c[13], vs=c[14], srf=c[15])


def _take(a, k):
    """Return a[j, k[j]] per row j of ``a`` (N, K, ...)."""
    return jnp.take_along_axis(a, k.reshape(-1, *([1] * (a.ndim - 1))), axis=1)[:, 0]


def uniforms(key, n: int, first_id=0):
    """Return (n, 2): photon first_id + i's boundary uniforms (``boundary``, ``cone_boundary``), from its own key
    folded with ``EDGE_STREAM``: none of the source's own uniforms changes."""
    ids = jnp.asarray(first_id, I32) + jnp.arange(n, dtype=I32)
    return jax.vmap(lambda i: rng.uniforms(jax.random.fold_in(rng.photon_key(key, i), EDGE_STREAM), EDGE_UNIFORMS))(ids)


class Rows(NamedTuple):
    """Each photon's emission by ``boundary`` or ``cone_boundary``: its segment ``i``, place ``f`` (a source photon's
    moved with its segment's crossings: live), weight ``factor`` (times the source's own weight of a photon at (i, f))
    and its ``edge`` (``lumen.record.EdgeRow``: a flux row or not, its side's volume, its face; a cone's its flux and
    pair). ``stretch`` (a cone's; value 1): d f / d g of the moved place f = g + Delta(g) over the drawn g. A chain that
    holds the place as a variable holds g, so its columns along the segment are those in f times it."""

    i: jax.Array
    f: jax.Array
    factor: jax.Array
    edge: EdgeRow
    stretch: jax.Array | None = None


def place(cr, a, b):
    """Return each crossing's place f_k on its segment (N, K) at the segments' values ``a``, ``b`` (N, 3): its value
    the walked crossing's s_k / l, its derivative the crossing's own on any surface. With x the segment at the walked
    arc and a its axis, s_k(theta) = s_k - n_k . (x(s_k) - sg(x(s_k))) / (n_k . a): its first derivative is the
    plane's, the surface's tangent plane at the crossing (a curved surface's second order does not enter a first
    derivative)."""
    axis, ln = _axes(a, b)
    sk, nk = cr["s"], cr["n"]
    x_l = a[:, None] + sk[..., None] * axis[:, None]
    na = jnp.sum(nk * axis[:, None], -1)
    na = jnp.where(jnp.abs(na) > 0.0, na, 1.0)
    s_live = sk - jnp.sum(nk * (x_l - sg(x_l)), -1) / na
    return s_live / jnp.where(ln > 0.0, ln, 1.0)[:, None]


def comoving(cr, i, f, fk):
    """Return (Delta, slope) per photon: the move of its place f on segment i with the segment's crossings, value 0.

    Delta(f) interpolates the crossings' own moves fk - sg fk (``place``) linearly between their places, constant
    before the first and after the last (never pinned at the segment's ends); 0 on a segment without a crossing.
    ``slope`` = dDelta/df (value 0): its divergence (0 between parallel crossings, which move alike)."""
    fk_i, n_i = fk[i], cr["count"][i]
    k = fk.shape[1]
    bu, dk = sg(fk_i), fk_i - sg(fk_i)
    cnt = jnp.sum((jnp.arange(k)[None] < n_i[:, None]) & (bu <= f[:, None]), axis=1)  # crossings left of f (in order)
    has_l, has_r = cnt > 0, cnt < n_i
    kl, kr = jnp.clip(cnt - 1, 0, k - 1), jnp.clip(cnt, 0, k - 1)
    bl, br, dl, dr = _take(bu, kl), _take(bu, kr), _take(dk, kl), _take(dk, kr)
    gap = br - bl
    inner = has_l & has_r & (gap > 0.0)
    slope = jnp.where(inner, (dr - dl) / jnp.where(inner, gap, 1.0), 0.0)
    delta = jnp.where(inner, dl + (f - bl) * slope, jnp.where(has_l, dl, jnp.where(has_r, dr, 0.0)))
    return delta, slope


class _Moved(NamedTuple):
    """What ``boundary`` and ``cone_boundary`` share (``_moved``): the crossings with a source's padded rows, the unit
    axes, each segment's light per length and last crossing, the crossings' places ``fk``; per source photon whether its
    segment has a crossing, its moved place ``f`` and the field's divergence ``slope``."""

    cr: dict
    axis: jax.Array
    per_len: jax.Array
    last: jax.Array
    fk: jax.Array
    on: jax.Array
    f: jax.Array
    slope: jax.Array


def _moved(i, f, cr, a, b, light) -> _Moved:
    """Return the source photons (i, f) moved with their segments' crossings (``comoving``); a photon of a segment
    without a crossing keeps its f, bitwise."""
    axis, ln = _axes(sg(a), sg(b))
    pad = ln.shape[0] - cr["count"].shape[0]  # a source's rows padded past its segments (``Source.ROWS``): no crossing
    if pad:
        cr = {k: jnp.pad(v, [(0, pad)] + [(0, 0)] * (v.ndim - 1), constant_values=-1 if k in _CODES else 0)
              for k, v in cr.items()}  # fmt: skip
    fk = place(cr, a, b)
    delta, slope = comoving(cr, i, f, fk)
    on = cr["count"][i] > 0
    return _Moved(cr=cr, axis=axis, per_len=sg(light) / jnp.where(ln > 0.0, ln, 1.0),
                  last=jnp.clip(cr["count"] - 1, 0, fk.shape[1] - 1), fk=fk, on=on, f=jnp.where(on, f + delta, f),
                  slope=slope)  # fmt: skip


def _pick(q, u):
    """Return each uniform's index drawn with probabilities q, never one of probability 0 (the cumsum's rounding)."""
    k = jnp.clip(jnp.searchsorted(jnp.cumsum(q), u * jnp.sum(q), side="right"), 0, q.shape[0] - 1)
    return jnp.where(q[k] > 0.0, k, jnp.argmax(q))


def _end(cr, j, at_end):
    """Return (volume, face code, its normal) of a row at segment j's end (``at_end``) or start: its side's piece and
    the face it lies on (-1: none), by the walk."""
    vol, srf = (jnp.where(at_end, cr[k + "1"][j], cr[k + "0"][j]) for k in ("v", "srf"))
    return vol, srf, jnp.where(at_end[:, None], cr["n1"][j], cr["n0"][j])


def _row(on, at, **more):
    """Return the EdgeRow of the rows ``on`` at ``at`` = (volume, face code, normal); a source photon: none."""
    vol, srf, sn = at
    return EdgeRow(on=on, vol=jnp.where(on, vol, -1).astype(I32), srf=jnp.where(on, srf, -1).astype(I32),
                   sn=jnp.where(on[:, None], sn, 0.0), **more)  # fmt: skip


def boundary(u, i, f, cr, a, b, light, p) -> Rows:  # noqa: PLR0913 -- the photons, crossings, segments
    """Return the photons' ``Rows`` (the module docstring): each source photon's place moved with its segment's
    crossings (``comoving``), and a share of the photons flux rows at the ends of the segments that have crossings.

    ``u`` (n, 2): each photon's own uniforms (``EDGE_STREAM``: flux row or not, its end); ``i``, ``f`` (n,): the
    source's own draw of each photon's segment and place; ``cr``: ``crossings`` at the segments' values ``a``, ``b`` (N,
    3; live: their derivative is the crossings' motion); ``light`` (N,): each segment's light at the reference (any
    scale, stop-gradient: it only chooses the end); ``p`` (N,): the probability the source draws each segment with (its
    own photon's weight carries 1 / p_i); f is uniform on a segment. A source photon takes f + Delta(f) and (1 +
    Delta'(f)) / (1 - share); a flux row at the end f_e of segment j takes -+ p_j Delta_j(f_e) / (share q) (+ at f = 0,
    - at f = 1: the flux of the field through the end), q its end's probability, proportional to the segment's light per
    length at the end over |n . a| of the crossing nearest it.
    """
    m = _moved(i, f, cr, a, b, light)
    cr, fk, nseg = m.cr, m.fk, m.per_len.shape[0]
    segs = jnp.arange(nseg, dtype=I32)
    na = jnp.abs(jnp.sum(cr["n"] * m.axis[:, None], -1))
    speed = 1.0 / jnp.where(na > 0.0, na, 1.0)
    # the ends: every segment's start, then every segment's end, each with the crossing nearest it
    je, ke = jnp.concatenate([segs, segs]), jnp.concatenate([jnp.zeros(nseg, I32), m.last])
    size = jnp.where((cr["count"][je] > 0) & (m.per_len[je] > 0.0), m.per_len[je] * speed[je, ke], 0.0)
    total = jnp.sum(size)
    beta = jnp.where(total > 0.0, F32(SHARE), F32(0.0))  # no crossing: every photon the source's, bitwise
    q = size / jnp.where(total > 0.0, total, 1.0)
    on, c = u[:, 0] < beta, _pick(q, u[:, 1])
    j, kc, at_end = je[c], ke[c], c >= nseg
    move = fk[j, kc] - sg(fk[j, kc])  # the field at the end: the nearest crossing's move (constant extrapolation)
    qc = jnp.where(q[c] > 0.0, q[c], 1.0)
    flux = jnp.where(at_end, -1.0, 1.0) * sg(p)[j] * move / (jnp.where(on, beta, 1.0) * qc)
    src = jnp.where(m.on, 1.0 + m.slope, 1.0) / (1.0 - beta)
    return Rows(i=jnp.where(on, j, i), f=jnp.where(on, at_end.astype(F32), m.f), factor=jnp.where(on, flux, src),
                edge=_row(on, _end(cr, j, at_end)))  # fmt: skip


def pairs(n, first_id, samples):
    """Return ((n,) bool, (n,) int): the photons first_id + j whose pair (ids 2m, 2m + 1) lies in this batch and in the
    run's ``samples`` photons, and each one's side of its pair (0, 1). ``cone_boundary``'s rows come in pairs; an
    unpaired photon is a source photon."""
    ids = jnp.asarray(first_id, I32) + jnp.arange(n, dtype=I32)
    side = ids & 1
    base = jnp.arange(n, dtype=I32) - side
    return ((ids ^ 1) < samples) & (base >= 0) & (base + 1 < n), side


def _sizes(cr, fk, axis, per_len, density, node):
    """Return ((N K + 2N,), (N K + 2N,)): the sizes of each boundary of ``cone_boundary`` (crossings, segment starts,
    segment ends) under the two bounds of its pair's second moment.

    A boundary's term is the light per length lambda on each side times the photons' field and deposit there, X = V G:
    lambda_- X_- - lambda_+ X_+ (a free end: lambda_+ = 0). A pair at common random numbers has the second moment
    M (lambda_-^2 + lambda_+^2 - 2 lambda_- lambda_+ c), c in [0, 1] the correlation of its two sides' X (M the second
    moment of X, alike along a track); a free end's row M lambda^2. The variance-optimal draw is q proportional to the
    root of the second moment, but c (how far the two sides' photons decorrelate: one meets a sensor, the other
    misses, beyond a kink) is a property of the transport, a moment of the tangents that no value of the run carries.
    Its two bounds: independent sides (c = 0), size ``u`` = sqrt(lambda_-^2 + lambda_+^2), and coinciding sides
    (c = 1), size ``l`` = |lambda_- - lambda_+|. No node is taken as coinciding from its axes: two steps of one axis
    and different speeds have different cones (such nodes, drawn by ``l`` alone, gave 25 times the noise). A crossing's
    two sides share the segment and its lambda (u = sqrt(2) lambda, l = 0), each over |n . a| (the crossing's speed in
    f); 0 at a segment's start that is a node's second side and at an unlit segment's ends (``axis``: the segments'
    unit axes). Values: the rows' terms are 0 in value, so a probability's derivative would enter only at second
    order."""
    nseg, kmax = fk.shape
    segs = jnp.arange(nseg, dtype=I32)
    nxt = jnp.minimum(segs + 1, nseg - 1)
    jk = jnp.repeat(segs, kmax)
    na = jnp.abs(jnp.sum(cr["n"] * axis[:, None], -1)).reshape(-1)
    lit = per_len > 0.0
    into = jnp.concatenate([jnp.zeros(1, bool), node[:-1]])  # a segment's start that is a node's second side
    lam_c = per_len[jk] * jax.vmap(density)(jk, sg(fk).reshape(-1)) / jnp.where(na > 0.0, na, 1.0)
    lam0 = per_len * jax.vmap(density)(segs, jnp.zeros(nseg, F32))
    lam1 = per_len * jax.vmap(density)(segs, jnp.ones(nseg, F32))
    jump = jnp.abs(lam1 - lam0[nxt])
    u_node = jnp.sqrt(lam1 * lam1 + lam0[nxt] * lam0[nxt])
    cross = (jnp.arange(kmax)[None] < cr["count"][:, None]).reshape(-1) & (na > 0.0)
    start = jnp.where(lit & ~into, lam0, 0.0)

    def sizes(m_cross, m_node):
        return jnp.concatenate([jnp.where(cross, m_cross, 0.0), start,
                                jnp.where(lit, jnp.where(node, m_node, lam1), 0.0)])  # fmt: skip

    # values: a draw's probabilities (a live size's square root at 0, an unlit step's, would make reverse mode NaN)
    return sg(sizes(jnp.sqrt(F32(2.0)) * lam_c, u_node)), sg(sizes(jnp.zeros_like(lam_c), jump))


def cone_boundary(u, i, f, cr, a, b, light, p, density, pair):  # noqa: PLR0913 -- photons, crossings, segments
    """Return the photons' ``Rows``: a source whose first chain moves its place f (a sharp cone,
    ``lumen.transport.moving_source.cone_start``). Its photons' places move with their segment's crossings
    (``comoving``) and the pin's field V_f moves them further, so the field crosses every boundary of f's domain: each
    lit segment's two ends and every visible crossing. The term at each is (df_b/dtheta - Delta(f_b) - V_f) [rho F], V_f
    each row's own field, applied by the transport to each deposit (``lumen.record.EdgeRow``): ``flux`` = -Delta(f_e) at
    an end, 0 at a crossing (the co-moving field is the crossing's own motion there). A row moves with the co-moving
    field as the source's photons at its place do, so its pin gives their field (taper share included). The crossings
    are ``crossings``' (a face at a node counted once, the later segment's), and a row at a face (a crossing's side, an
    end a face lies at) starts on the face, in its side's volume (its one-sided limit).

    A boundary has two sides, and its term is the difference of the field's flux out of one and into the other: a
    crossing's two sides (before, after), and a NODE: a segment's end where the next segment starts (b_j = a_{j+1},
    both lit), whose out-flux (j at f = 1) and in-flux (j + 1 at f = 0) are the two sides of one boundary. Its rows come
    in pairs (photons 2m, 2m + 1, ``pairs``: the even one decides) evaluated at common random numbers: the same
    wavelength and transport stream, the azimuth carried by the minimal rotation from one side's axis to the other's
    (the source maps it: ``lumen.sources.cherenkov.mated``). Where the two sides coincide (collinear segments, the
    same light per length) the pair's deposits cancel photon by photon; at a kink of angle alpha they differ by
    O(alpha). A free end (the other side has no light) is a pair of two independent rows of it.

    The pairs are rows with probability ``CONE_BOUNDARY_SHARE`` (the share), and a row pair's boundary is drawn with
    probability q = (q_u + q_l) / 2, q_u and q_l proportional to its sizes under the two bounds of its pair's second
    moment (``_sizes``: sides independent, sides coinciding). The variance-optimal q (proportional to the root of each
    boundary's second moment) and share (rows' to source photons' root second moments) are moments of the tangents,
    which no value of the run carries; these are the minimax choices under that ignorance, each at most doubling the
    variance of the optimum it stands for, for any detector. A free end is a node to no light (lambda), and every
    boundary with a nonzero term has q > 0 (exact). A side takes -+ p_j rho_j(f_b) / (share q / 2) (- at f = 0 and after
    a crossing, + at f = 1 and before), a free end's row -+ p_j rho_j(f_b) / (share q) (each photon of the pair is one
    with probability share q). ``density(j, f)``: the density of f on segment j (normalised on (0, 1)); ``light``,
    ``p``: as ``boundary``; ``pair``: ``pairs`` (paired, side).
    """
    m = _moved(i, f, cr, a, b, light)
    cr, fk, nseg = m.cr, m.fk, m.per_len.shape[0]
    n, kmax = i.shape[0], fk.shape[1]
    nk = nseg * kmax
    lit = sg(light) > 0.0
    segs = jnp.arange(nseg, dtype=I32)
    nxt = jnp.minimum(segs + 1, nseg - 1)
    node = (segs < nseg - 1) & jnp.all(sg(b) == sg(a)[nxt], -1) & lit & lit[nxt]
    has = cr["count"] > 0  # one owner per face (``crossings``: a face at a node is the later segment's)
    m_u, m_l = _sizes(cr, fk, m.axis, m.per_len, density, node)
    tot_u, tot_l = jnp.sum(m_u), jnp.sum(m_l)
    # the minimax draw under the unknown correlation: half by each bound's sizes (a variance at most twice the better
    # bound's); the minimax share for the unknown ratio of the rows' variance to the source photons' (at most twice the
    # optimal share's)
    beta = jnp.where(tot_u > 0.0, F32(CONE_SHARE), F32(0.0))
    q_u = m_u / jnp.where(tot_u > 0.0, tot_u, 1.0)
    q = jnp.where(tot_l > 0.0, 0.5 * (q_u + m_l / jnp.where(tot_l > 0.0, tot_l, 1.0)), q_u)
    paired, side = pair
    side = jnp.where(paired, side, 0)  # 0: the pair's first photon, 1: its second
    up = u[jnp.arange(n, dtype=I32) - side]  # the pair's decisions: its first photon's uniforms
    on = paired & (up[:, 0] < beta)
    k = _pick(q, up[:, 1])
    cross = k < nk
    kc = jnp.minimum(k, nk - 1)
    jc, sc = kc // kmax, kc % kmax  # a crossing's segment and slot
    js = jnp.clip(k - nk, 0, nseg - 1)  # a start's segment
    je = jnp.clip(k - nk - nseg, 0, nseg - 1)  # an end's segment
    is_end = k >= nk + nseg
    two = cross | (is_end & node[je])  # a boundary with two sides (else a free end: two independent rows of it)
    second = two & (side == 1)
    j = jnp.where(cross, jc, jnp.where(is_end, jnp.where(second, nxt[je], je), js))
    fb = jnp.where(cross, sg(fk)[jc, sc], jnp.where(is_end & ~second, 1.0, 0.0))  # the boundary's place on j
    at_end = ~cross & (fb > 0.5)
    # a row stands for the photons of its side's piece at the boundary: it starts ON the boundary (a crossing's place,
    # a segment's end), in its side's volume (a crossing's before / after, an end's own piece: the float64 walk's), on
    # its face where it lies on one, and is evaluated as that side's one-sided limit (``state.start``)
    vol, srf, sn = _end(cr, j, at_end)
    vol = jnp.where(cross, jnp.where(second, cr["va"][jc, sc], cr["vb"][jc, sc]), vol)
    srf, sn = jnp.where(cross, cr["srf"][jc, sc], srf), jnp.where(cross[:, None], cr["n"][jc, sc], sn)
    sign = jnp.where(cross, jnp.where(second, -1.0, 1.0), jnp.where(at_end, 1.0, -1.0))
    # each photon is a given side of a two-sided boundary with probability beta q / 2 (its parity), a free end's row
    # with probability beta q: an end's two rows are two samples of it
    share = jnp.where(two, 0.5, 1.0) * jnp.where(on, beta, 1.0) * jnp.where(q[k] > 0.0, q[k], 1.0)
    edge = sign * sg(p)[j] * jax.vmap(density)(j, fb) / share
    # a moved photon: the change of measure of f -> f + Delta, (1 + Delta') rho(f + Delta) / rho(f) (value 1)
    rho_m = jnp.where(m.on, safe_div(jax.vmap(density)(i, m.f), sg(jax.vmap(density)(i, f))), 1.0)
    stretch = jnp.where(m.on, 1.0 + m.slope, 1.0)
    src = stretch * rho_m / jnp.where(paired, 1.0 - beta, 1.0)
    kn = jnp.where(at_end, m.last[j], 0)  # the crossing nearest a segment's end
    end_move = jnp.where(has[j], fk[j, kn] - sg(fk[j, kn]), 0.0)  # the co-moving field at a segment's end
    flux = jnp.where(on & ~cross, -end_move, 0.0)
    # a row moves with the co-moving field as the source's photons at its place do (its pin then gives the same field
    # V_f: the flux needs the field of the photons at the boundary, taper share included)
    f_row = fb + jnp.where(has[j], comoving(cr, j, fb, fk)[0], 0.0)
    row = _row(on, (vol, srf, sn), flux=flux, mate=on & second)
    return Rows(i=jnp.where(on, j, i), f=jnp.where(on, f_row, m.f), factor=jnp.where(on, edge, src), edge=row,
                stretch=jnp.where(on, 1.0, stretch))  # fmt: skip


__all__ = ["Rows", "boundary", "comoving", "cone_boundary", "crossings", "pairs", "place", "uniforms"]

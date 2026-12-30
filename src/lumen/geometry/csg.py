"""The device CSG evaluator: one data-driven evaluator for every solid of a scene (``csg_build.CsgTables``).

A navigator asks a solid only whether it holds a point and where a ray next enters or leaves it. Every kind runs the
same instructions on different data, so a warp whose threads hold different solids does not run every kind's code in
turn: leaves are gathered from the tables one scalar at a time, and a kind's boolean is its postfix program.

Semantics. Membership along a ray is half-open, [lo, hi) per leaf interval: "inside at t" means inside just after t.
``first_change(kind, o, d, t0, t1)`` is the first t in (t0, t1] where the solid's membership changes: the nearest
leaf endpoint e after t0 whose boolean, evaluated from the leaves' intervals at e + band, differs from the boolean
before it. Endpoints within the band of e are the same crossing (coincident faces of one solid, a union seam); a chord
longer than the band is a crossing of its own however thin. No point tests along the ray: a point test misses grazing
exits in float32; the intervals do not.

    E = Csg(tables)
    E.inside(k, x); E.inside_ray(k, o, d, t)              # jnp scalars, one thread
    r = E.first_change(k, o, d, t0, t1)                   # dict(hit, t, inside (after), leaf, face, inside0, first)
    g = E.leaf_grad(k, leaf, face, x)                     # the winning surface's gradient (live t, normal)
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from lumen._core.safe import safe_norm
from lumen.geometry import leaf_kernels
from lumen.rules import navigation as rules
from lumen.rules.tolerances import (
    BIG,
    DIVISOR_FLOOR,
    MAX_SCAN_EXTRA,
    MAX_SCAN_PER_LEAF,
    PARALLEL,
    TINY_DIR,
    TORUS_PAD_REL,
)
from lumen.units import HUGE

I32 = jnp.int32


def pick(p, a, b):
    """Return a() if p else b(), over pytrees (thunks): a lax.cond (under jax.vmap, both sides and a select)."""
    return lax.cond(p, lambda _: a(), lambda _: b(), None)


class _Scan(NamedTuple):
    """The fixed inputs of one first_change call."""

    kind: object
    o: list
    d: list
    t1: object
    nl: object
    band: object
    want: object
    init: object
    skip: object
    on_face: object
    cache: object = None


CACHE = 8  # a scan computes the intervals of its solid's first CACHE leaves once (``_cache``), not at every endpoint


class Csg:
    """The device evaluator over a scene's CSG tables (jnp scalars, one thread)."""

    def __init__(self, tables, prec=rules.FLOAT32):
        self.tables = tables
        self.prec = prec  # the navigator's precision: its float dtype, its band
        self.F = prec.F
        self.has_torus = tables.has_torus
        self.empty_leaf = tables.empty_leaf
        self._dev = None

    def dev(self):
        """Return the tables as device arrays (made once, at trace time)."""
        if self._dev is None:
            with jax.ensure_compile_time_eval():
                host = dict(T=self.tables.T, K=self.tables.K, G=self.tables.G)
                self._dev = jax.tree.map(jnp.asarray, host)
        return self._dev

    @property
    def T(self):  # noqa: N802 -- the leaf tables' name in the module docstring
        """Return the leaf tables (device)."""
        return self.dev()["T"]

    # ------------------------------------------------------------------ leaf primitives (one leaf id, scalars)
    def _o(self, g):
        return [self.T["o0"][g], self.T["o1"][g], self.T["o2"][g]]

    def _qo(self, g):
        return [self.T["q0"][g], self.T["q1"][g], self.T["q2"][g]]

    def _qv(self, g, xl):
        Ax = self._Av(g, xl)
        b = [self.T["b0"][g], self.T["b1"][g], self.T["b2"][g]]
        return (xl[0] * Ax[0] + xl[1] * Ax[1] + xl[2] * Ax[2] + 2.0 * (b[0] * xl[0] + b[1] * xl[1] + b[2] * xl[2])
                + self.T["c"][g])  # fmt: skip

    def _Av(self, g, v):  # noqa: N802 -- A v, the quadric's matrix
        return [self.T[f"A{a}0"][g] * v[0] + self.T[f"A{a}1"][g] * v[1] + self.T[f"A{a}2"][g] * v[2] for a in range(3)]

    def _Mv(self, g, v, tr=False):  # noqa: N802 -- M v, the torus frame's inverse
        def key(a, b):
            return f"m{b}{a}" if tr else f"m{a}{b}"

        return [self.T[key(a, 0)][g] * v[0] + self.T[key(a, 1)][g] * v[1] + self.T[key(a, 2)][g] * v[2]
                for a in range(3)]  # fmt: skip

    def _planes(self, g, o, d):
        """Return (t0p, t1p, f0p, f1p, empty_par) of leaf g's plane slab along o + t d (o relative to its origin)."""
        inf = self.F(HUGE)
        p0 = self.T["p0"][g]

        def body(k, c):
            t0p, t1p, f0p, f1p, ep = c
            q = p0 + k
            n = [self.T["n0"][q], self.T["n1"][q], self.T["n2"][q]]
            nd = n[0] * d[0] + n[1] * d[1] + n[2] * d[2]
            rhs = self.T["h"][q] - (n[0] * o[0] + n[1] * o[1] + n[2] * o[2])
            par = jnp.abs(nd) < PARALLEL
            tp = rhs / jnp.where(par, 1.0, nd)
            ent = jnp.where(nd < -PARALLEL, tp, -inf)
            ext = jnp.where(nd > PARALLEL, tp, inf)
            u0 = ent > t0p
            u1 = ext < t1p
            return (jnp.where(u0, ent, t0p), jnp.where(u1, ext, t1p), jnp.where(u0, k + 1, f0p),
                    jnp.where(u1, k + 1, f1p), ep | (par & (rhs < 0.0)))  # fmt: skip

        return lax.fori_loop(0, self.T["np_"][g], body, (-inf, inf, I32(-1), I32(-1), jnp.bool_(False)))

    def _q_iv(self, g, o, d):
        """Return a quadric leaf's two intervals (lo0, hi0, flo0, fhi0, lo1, hi1, flo1, fhi1) along o + t d."""
        inf, ninf, m1 = self.F(HUGE), self.F(-HUGE), I32(-1)
        og, oq = self._o(g), self._qo(g)
        y = [o[a] - oq[a] for a in range(3)]
        o = [o[a] - og[a] for a in range(3)]
        t0p, t1p, f0p, f1p, empty_par = self._planes(g, o, d)
        has_q = self.T["typ"][g] == 1
        b = [self.T["b0"][g], self.T["b1"][g], self.T["b2"][g]]

        def bd(v):
            return b[0] * v[0] + b[1] * v[1] + b[2] * v[2]

        L0, R0, L0q, R0q, L1, R1 = leaf_kernels.quad_line(lambda v: self._Av(g, v), bd, self.T["c"][g], y, d,
                                                          self.T["sa"][g], self.prec.eps, inf)  # fmt: skip
        L0 = jnp.where(has_q, L0, ninf)
        R0 = jnp.where(has_q, R0, inf)
        L0q = has_q & L0q
        R0q = has_q & R0q
        L1 = jnp.where(has_q, L1, inf)
        R1 = jnp.where(has_q, R1, ninf)

        def clip(L_, R_, Lq, Rq):  # noqa: N803 -- a piece's ends and their quadric flags
            lo = jnp.maximum(L_, t0p)
            hi = jnp.minimum(R_, t1p)
            f_lo = jnp.where(L_ > t0p, jnp.where(Lq, 0, f0p), f0p).astype(I32)
            f_hi = jnp.where(R_ < t1p, jnp.where(Rq, 0, f1p), f1p).astype(I32)
            ok = (lo < hi) & (~empty_par)
            return (jnp.where(ok, lo, inf), jnp.where(ok, hi, inf), jnp.where(ok, f_lo, m1), jnp.where(ok, f_hi, m1))

        a0 = clip(L0, R0, L0q, R0q)
        a1 = clip(L1, R1, jnp.bool_(True), jnp.bool_(False))
        sw = (a0[0] >= inf) & (a1[0] < inf)
        pairs = list(zip(a0, a1, strict=True))
        a0, a1 = [jnp.where(sw, y_, x_) for x_, y_ in pairs], [jnp.where(sw, x_, y_) for x_, y_ in pairs]
        return (a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3])

    def _torus_window(self, g, ol, du, kk, w):
        """Return whether the window w = (w0, w1) of the ray meets the torus (exact ball / slab / annulus pretests)."""
        R, r = self.T["R"][g], self.T["r"][g]
        Rb = (R + r) * (1.0 + TORUS_PAD_REL)
        bb = ol[0] * du[0] + ol[1] * du[1] + ol[2] * du[2]
        disc = Rb * Rb - (ol[0] * ol[0] + ol[1] * ol[1] + ol[2] * ol[2] - bb * bb)
        sq = jnp.sqrt(jnp.maximum(disc, 0.0))
        s_lo = jnp.maximum(-bb - sq, w[0] * kk)
        s_hi = jnp.minimum(-bb + sq, w[1] * kk)
        meet = (disc > 0) & (s_lo <= s_hi)
        pad = TORUS_PAD_REL * (R + r)
        rz = r + pad
        small = jnp.abs(du[2]) < PARALLEL
        iz = 1.0 / jnp.where(small, 1.0, du[2])
        za, zb = (-rz - ol[2]) * iz, (rz - ol[2]) * iz
        s_lo = jnp.where(small, s_lo, jnp.maximum(s_lo, jnp.minimum(za, zb)))
        s_hi = jnp.where(small, s_hi, jnp.minimum(s_hi, jnp.maximum(za, zb)))
        meet = meet & (s_lo <= s_hi) & (~small | (jnp.abs(ol[2]) <= rz))
        qa = du[0] * du[0] + du[1] * du[1]
        qb = ol[0] * du[0] + ol[1] * du[1]
        qc = ol[0] * ol[0] + ol[1] * ol[1]

        def rho2(s_):
            return qa * s_ * s_ + 2.0 * qb * s_ + qc

        s_m = jnp.clip(-qb / jnp.where(qa > PARALLEL, qa, 1.0), s_lo, s_hi)
        r2_min = jnp.where(qa > PARALLEL, rho2(s_m), qc)
        r2_max = jnp.maximum(rho2(s_lo), rho2(s_hi))
        r_out = R + r + pad
        r_in = jnp.maximum(R - r - pad, 0.0)
        return meet & (r2_min <= r_out * r_out) & (r2_max >= r_in * r_in) & (self.T["typ"][g] == 2)

    def _t_iv(self, g, o, d, w0, w1):
        """Return a torus leaf's intervals under the exact pretests of the window [w0, w1]."""
        og = self._o(g)
        R, r = self.T["R"][g], self.T["r"][g]
        ol = self._Mv(g, [o[a] - og[a] for a in range(3)])
        dl = self._Mv(g, d)
        kk = jnp.sqrt(dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2])
        du = [dl[a] / kk for a in range(3)]
        meet = self._torus_window(g, ol, du, kk, (w0, w1))
        inf, m1 = self.F(HUGE), I32(-1)

        def solve(a):
            s = leaf_kernels.torus_set(a[2], a[3], jnp.stack(a[0]), jnp.stack(a[1]))
            return s["lo"][0], s["hi"][0], s["lo"][1], s["hi"][1]

        lo0, hi0, lo1, hi1 = lax.cond(meet, solve, lambda a: (inf, inf, inf, inf), (ol, du, R, r))

        def sc(v):
            return jnp.where(jnp.abs(v) < BIG, v / kk, v)

        f0 = jnp.where(lo0 < BIG, I32(0), m1)
        f1 = jnp.where(lo1 < BIG, I32(0), m1)
        return (sc(lo0), sc(hi0), f0, f0, sc(lo1), sc(hi1), f1, f1)

    def _iv(self, g, o, d, w0, w1):
        if not self.has_torus:
            return self._q_iv(g, o, d)
        return pick(self.T["typ"][g] == 2, lambda: self._t_iv(g, o, d, w0, w1), lambda: self._q_iv(g, o, d))

    def _meets(self, g, o, d, w0, w1):
        """Return whether o + t d, t in [w0, w1], meets leaf g's box (slabs; an empty box never)."""
        ne, lo_t, hi_t = self._box_t(g, o, d)
        return ne & (jnp.maximum(w0, lo_t) <= jnp.minimum(w1, hi_t))

    def _box_t(self, g, o, d):
        """Return (whether o + t d can meet leaf g's box, the t it enters it at, the t it leaves at): the ray meets it
        within a window [w0, w1] where ne and max(w0, enter) <= min(w1, leave)."""
        lo_t, hi_t, ne = self.F(-jnp.inf), self.F(jnp.inf), jnp.bool_(True)
        for a in range(3):
            lo, hi = self.T[f"bl{a}"][g], self.T[f"bh{a}"][g]
            small = jnp.abs(d[a]) < TINY_DIR
            inv = 1.0 / jnp.where(small, 1.0, d[a])
            ta, tb = (lo - o[a]) * inv, (hi - o[a]) * inv
            lo_t = jnp.where(small, lo_t, jnp.maximum(lo_t, jnp.minimum(ta, tb)))
            hi_t = jnp.where(small, hi_t, jnp.minimum(hi_t, jnp.maximum(ta, tb)))
            ne = ne & (lo <= hi) & (~small | ((lo <= o[a]) & (o[a] <= hi)))
        return ne, lo_t, hi_t

    def _iv_in(self, g, o, d, w0, w1):
        """Return _iv where the window [w0, w1] meets leaf g's box; else no intervals (the leaf is false there)."""
        inf, m1 = self.F(HUGE), I32(-1)
        return pick(self._meets(g, o, d, w0, w1), lambda: self._iv(g, o, d, w0, w1),
                    lambda: (inf, inf, m1, m1, inf, inf, m1, m1))  # fmt: skip

    def _cache(self, kind, o, d, t0):
        """Return a scan's cache of its first CACHE leaves (from t0 on): whether a leaf is held (a quadric leaf, whose
        intervals do not depend on the window; a torus leaf is solved per window), its box parameters (``_box_t``) and
        its intervals (``_q_iv``), computed where its box reaches past t0 (every later window starts there)."""
        inf, m1 = self.F(HUGE), I32(-1)
        nl = self.dev()["K"]["nl"][kind]

        def fill(l, c):  # noqa: E741 -- a kind-local leaf
            held, ne_a, lo_a, hi_a, ivf, ivi = c
            g = self._leaf(kind, l)
            q = self.T["typ"][g] != 2
            ne, lo_t, hi_t = self._box_t(g, o, d)
            iv = pick(q & ne & (lo_t <= hi_t) & (hi_t >= t0), lambda: self._q_iv(g, o, d),
                      lambda: (inf, inf, m1, m1, inf, inf, m1, m1))  # fmt: skip
            return (held.at[l].set(q), ne_a.at[l].set(ne), lo_a.at[l].set(lo_t), hi_a.at[l].set(hi_t),
                    ivf.at[l].set(jnp.stack([iv[0], iv[1], iv[4], iv[5]])),
                    ivi.at[l].set(jnp.stack([iv[2], iv[3], iv[6], iv[7]])))  # fmt: skip

        z, zi = jnp.zeros(CACHE, self.F), jnp.zeros(CACHE, I32)
        c0 = (zi == 1, zi == 1, z, z, jnp.zeros((CACHE, 4), self.F), jnp.zeros((CACHE, 4), I32))
        return lax.fori_loop(0, jnp.minimum(nl, CACHE), fill, c0)

    def _iv_scan(self, s, l, w0, w1):  # noqa: E741 -- a kind-local leaf
        """Return ``_iv_in`` of kind-local leaf l for the window [w0, w1] (w0 >= the scan's t0), from the scan's cache
        where it holds the leaf."""
        g = self._leaf(s.kind, l)
        if s.cache is None:
            return self._iv_in(g, s.o, s.d, w0, w1)
        held, ne, lo_t, hi_t, ivf, ivi = s.cache
        k = jnp.minimum(l, CACHE - 1)
        inf, m1 = self.F(HUGE), I32(-1)

        def cached():
            meet = ne[k] & (jnp.maximum(w0, lo_t[k]) <= jnp.minimum(w1, hi_t[k]))
            f = [jnp.where(meet, ivf[k, j], inf) for j in range(4)]
            i = [jnp.where(meet, ivi[k, j], m1) for j in range(4)]
            return (f[0], f[1], i[0], i[1], f[2], f[3], i[2], i[3])

        return pick((l < CACHE) & held[k], cached, lambda: self._iv_in(g, s.o, s.d, w0, w1))

    def _inside_leaf(self, g, x):
        og, oq = self._o(g), self._qo(g)
        xl = [x[a] - og[a] for a in range(3)]
        qv = self._qv(g, [x[a] - oq[a] for a in range(3)])
        p0 = self.T["p0"][g]

        def body(k, ok):
            q = p0 + k
            return ok & (self.T["n0"][q] * xl[0] + self.T["n1"][q] * xl[1] + self.T["n2"][q] * xl[2] <= self.T["h"][q])

        pl = lax.fori_loop(0, self.T["np_"][g], body, jnp.bool_(True))
        u = self._Mv(g, xl)
        rho = jnp.sqrt(u[0] * u[0] + u[1] * u[1])
        R, r = self.T["R"][g], self.T["r"][g]
        tin = (rho - R) ** 2 + u[2] * u[2] <= r * r
        typ = self.T["typ"][g]
        return jnp.where(typ == 2, tin, pl & ((typ == 0) | (qv <= 0.0)))

    # ------------------------------------------------------------------ the boolean
    def _program(self, kind, member_of):
        """Return the kind's postfix program, PUSH = member_of(kind-local leaf) (int32 0/1), stack in one int32."""
        D = self.dev()
        p0, pl = D["K"]["p0"][kind], D["K"]["pl"][kind]

        def step(p, s):
            op, arg = D["G"]["op"][p0 + p], D["G"]["arg"][p0 + p]
            bb = s & 1
            aa = (s >> 1) & 1
            r = jnp.where(op == 1, aa | bb, jnp.where(op == 2, aa & bb, aa & (1 - bb)))
            push_ = op == 0
            lv = pick(push_, lambda: member_of(arg), lambda: I32(0))
            return jnp.where(push_, (s << 1) | (lv & 1), ((s >> 2) << 1) | r)

        return (lax.fori_loop(0, pl, step, I32(0)) & 1) == 1

    def _leaf(self, kind, l):  # noqa: E741 -- l: a kind-local leaf
        """Return the global leaf id of kind-local leaf l (the empty leaf past the end)."""
        K = self.dev()["K"]
        return jnp.where(l < K["nl"][kind], K["l0"][kind] + l, self.empty_leaf)

    def inside(self, kind, x):
        """Return whether the solid holds the point x (its frame; closed sets, no tolerance)."""
        x = [x[a] for a in range(3)]
        return self._program(kind, lambda lf: self._inside_leaf(self._leaf(kind, lf), x).astype(I32))

    def _mem_at(self, kind, o, d, t, on_face=None, scan=None):
        """Return the solid's membership just after o + t d (the leaves' intervals).

        ``on_face``: (leaf, inside, t_end) -- that leaf's membership is ``inside`` before t_end (the face the photon
        sits on, within its tolerance: first_change). ``scan``: first_change's, whose cache it reads.
        """

        def member_of(l):  # noqa: E741 -- a kind-local leaf
            iv = self._iv_in(self._leaf(kind, l), o, d, t, t) if scan is None else self._iv_scan(scan, l, t, t)
            m = ((iv[0] <= t) & (t < iv[1])) | ((iv[4] <= t) & (t < iv[5]))
            if on_face is not None:
                m = jnp.where((l == on_face[0]) & (t < on_face[2]), on_face[1], m)
            return m.astype(I32)

        return self._program(kind, member_of)

    def inside_ray(self, kind, o, d, t):
        """Return whether the solid holds o + t d just after t (the leaves' intervals along the ray: lo <= t < hi)."""
        o = [o[a] for a in range(3)]
        d = [d[a] for a in range(3)]
        return self._mem_at(kind, o, d, jnp.asarray(t, self.F))

    # ------------------------------------------------------------------ the first change along a ray
    def _nearest(self, s, t_cur):
        """Return the nearest leaf endpoint after t_cur (<= t1): (e, leaf, face, entry)."""
        inf = self.F(HUGE)

        def leaf(l, c):  # noqa: E741 -- a kind-local leaf
            e1, lb, fc, ek = c
            iv = self._iv_scan(s, l, t_cur, s.t1)
            for ep, fp, en in ((iv[0], iv[2], True), (iv[1], iv[3], False), (iv[4], iv[6], True),
                               (iv[5], iv[7], False)):  # fmt: skip
                ok = (jnp.abs(ep) < BIG) & (ep <= s.t1) & (ep > t_cur) & (ep < e1)
                if s.skip is not None:
                    ok = ok & ~((l == s.skip[0]) & (fp == s.skip[1]) & (s.skip[2] == en) & (ep < s.skip[3]))
                e1 = jnp.where(ok, ep, e1)
                lb = jnp.where(ok, l, lb)
                fc = jnp.where(ok, fp, fc)
                ek = jnp.where(ok, en, ek)
            return e1, lb, fc, ek

        return lax.fori_loop(0, s.nl, leaf, (inf, I32(-1), I32(-1), jnp.bool_(False)))

    def _membership(self, s, first, has, tp, now, hd):
        if s.init is None:
            return pick(has, lambda: self._mem_at(s.kind, s.o, s.d, tp, hd, s), lambda: now)
        return pick(has & ~(first & s.init[0]), lambda: self._mem_at(s.kind, s.o, s.d, tp, hd, s),
                    lambda: jnp.where(first & s.init[0], s.init[1], now))  # fmt: skip

    def _change(self, s, t0, c):
        """One step of first_change's scan: the next endpoint, the membership past it, whether it is the change."""
        t_cur, done, now, lb_h, fc_h, now0, it, fs, hend = c
        first = it == 0
        e, lb, fc, ek = pick(first, lambda: (t0, I32(-1), I32(-1), jnp.bool_(False)), lambda: self._nearest(s, t_cur))
        has = first | (e < HUGE)
        tp = jnp.where(first, t0, e + s.band(e))
        hd = None
        if s.on_face is not None:  # the overridden leaf's other kind of endpoint ends the override
            hend = jnp.where(~first & has & (lb == s.on_face[0]) & (ek != s.on_face[1]), jnp.minimum(hend, e), hend)
            hd = (s.on_face[0], s.on_face[1], hend)
        aft = self._membership(s, first, has, tp, now, hd)
        now0 = jnp.where(first, aft, now0)
        chg = ~first & has & (aft != now)
        vis = chg if s.want is None else chg & (aft == s.want)
        new = chg & ~fs[0]  # the first change of any kind (the on-face rule reads it)
        fs = (fs[0] | chg, jnp.where(new, e, fs[1]), jnp.where(new, aft, fs[2]), jnp.where(new, lb, fs[3]),
              jnp.where(new, fc, fs[4]))  # fmt: skip
        now = jnp.where(has, aft, now)  # the state past every change: a passed kind changes it too
        t_nx = jnp.where(first, t0, jnp.where(vis, e, jnp.where(has, tp, self.F(HUGE))))
        return (t_nx, vis, now, jnp.where(vis, lb, lb_h), jnp.where(vis, fc, fc_h), now0, it + 1, fs, hend)

    def first_change(self, kind, o, d, t0, t1, want=None, init=None, skip=None, on_face=None):  # noqa: PLR0913 -- the scan's options
        """Return the first change of the solid's membership in (t0, t1].

        Returns dict(hit, t, inside (after it), leaf (kind-local), face, inside0 (just after t0), first (the first
        change of any kind: hit, t, inside, leaf, face)). ``want``: None any change; True the first entry, False the
        first exit (the other kind is passed). ``init``: (known, inside) -- where known, the membership at t0 is given,
        not probed (the side a photon is on). ``skip``: (leaf, face, entry, t_hi) -- that face's endpoints of that kind
        before t_hi are no crossing (the face the photon sits on). ``on_face``: (leaf, inside, t_end) -- that leaf's
        membership is ``inside`` for every probe before t_end and before its next endpoint of the other kind (Geant4's
        surface rule: within the tolerance the side is the state, never a float32 probe of it). Endpoints within the
        band of the nearest one are one crossing.
        """
        o = [o[a] for a in range(3)]
        d = [d[a] for a in range(3)]
        t0 = jnp.asarray(t0, self.F)
        t1 = jnp.asarray(t1, self.F)
        nl = self.dev()["K"]["nl"][kind]
        xa = jnp.maximum(jnp.maximum(jnp.abs(o[0]), jnp.abs(o[1])), jnp.abs(o[2]))

        def band(t):
            return rules.band(xa + jnp.abs(t), self.prec)

        s = _Scan(kind, o, d, t1, nl, band, want, init, skip, on_face, self._cache(kind, o, d, t0))

        def cond(c):
            return (~c[1]) & (c[0] < HUGE) & (c[6] < MAX_SCAN_PER_LEAF * nl + MAX_SCAN_EXTRA)

        fs0 = (jnp.bool_(False), self.F(HUGE), jnp.bool_(False), I32(-1), I32(-1))
        h0 = self.F(-HUGE) if on_face is None else jnp.asarray(on_face[2], self.F)
        c0 = (t0, jnp.bool_(False), jnp.bool_(False), I32(-1), I32(-1), jnp.bool_(False), I32(0), fs0, h0)
        t_end, hit, aft, lb, fc, now0, _, fs, _ = lax.while_loop(cond, lambda c: self._change(s, t0, c), c0)
        return dict(hit=hit, t=jnp.where(hit, t_end, t1), inside=jnp.where(hit, aft, now0), leaf=lb, face=fc,
                    inside0=now0, first=dict(hit=fs[0], t=fs[1], inside=fs[2], leaf=fs[3], face=fs[4]))  # fmt: skip

    # ------------------------------------------------------------------ the winning leaf's gradient (normal, AD)
    def leaf_grad(self, kind, leaf, face, x):
        """Return the gradient of kind-local leaf ``leaf`` (face 0 its quadric, >= 1 its planes) at x (kind frame)."""
        K = self.dev()["K"]
        g = K["l0"][kind] + jnp.maximum(leaf, 0)
        og, oq = self._o(g), self._qo(g)
        xl = [x[a] - og[a] for a in range(3)]
        Ax = self._Av(g, [x[a] - oq[a] for a in range(3)])
        b = [self.T["b0"][g], self.T["b1"][g], self.T["b2"][g]]
        gq = [2.0 * (Ax[a] + b[a]) for a in range(3)]
        q = self.T["p0"][g] + jnp.maximum(face - 1, 0)
        gp = [self.T["n0"][q], self.T["n1"][q], self.T["n2"][q]]
        u = self._Mv(g, xl)
        torus = self.T["typ"][g] == 2  # else rho 1: on another leaf's axis the masked 1 / rho^2 is inf in reverse mode
        rho = jnp.sqrt(jnp.where(torus, jnp.maximum(u[0] * u[0] + u[1] * u[1], DIVISOR_FLOOR), 1.0))
        kk = (rho - self.T["R"][g]) / rho
        gt = self._Mv(g, [kk * u[0], kk * u[1], u[2]], tr=True)
        return jnp.stack([jnp.where(torus, gt[a], jnp.where(face >= 1, gp[a], gq[a])) for a in range(3)])

    def leaf_dist(self, kind, leaf, face, x):
        """Return the distance of x (kind frame) from the surface of a leaf's face (as ``leaf_grad``): |f| / |grad f|.

        f is the face's function: a plane's n . x - h, a quadric's, a torus's ((rho - R)^2 + z^2 - r^2) / 2 (whose
        gradient ``leaf_grad`` gives). Exact for a plane; for a curved face, first order in the distance.
        """
        g = self.dev()["K"]["l0"][kind] + jnp.maximum(leaf, 0)
        og, oq = self._o(g), self._qo(g)
        xl = [x[a] - og[a] for a in range(3)]
        q = self.T["p0"][g] + jnp.maximum(face - 1, 0)
        fp = self.T["n0"][q] * xl[0] + self.T["n1"][q] * xl[1] + self.T["n2"][q] * xl[2] - self.T["h"][q]
        fq = self._qv(g, [x[a] - oq[a] for a in range(3)])
        u = self._Mv(g, xl)
        rho = jnp.sqrt(u[0] * u[0] + u[1] * u[1])
        ft = 0.5 * ((rho - self.T["R"][g]) ** 2 + u[2] * u[2] - self.T["r"][g] ** 2)
        typ = self.T["typ"][g]
        f = jnp.where(typ == 2, ft, jnp.where(face >= 1, fp, fq))
        gr = self.leaf_grad(kind, leaf, face, x)
        return jnp.abs(f) / safe_norm(gr)

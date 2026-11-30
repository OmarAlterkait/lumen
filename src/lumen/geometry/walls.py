"""A solid's wall thickness, by a float64 chord census: what the navigator must resolve inside it.

    h = walls.thickness(node)        # m: a CSG solid's (``lumen.geometry.solids``) wall thickness, float64

Lines through the solid's box (``WALL_LINES`` of them, fixed seed: uniform directions through uniform points of the
box) meet every leaf surface at its roots; the solid holds the stretches between consecutive roots whose midpoints
it holds (``Compiled.inside_np``). Each stretch the solid holds gives the wall it crosses perpendicular to the face
it enters by, ``h = L |n . d|`` (L its length along the line, n the entry face's normal). A layer of thickness h gives
h on every chord through it, at any angle; a chord clipping an edge or a corner gives less. The solid's wall thickness
is the median over its chords, which the edges, a minority of them for a layer, do not move. A box of sides a <= b <= c
gives about a; a shell (a coating, a tube's or a sphere's wall) its thickness.

Host numpy, float64: a conversion-time measurement (``lumen.build.import_rules.thin_layers``), never on a device.
"""

from __future__ import annotations

import numpy as np

from lumen.geometry import solids as so
from lumen.rules.tolerances import FLOAT64_TINY, ORACLE_ROOT_IMAG, WALL_LINES

SEED = 20261130  # the census's lines: one fixed draw, so a conversion is reproducible


def _quadric(lf, o, d):
    """Return (t (n, k), normals (n, k, 3)) of one QLeaf's quadric and planes along o + t d (lines (n, 3) each)."""
    y0 = o - lf.origin
    ts, ns = [], []
    if lf.has_q:
        A = 0.5 * (lf.A + lf.A.T)
        a2 = np.einsum("ni,ij,nj->n", d, A, d)
        a1 = np.einsum("ni,ij,nj->n", d, A, y0) + d @ lf.b
        a0 = np.einsum("ni,ij,nj->n", y0, A, y0) + 2.0 * y0 @ lf.b + lf.c
        disc = a1 * a1 - a2 * a0
        quad = (np.abs(a2) > FLOAT64_TINY) & (disc >= 0.0)
        s = -(a1 + np.copysign(np.sqrt(np.where(quad, disc, 0.0)), a1))
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = np.where(quad, s / np.where(quad, a2, 1.0), np.nan)
            r2 = np.where(quad & (s != 0.0), a0 / np.where(s != 0.0, s, 1.0), np.nan)
            lin = (np.abs(a2) <= FLOAT64_TINY) & (np.abs(a1) > FLOAT64_TINY)
            r1 = np.where(lin, -a0 / np.where(lin, 2.0 * a1, 1.0), r1)
        for r in (r1, r2):
            y = y0 + np.nan_to_num(r)[:, None] * d
            ts.append(r)
            ns.append(2.0 * (y @ A) + 2.0 * lf.b)
    for k in range(len(lf.N)):
        nd = d @ lf.N[k]
        ok = np.abs(nd) > FLOAT64_TINY
        with np.errstate(divide="ignore", invalid="ignore"):
            ts.append(np.where(ok, (lf.H[k] - y0 @ lf.N[k]) / np.where(ok, nd, 1.0), np.nan))
        ns.append(np.broadcast_to(lf.N[k], d.shape))
    return ts, ns


def _torus(lf, o, d):
    """Return (t, normals) of a TorusLeaf along each line (its quartic per line: the few tori a census meets)."""
    minv = np.linalg.inv(lf.lin)
    R, r = lf.R, lf.r
    ts, ns = [np.full(len(o), np.nan) for _ in range(4)], [np.zeros_like(o) for _ in range(4)]
    for i in range(len(o)):
        ou, du = minv @ (o[i] - lf.origin), minv @ d[i]
        a2 = du @ du
        a1 = 2.0 * ou @ du
        k = ou @ ou + R * R - r * r
        b2, b1, b0 = du[0] ** 2 + du[1] ** 2, 2.0 * (ou[0] * du[0] + ou[1] * du[1]), ou[0] ** 2 + ou[1] ** 2
        z = np.roots([a2 * a2, 2 * a2 * a1, a1 * a1 + 2 * a2 * k - 4 * R * R * b2, 2 * a1 * k - 4 * R * R * b1,
                      k * k - 4 * R * R * b0])  # fmt: skip
        z = np.sort(z.real[np.abs(z.imag) <= ORACLE_ROOT_IMAG * (R + r) / np.sqrt(a2)])  # the oracle's real-root test
        for j, t in enumerate(z[:4]):
            u = ou + t * du
            rho = max(np.hypot(u[0], u[1]), FLOAT64_TINY)
            gu = np.array([2 * (rho - R) * u[0] / rho, 2 * (rho - R) * u[1] / rho, 2 * u[2]])
            ts[j][i], ns[j][i] = t, minv.T @ gu
    return ts, ns


def chords(node, n=WALL_LINES, seed=SEED):
    """Return (h, L) of every stretch the solid holds along ``n`` census lines: the perpendicular wall at its entry
    face and its length along the line (m)."""  # noqa: D205, D209
    bb = so.node_bbox(node)
    if bb is None:
        return np.zeros(0), np.zeros(0)
    lo, hi = (np.asarray(v, float) for v in bb)
    g = np.random.default_rng(seed)
    d = g.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = lo + g.random((n, 3)) * (hi - lo)
    comp = so.Compiled(node)
    ts, ns = [], []
    for lf in so.flatten(node)[1]:
        t, nn = _quadric(lf, o, d) if lf.kind == "q" else _torus(lf, o, d)
        ts += t
        ns += nn
    if not ts:
        return np.zeros(0), np.zeros(0)
    T = np.stack(ts, 1)  # (n, m)
    N = np.stack([np.asarray(x, float) for x in ns], 1)  # (n, m, 3)
    T = np.where(np.isfinite(T), T, np.inf)
    order = np.argsort(T, 1)
    T = np.take_along_axis(T, order, 1)
    N = np.take_along_axis(N, order[:, :, None], 1)
    fin = np.isfinite(T[:, :-1]) & np.isfinite(T[:, 1:]) & (T[:, 1:] > T[:, :-1])
    mid = 0.5 * (np.where(fin, T[:, :-1], 0.0) + np.where(fin, T[:, 1:], 0.0))
    pts = o[:, None, :] + mid[:, :, None] * d[:, None, :]
    held = comp.inside_np(pts.reshape(-1, 3)).reshape(mid.shape) & fin
    # a stretch the solid holds after one it does not (or the line's start): an entry; it runs while held
    h_all, l_all = [], []
    for i in range(n):
        k = 0
        m = held.shape[1]
        while k < m:
            if not held[i, k]:
                k += 1
                continue
            j = k
            while j + 1 < m and held[i, j + 1]:
                j += 1
            nrm = N[i, k] / max(np.linalg.norm(N[i, k]), FLOAT64_TINY)
            length = T[i, j + 1] - T[i, k]
            h_all.append(length * abs(nrm @ d[i]))
            l_all.append(length)
            k = j + 1
    return np.asarray(h_all), np.asarray(l_all)


def thickness(node, n=WALL_LINES, seed=SEED) -> float:
    """Return the solid's wall thickness (m): the median over its census chords of the perpendicular wall (``chords``);
    infinite when no line meets it (an unbounded or empty solid)."""  # noqa: D205, D209
    h, _ = chords(node, n, seed)
    return float(np.median(h)) if len(h) else float("inf")

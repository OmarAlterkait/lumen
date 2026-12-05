"""A proven lower bound of the distance to every surface, on a grid: the diffusion jump's clearance.

The jump (``lumen.transport.fastpath``) moves a photon to a point of a sphere around it; that sphere must cross no
surface a photon can meet, visible or not. ``bound`` gives, at the nodes of a regular grid, a number no larger than
the distance from the node to the nearest surface of any volume the navigator can be in (``navigator_build.
navigable``: its per-classes output, so no transparent volume it dissolved, whose faces bound nothing a photon sees)
and of every mesh, from the navigator's own arrays (the
leaf coefficients the device evaluates, in its own precision, and the volumes' padded world boxes), in float64:

- a volume whose box does not hold the node: the distance to that box (the solid lies inside it);
- else the minimum over the volume's CSG leaves of a lower bound of the distance to the leaf's surfaces (the surface
  of a boolean of leaves lies in the union of the leaves' surfaces; a leaf as the ray scan evaluates it is gated by
  its leaf box, whose faces are counted too):
    plane n.y = h:                    |n.y - h| / |n|                                         (exact)
    quadric f = y'Ay + 2b'y + c:      the root r >= 0 of ||A|| r^2 + |grad f| r = |f|          (|f(y + e) - f(y)| <=
                                      |grad f| |e| + ||A|| |e|^2, so f keeps its sign within r)
    torus (rho - R)^2 + z^2 = r^2 in u = M y:  | sqrt((rho - R)^2 + z^2) - r | / ||M||  (exact when M is a rotation)
    leaf box:                         the distance to its faces (inside) or to the box (outside);
- every mesh (``mesh_boxes``: the world box of its float32 triangles, which hold its surface): 0 inside the box, the
  distance to the box outside.
Minus the navigator's band at the grid's coordinate scale (``lumen.rules.navigation.band``, float32's in either
precision: the jump itself works in float32, so a float64 navigator only makes this bound looser), rounded down to
float32. The device reads c(x) = clear[node] - |x - node| at the node nearest
x, again a lower bound (the distance is 1-Lipschitz), so any spacing gives a proven bound: the spacing changes only
how tight it is, i.e. how often and how far the jump goes (speed), never what it is allowed to do.

It runs on the device in float64 (``jax.experimental.enable_x64``), the leaf bounds over flat evaluation lists and the
box distances over blocks of nodes, each volume and mesh only at the nodes it can bound below ``cap`` and below what
the leaf bounds already gave (``bound``).

    g = grid(nav, volumes, h)              # lo, n of a grid over the volumes' boxes
    clear = bound(nav, g["lo"], h, g["n"], cap)
"""

from __future__ import annotations

import functools

import numpy as np

from lumen.geometry.navigator_build import navigable
from lumen.rules import navigation as rules
from lumen.rules.tolerances import FLOAT64_TINY, WORLD_BOX_PAD_ABS, WORLD_BOX_PAD_REL


def grid(nav, volumes, h):
    """Return dict(lo, n) of the grid of spacing h (m) whose nodes cover the union of the volumes' world boxes."""
    lo = np.min(np.asarray(nav.lo_w, np.float64)[list(volumes)], 0)
    hi = np.max(np.asarray(nav.hi_w, np.float64)[list(volumes)], 0)
    n = np.floor((hi - lo) / h).astype(np.int64) + 2  # the last node at or past hi
    return dict(lo=lo, n=n)


def mesh_boxes(nav):
    """Return (lo, hi) (n_mesh, 3) float64: each mesh's world box over the float32 world triangles the device tests
    (``host`` V0, V1, V2, by chunk), padded as the navigator pads its boxes. A mesh's surface lies in it.
    """
    A = nav.arrays
    nm = int(A.n_mesh)
    lo, hi = np.full((nm, 3), np.inf), np.full((nm, 3), -np.inf)
    if not nm:
        return lo, hi
    H = A.host
    V = np.stack([np.asarray(H[k], np.float64) for k in ("V0", "V1", "V2")], 1)  # (triangles, vertex, axis)
    for s, k, m in zip(np.asarray(H["cstart"]), np.asarray(H["cn"]), np.asarray(H["cmesh"]), strict=True):
        t = V[int(s) : int(s) + int(k)].reshape(-1, 3)
        lo[m], hi[m] = np.minimum(lo[m], t.min(0)), np.maximum(hi[m], t.max(0))
    pad = WORLD_BOX_PAD_REL * (np.abs(lo) + np.abs(hi)) + WORLD_BOX_PAD_ABS
    return lo - pad, hi + pad


def _leaf_tables(T):  # noqa: N803 -- T the CSG tables
    """Return the leaves' bound parameters as padded float64 host arrays (one row per leaf)."""
    G = len(T["typ"])
    P = max(1, int(np.max(T["np_"])) if G else 1)
    f = lambda k: np.asarray(T[k], np.float64)  # noqa: E731
    PN, PH, PM = np.zeros((G, P, 3)), np.zeros((G, P)), np.zeros((G, P), bool)
    for g in range(G):
        for j, q in enumerate(range(int(T["p0"][g]), int(T["p0"][g] + T["np_"][g]))):
            PN[g, j] = (T["n0"][q], T["n1"][q], T["n2"][q])
            PH[g, j], PM[g, j] = T["h"][q], True
    A = np.stack([np.stack([f(f"A{a}{b}") for b in range(3)], -1) for a in range(3)], -2)  # (G, 3, 3)
    M = np.stack([np.stack([f(f"m{a}{b}") for b in range(3)], -1) for a in range(3)], -2)
    an = np.array([np.max(np.abs(np.linalg.eigvalsh(0.5 * (a + a.T)))) for a in A]) if G else np.zeros(0)
    mn = np.array([np.linalg.norm(m, 2) for m in M]) if G else np.zeros(0)
    BL = np.stack([f(f"bl{a}") for a in range(3)], -1)
    BH = np.stack([f(f"bh{a}") for a in range(3)], -1)
    return dict(O=np.stack([f("o0"), f("o1"), f("o2")], -1), PN=PN, PH=PH, PM=PM,
                PNn=np.maximum(np.linalg.norm(PN, axis=-1), FLOAT64_TINY), BL=BL, BH=BH, HB=np.all(BL <= BH, -1),
                TYP=np.asarray(T["typ"], np.int64), Q=np.stack([f("q0"), f("q1"), f("q2")], -1), A=A,
                B=np.stack([f("b0"), f("b1"), f("b2")], -1), C=f("c"), AN=an, M=M, MN=np.maximum(mn, FLOAT64_TINY),
                RR=f("R"), rr=f("r"))  # fmt: skip


def _leaf_eval(L, g, xl):  # noqa: N803 -- L the leaf tables
    """Return (K, N) lower bounds of the distance from points xl (K, N, 3; each row in its volume's frame) to the
    surfaces of leaves g (K,) (the rule of the module docstring, vectorised; ``L`` the leaf tables on the device).
    """
    import jax.numpy as jnp

    y0 = xl - L["O"][g][:, None, :]
    dp = jnp.abs(jnp.einsum("kni,kpi->knp", y0, L["PN"][g]) - L["PH"][g][:, None, :]) / L["PNn"][g][:, None, :]
    cv = jnp.min(jnp.where(L["PM"][g][:, None, :], dp, jnp.inf), -1, initial=jnp.inf)  # (no planes: inf)
    bl, bh = L["BL"][g][:, None, :], L["BH"][g][:, None, :]
    out = jnp.maximum(jnp.maximum(bl - xl, xl - bh), 0.0)
    dout = jnp.sqrt(jnp.sum(out * out, -1))
    din = jnp.min(jnp.minimum(xl - bl, bh - xl), -1)
    cv = jnp.where(L["HB"][g][:, None], jnp.minimum(cv, jnp.where(dout > 0, dout, jnp.maximum(din, 0.0))), cv)
    y = xl - L["Q"][g][:, None, :]
    A, b = L["A"][g], L["B"][g][:, None, :]
    f = jnp.einsum("kni,kij,knj->kn", y, A, y) + 2.0 * jnp.sum(y * b, -1) + L["C"][g][:, None]
    gr = jnp.sqrt(jnp.sum((2.0 * (jnp.einsum("kni,kji->knj", y, A) + b)) ** 2, -1))
    an, af = L["AN"][g][:, None], jnp.abs(f)
    r = jnp.where(an > 0, 2.0 * af / (gr + jnp.sqrt(gr * gr + 4.0 * an * af)),
                  jnp.where(gr > 0, af / jnp.maximum(gr, FLOAT64_TINY), jnp.where(af > 0, jnp.inf, 0.0)))  # fmt: skip
    cv = jnp.where((L["TYP"][g] == 1)[:, None], jnp.minimum(cv, r), cv)
    u = jnp.einsum("kni,kji->knj", y0, L["M"][g])
    rho = jnp.sqrt(u[..., 0] ** 2 + u[..., 1] ** 2)
    tor = jnp.sqrt((rho - L["RR"][g][:, None]) ** 2 + u[..., 2] ** 2)
    tor = jnp.abs(tor - L["rr"][g][:, None]) / L["MN"][g][:, None]
    return jnp.where((L["TYP"][g] == 2)[:, None], jnp.minimum(cv, tor), cv)


EVALS = 1 << 27  # bytes of leaves and planes per device call: memory per call only, the result does not depend on it


def _planes(L, l0, nl):  # noqa: N803 -- L the leaf tables
    """Return per kind (first plane, planes, the most planes of a leaf, whether pass B takes its planes flat) and the
    plane table (each row a plane of a leaf, its leaf's origin; the leaf tables' own values), the planes of a kind's
    leaves l0[k] .. l0[k] + nl[k] - 1 consecutive. Flat where that is under half the slots of the leaves padded to
    the most planes (speed only: either way the same terms).
    """
    npl = L["PM"].sum(1)
    pk = np.array([max(1, int(npl[a : a + b].max(initial=1))) for a, b in zip(l0, nl, strict=True)], np.int64)
    g, j = np.nonzero(L["PM"])  # by leaf, then plane: a leaf's planes, then the next leaf's
    first = np.concatenate([[0], np.cumsum(npl)]).astype(np.int64)
    q0, nq = first[l0], first[l0 + nl] - first[l0]
    Q = dict(O=L["O"][g], PN=L["PN"][g, j], PH=L["PH"][g, j], PNn=L["PNn"][g, j])
    if not len(g):  # no plane anywhere: one row no slot reads
        Q = dict(O=np.zeros((1, 3)), PN=np.zeros((1, 3)), PH=np.zeros(1), PNn=np.ones(1))
    return q0, nq, pk, 2 * (nl + nq) < nl * pk, Q


@functools.cache
def _kernels():
    """The bound's jitted passes (float64: traced inside ``jax.experimental.enable_x64``). Pass B (``inner``)
    evaluates a chunk of E flat evaluations e0 + arange(E) of the concatenated per-item node ranges (item k:
    ``start[k]`` its first evaluation, ``i0[k]`` its first node index, ``dim[k]`` its range) and min-reduces them into
    the flat grid; pass A (``boxes``) a chunk of pieces, each within one block of the grid by blocks.
    """  # noqa: D401
    import jax
    import jax.numpy as jnp

    def nodes(e0, E, start, i0, dim, lo, h, n):  # noqa: N803, PLR0913 -- E the chunk size; the chunk's items, node indices and coordinates
        e = e0 + jnp.arange(E, dtype=jnp.int64)
        k = jnp.clip(jnp.searchsorted(start, e, side="right") - 1, 0, start.shape[0] - 1)
        loc = e - start[k]
        d = dim[k]
        ijk = i0[k] + jnp.stack([loc // (d[:, 1] * d[:, 2]), (loc // d[:, 2]) % d[:, 1], loc % d[:, 2]], -1)
        ok = (e < start[-1]) & jnp.all((ijk >= 0) & (ijk < n), -1)
        ijk = jnp.clip(ijk, 0, n - 1)
        return k, ok, lo + h * ijk.astype(jnp.float64), (ijk[:, 0] * n[1] + ijk[:, 1]) * n[2] + ijk[:, 2]

    @jax.jit
    def boxes(out, f, org, s, d, vol, lo, h, VLO, VHI):  # noqa: N803, PLR0913 -- pass A: outside a box, the distance
        # out (blocks, B, B, B): the grid by blocks of B^3 nodes; per piece its block f (out.shape[0]: none), the
        # block's first node org, the piece's first node s and dims d in the block, its box vol. The node coordinates
        # and the distance per axis, as pass B's, then summed over the block: the work is dense in the block, with
        # no search for an evaluation's item and one block of the grid updated per piece
        r = jnp.arange(out.shape[1])
        x = lo[None, :, None] + h * (org[:, :, None] + r).astype(jnp.float64)  # (K, 3, B) the block's nodes per axis
        o = jnp.maximum(jnp.maximum(VLO[vol][:, :, None] - x, x - VHI[vol][:, :, None]), 0.0)
        q, m = o * o, (r >= s[:, :, None]) & (r < (s + d)[:, :, None])
        dd = jnp.sqrt(q[:, 0, :, None, None] + q[:, 1, None, :, None] + q[:, 2, None, None, :])
        ok = m[:, 0, :, None, None] & m[:, 1, None, :, None] & m[:, 2, None, None, :] & (dd > 0)
        return out.at[f].min(jnp.where(ok, dd, jnp.inf), mode="drop")

    @functools.partial(jax.jit, static_argnums=(1, 2, 3, 4))
    def inner(out, E, NL, P, F, e0, start, i0, dim, vol, mesh, lo, h, n, R, t, kind, l0, nl, q0, nq, L, Q, VLO, VHI):  # noqa: N803, PLR0913 -- pass B
        k, ok, x, flat = nodes(e0, E, start, i0, dim, lo, h, n)
        v = vol[k]
        o = jnp.maximum(jnp.maximum(VLO[v] - x, x - VHI[v]), 0.0)
        ok = ok & (jnp.sum(o * o, -1) == 0.0)  # inside the box (pass A takes the others: the same arithmetic)
        xl = jnp.einsum("ei,eij->ej", x - t[v], R[v])  # R^T (x - t): the volume's frame
        kv = kind[v]
        slot = jnp.arange(NL)
        Pl = 0 if F else P  # F: the planes flat, below; else P per leaf (the most planes of a leaf of the kind)
        L = dict(L, PN=L["PN"][:, :Pl], PH=L["PH"][:, :Pl], PM=L["PM"][:, :Pl], PNn=L["PNn"][:, :Pl])
        g = jnp.clip(l0[kv][:, None] + slot[None], 0, L["TYP"].shape[0] - 1)  # (E, NL) the kind's leaves
        cv = _leaf_eval(L, g.reshape(-1), jnp.repeat(xl, NL, 0)[:, None, :])[:, 0].reshape(E, NL)
        cv = jnp.min(jnp.where(slot[None] < nl[kv][:, None], cv, jnp.inf), -1)
        if not F:
            return out.at[jnp.where(ok, flat, out.shape[0])].min(jnp.where(mesh[k], 0.0, cv), mode="drop")
        # the kind's leaves' planes, flat (``_planes``: P slots, not NL times the most planes of a leaf), with the
        # leaf's arithmetic: a node's bound is the minimum of every term of every leaf, in any grouping
        ps = jnp.arange(P)
        qq = jnp.clip(q0[kv][:, None] + ps[None], 0, Q["PH"].shape[0] - 1).reshape(-1)  # (E P,) the kind's planes
        y0 = jnp.repeat(xl, P, 0)[:, None, :] - Q["O"][qq][:, None, :]
        dp = jnp.abs(jnp.einsum("kni,kpi->knp", y0, Q["PN"][qq][:, None, :]) - Q["PH"][qq][:, None, None])
        dp = (dp / Q["PNn"][qq][:, None, None])[:, 0, 0].reshape(E, P)
        cv = jnp.minimum(cv, jnp.min(jnp.where(ps[None] < nq[kv][:, None], dp, jnp.inf), -1, initial=jnp.inf))
        val = jnp.where(mesh[k], 0.0, cv)
        return out.at[jnp.where(ok, flat, out.shape[0])].min(val, mode="drop")

    return boxes, inner


def _ranges(blo, bhi, lo, h, n, pad):
    """Return (first node index, range dims) per box of the nodes within ``pad`` of it, plus one node each side
    (a superset: whatever rounding gives the node coordinates).
    """
    a = np.floor((blo - pad - lo) / h).astype(np.int64) - 1
    b = np.ceil((bhi + pad - lo) / h).astype(np.int64) + 1
    a, b = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
    return a, np.maximum(b - a + 1, 0) * (bhi >= blo).all(-1, keepdims=True)


BLOCK = 8  # nodes along each axis of the blocks pass A's ranges are cut into (speed only: the result is the same)
PIECES = 1 << 22  # pass A's pieces held on the host at once, at most about (memory only: the result is the same)


def _near(U, it, i0, dim, blo, bhi, lo, h, n):  # noqa: N803, PLR0913 -- U the bound so far
    """Yield (box, first node index, range dims) of the pieces of pass A's ranges worth evaluating, a slice of the boxes
    at a time (at most ``PIECES`` pieces each, or one box's: a geometry of many thin boxes, wires, has hundreds of
    millions in all).

    Pass A's ranges (boxes ``it``, ranges i0, dim) are cut into ``BLOCK``-node blocks; a block is kept where the
    distance between the box and the block's nodes' box is at most the largest bound so far there (U, at the nodes)
    plus one spacing.

    A block left out holds no node where the box's term is below the bound so far: the term is the node's distance to
    the box to within float64 rounding (relative 1e-15 of the coordinates), and that distance exceeds U there by a
    spacing. So the minimum, the result, is unchanged.
    """
    nb = -(-np.asarray(n) // BLOCK)
    Um = np.pad(U, [(0, int(x)) for x in nb * BLOCK - n]).reshape(nb[0], BLOCK, nb[1], BLOCK, nb[2], BLOCK)
    Um = Um.max((1, 3, 5)) + h  # U >= 0: the padding raises no maximum
    b0 = [np.arange(int(x)) * BLOCK for x in nb]  # per axis, the blocks' first and last node indices
    b1 = [np.minimum(x + BLOCK, int(m)) - 1 for x, m in zip(b0, n, strict=True)]
    gap, over = [], []
    for ax in range(3):
        g = np.maximum(
            np.maximum(blo[it, ax, None] - (lo[ax] + h * b1[ax]), lo[ax] + h * b0[ax] - bhi[it, ax, None]), 0
        )
        gap.append(g)
        over.append((b0[ax] < (i0[:, ax] + dim[:, ax])[:, None]) & (b1[ax] >= i0[:, ax, None]))
    step = max(1, PIECES // int(np.prod(nb)))  # boxes per slice: at most PIECES (box, block) pairs, kept or not
    for s0 in range(0, len(it), step):
        sl = slice(s0, s0 + step)
        d2 = gap[0][sl, :, None, None] ** 2 + gap[1][sl, None, :, None] ** 2 + gap[2][sl, None, None, :] ** 2
        keep = (
            (d2 <= Um[None] ** 2) & over[0][sl, :, None, None] & over[1][sl, None, :, None] & over[2][sl, None, None, :]
        )
        r, *bk = np.nonzero(keep)
        r = r + s0
        a0 = np.stack([np.maximum(i0[r, ax], b0[ax][bk[ax]]) for ax in range(3)], -1)
        a1 = np.stack([np.minimum(i0[r, ax] + dim[r, ax] - 1, b1[ax][bk[ax]]) for ax in range(3)], -1)
        yield it[r], a0, a1 - a0 + 1


def _pieces(i0, dim, B, nb):  # noqa: N803 -- B the block size
    """Return the ranges (first node i0, dims dim >= 1) cut at the ``B``-node blocks: per piece (its range, its flat
    block index in the (nb) blocks, the block's first node, the piece's first node in the block, its dims).
    """
    a = i0 // B
    nk = (i0 + dim - 1) // B - a + 1
    tot = np.prod(nk, -1)
    if np.all(tot == 1):  # each range in one block already (``_near``'s pieces): the same pieces, without the cut
        org = a * B
        return np.arange(len(i0)), (a[:, 0] * nb[1] + a[:, 1]) * nb[2] + a[:, 2], org, i0 - org, dim
    rep = np.repeat(np.arange(len(i0)), tot)
    q = np.arange(int(tot.sum())) - np.repeat(np.cumsum(tot) - tot, tot)
    nr = nk[rep]
    blk = a[rep] + np.stack([q // (nr[:, 1] * nr[:, 2]), (q // nr[:, 2]) % nr[:, 1], q % nr[:, 2]], -1)
    org = blk * B
    p0 = np.maximum(i0[rep], org)
    p1 = np.minimum(i0[rep] + dim[rep], org + B)
    return rep, (blk[:, 0] * nb[1] + blk[:, 1]) * nb[2] + blk[:, 2], org, p0 - org, p1 - p0


def _pass_a(boxes, U, chunks, cap, dev):  # noqa: N803 -- U the bound so far
    """Return the bound U (shape n) lowered by pass A's pieces (``chunks`` of boxes vol, ranges i0, dim), on the grid
    by blocks, about ``PIECES`` pieces at a time: each node's value is the minimum of its terms, so the order and the
    grouping of the pieces leave the result unchanged, bit for bit."""
    import jax.numpy as jnp

    B, n = BLOCK, np.asarray(U.shape)
    nb = -(-n // B)
    Ub = np.pad(U, [(0, int(x)) for x in nb * B - n], constant_values=cap)
    Ub = jnp.asarray(Ub.reshape(nb[0], B, nb[1], B, nb[2], B).transpose(0, 2, 4, 1, 3, 5).reshape(-1, B, B, B))
    K = max(1, (1 << 22) // B**3)  # pieces per call (2^22 nodes)

    def run(Ub, held):  # noqa: N803
        vol, i0, dim = (np.concatenate([c[k] for c in held]) for k in range(3))
        rep, f, org, s, d = _pieces(i0, dim, B, nb)  # each piece in one block
        vol = vol[rep]
        pad = -len(f) % K
        f = np.concatenate([f, np.full(pad, Ub.shape[0], np.int64)])  # padding pieces: dropped
        org, s, d, vol = (np.concatenate([a, np.zeros((pad, *a.shape[1:]), a.dtype)]) for a in (org, s, d, vol))
        for k0 in range(0, len(f), K):
            sl = slice(k0, k0 + K)
            Ub = boxes(Ub, f[sl], org[sl], s[sl], d[sl], vol[sl], dev["lo"], dev["h"], dev["VLO"], dev["VHI"])
        return Ub

    held, size = [], 0
    for c in chunks:
        held.append(c)
        size += len(c[0])
        if size >= PIECES:
            Ub, held, size = run(Ub, held), [], 0
    if size:
        Ub = run(Ub, held)
    out = np.asarray(Ub).reshape(nb[0], nb[1], nb[2], B, B, B).transpose(0, 3, 1, 4, 2, 5)
    return out.reshape(nb * B)[: n[0], : n[1], : n[2]]


def _items(dim, seen):
    """Return the boxes with nodes in their ranges (dims dim), but the volumes the navigator cannot be in (``seen``
    false: such a volume bounds nothing a photon meets); the meshes' boxes follow the volumes'."""
    cnt = np.prod(dim, -1)
    cnt[: len(seen)] = np.where(seen, cnt[: len(seen)], 0)
    return np.flatnonzero(cnt > 0)


def bound(nav, lo, h, n, cap):
    """Return the proven clearance (float32, shape n) at the nodes lo + h i, at most ``cap`` (m) before the band.

    On the device in float64 (``jax.experimental.enable_x64``), in two passes: (B) over flat evaluation lists, at the
    nodes of its box that lie inside it, a volume's leaf bound, a mesh's 0; (A) for every volume and mesh, the distance
    to its box at the nodes within ``cap`` of it that lie outside it, where it may be below the bound pass B left
    (``_near``), over its ranges cut at the ``BLOCK``-node blocks, each piece min-reduced into its block (inside: the
    box distance is 0, with the same arithmetic as pass A, so each node takes exactly one of the two terms of each
    volume). The ranges are padded by one node (a superset whatever the rounding). A node's value is min(cap, every
    term): a term >= cap, or above the bound so far, cannot lower it. The volumes are those the navigator can be in
    (``navigator_build.navigable``), and every mesh.
    """
    import jax.numpy as jnp
    from jax.experimental import enable_x64

    A = nav.arrays
    H = A.host
    T = {k: np.asarray(v, np.float64) for k, v in A.csg.T.items()}
    l0, nl = np.asarray(A.csg.K["l0"], np.int64), np.asarray(A.csg.K["nl"], np.int64)
    nv = int(A.n)
    mlo, mhi = mesh_boxes(nav)  # boxes nv.. are the meshes': 0 inside, the box distance outside
    lo_w = np.concatenate([np.asarray(A.lo_w, np.float64)[:nv], mlo])
    hi_w = np.concatenate([np.asarray(A.hi_w, np.float64)[:nv], mhi])
    R, tt, kind = np.asarray(H["R"], np.float64), np.asarray(H["t"], np.float64), np.asarray(H["kind"], np.int64)
    lo, n = np.asarray(lo, np.float64), np.asarray(n, np.int64)
    cap = float(cap)
    nvm = len(lo_w)
    kind_all = np.concatenate([kind[:nv], np.zeros(nvm - nv, np.int64)])
    seen = np.zeros(nv, bool)
    seen[navigable(A)] = True
    with enable_x64():
        boxes, inner = _kernels()
        Lh = _leaf_tables(T)
        Ld = {k: jnp.asarray(v) for k, v in Lh.items()}
        q0, nq, pk, fk, Qh = _planes(Lh, l0, nl)
        Qd = {k: jnp.asarray(v) for k, v in Qh.items()}
        out = jnp.full(int(np.prod(n)) + 1, cap)  # the last cell takes the dropped evaluations
        dev = dict(lo=jnp.asarray(lo), h=jnp.asarray(h, jnp.float64), n=jnp.asarray(n), VLO=jnp.asarray(lo_w),
                   VHI=jnp.asarray(hi_w), R=jnp.asarray(R), t=jnp.asarray(tt), kind=jnp.asarray(kind_all),
                   l0=jnp.asarray(l0), nl=jnp.asarray(nl), q0=jnp.asarray(q0), nq=jnp.asarray(nq))  # fmt: skip
        i0, dim = _ranges(lo_w, hi_w, lo, h, n, 0.0)  # pass B
        items = _items(dim, seen)
        ka, vm = kind_all[items], items < nv
        F = vm & fk[ka]  # (NL, P, flat): a mesh's (1, 1, padded)
        key = np.stack([np.where(vm, nl[ka], 1), np.where(F, nq[ka], np.where(vm, pk[ka], 1)), F], -1)
        for NL, P, Fl in np.unique(key, axis=0):  # one group per key, its calls sized to it
            sel = np.all(key == (NL, P, Fl), -1)
            it, gi0, gdim = items[sel], i0[items[sel]], dim[items[sel]]  # its calls sized to it
            start = np.concatenate([[0], np.cumsum(np.prod(gdim, -1))]).astype(np.int64)
            sd, i0d, dimd = jnp.asarray(start), jnp.asarray(gi0), jnp.asarray(gdim)
            vol, mesh = jnp.asarray(it), jnp.asarray(it >= nv)
            E = 1 << max(10, int(np.log2(EVALS // (32 * (int(NL) + int(P) if Fl else int(NL) * int(P))))))
            for e0 in range(0, int(start[-1]), E):
                out = inner(out, E, int(NL), int(P), bool(Fl), e0, sd, i0d, dimd, vol, mesh, dev["lo"], dev["h"],
                            dev["n"], dev["R"], dev["t"], dev["kind"], dev["l0"], dev["nl"], dev["q0"], dev["nq"], Ld,
                            Qd, dev["VLO"], dev["VHI"])  # fmt: skip
        U = np.asarray(out[:-1]).reshape(tuple(n))
        i0, dim = _ranges(lo_w, hi_w, lo, h, n, cap)  # pass A: the pieces of its ranges that may lower the bound so far
        items = _items(dim, seen)
        out = _pass_a(boxes, U, _near(U, items, i0[items], dim[items], lo_w, hi_w, lo, h, n), cap, dev)
    scale = float(np.max(np.abs(np.concatenate([lo, lo + h * (n - 1)])))) + float(cap)
    c = np.maximum(out - float(rules.band(scale)), 0.0)
    c32 = c.astype(np.float32)
    up = c32.astype(np.float64) > c
    c32[up] = np.nextafter(c32[up], np.float32(0))
    return c32

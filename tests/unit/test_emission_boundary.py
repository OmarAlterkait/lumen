"""The emission layer's boundary term (lumen.transport.emission): without a crossing the rows are the source's, bitwise;
on a step list through planes where the response jumps (a 1D toy with a closed-form derivative) the photons moved with
their step's crossings plus the flux rows at those steps' ends are unbiased, also where the response has a boundary
layer far thinner than any step (an optically thick film: the layer moves with the photons), and their variance does
not grow as a crossing nears a step's end, the list's end or another crossing; a crossing's place moves as the
surface's own crossing does; a sharp cone's rows come in pairs, a node's two sides at common random numbers, a face on
a node is one crossing (the later step's), and a row at a face starts on it, in its side's piece."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.tools.stats import z_limit
from lumen.transport import emission

F32 = jnp.float32
NODES = np.linspace(-0.1, 0.1, 21)  # 20 steps of 1 cm along x
A0, B0 = NODES[:-1], NODES[1:]
W = (1.0 + 0.5 * np.arange(20) / 20) * (B0 - A0)  # each step's light (rising along the list)
P = W / W.sum()
N = 1 << 18


def _crossings(planes, k=4):
    """The walk's record of the step list at theta = 0 through planes normal to x (normal against the steps), as
    ``emission.crossings`` keeps it: a plane on a node is the later step's crossing at s = 0, with both faces' ends
    on it. Volume v: between planes v - 1 and v; face r: the plane r."""
    s, n, count = np.zeros((20, k), np.float32), np.zeros((20, k, 3), np.float32), np.zeros(20, np.int32)
    vb, va = (np.full((20, k), -1, np.int32) for _ in range(2))
    v0, v1 = (np.array([sum(p < x for p in planes) for x in X], np.int32) for X in (A0, B0))
    face = np.full((20, k), -1, np.int32)
    ends = {}
    for end, X in (("0", A0), ("1", B0)):
        on = np.array([planes.index(x) if x in planes else -1 for x in X], np.int32)
        ends |= {"srf" + end: on, "n" + end: np.where(on[:, None] >= 0, np.float32([-1, 0, 0]), np.float32(0))}
    for r, p in enumerate(planes):
        i = int(np.searchsorted(NODES, p, side="right") - 1)
        c = count[i]
        s[i, c], n[i, c], vb[i, c], va[i, c], face[i, c] = p - A0[i], (-1, 0, 0), r, r + 1, r
        count[i] += 1
    out = dict(s=s, n=n, count=count, vb=vb, va=va, v0=v0, v1=v1, srf=face, **ends)
    return {key: jnp.asarray(v) for key, v in out.items()}


LAYER = 1e-12  # m: an optically thick film's boundary layer (VUV in TPB: ~1e-14 m)


def _response(x, region, planes=None):
    """Each region's response along x: 1 + 2x left of the first plane, 0.2 + x between, 0.5 - x right of the last; with
    ``planes`` given, right of the last plane a boundary layer of width LAYER where it rises to 1.5 at the plane (a
    photon there escapes the film unabsorbed)."""
    right = 0.5 - x
    if planes is not None:
        right = right + (1.5 - (0.5 - planes[-1])) * jnp.exp(-jnp.maximum(x - planes[-1], 0.0) / LAYER)
    return jnp.choose(region, [1.0 + 2.0 * x, 0.2 + x, right], mode="clip")


def _regions(planes):
    return lambda x: sum((x > p).astype(jnp.int32) for p in planes) * (2 if len(planes) == 1 else 1)


def _exact(planes):
    """d/dtheta of sum_i W_i int F(a_i + theta + f l_i) df = sum_i W_i / l_i [F(b_i) - F(a_i)]."""
    reg = _regions(planes)
    f = lambda x: float(_response(jnp.asarray(x, F32), reg(jnp.asarray(x))))  # noqa: E731
    return sum(W[i] / (B0[i] - A0[i]) * (f(B0[i]) - f(A0[i])) for i in range(20))


def _tangents(planes, seed=0, layer=False):
    """Each sample's derivative (times N) of the light under a rigid shift along x: the photons moved with their
    step's crossings and the flux rows (``emission.boundary``), a per-sample noise eps ~ Exp(1) standing for the
    transport's; ``layer``: the response with its boundary layer."""
    ks = jax.random.split(jax.random.PRNGKey(seed), 4)
    i = jax.random.choice(ks[0], 20, (N,), p=jnp.asarray(P))
    f = jax.random.uniform(ks[1], (N,), F32, 1e-7, 1.0 - 1e-7)
    eps = jax.random.exponential(ks[2], (N,), F32)
    u = jax.random.uniform(ks[3], (N, 3), F32, 1e-7, 1.0 - 1e-7)
    cr, reg = _crossings(planes), _regions(planes)

    def light(theta):
        z = jnp.zeros(20, F32)
        a = jnp.stack([jnp.asarray(A0, F32) + theta, z, z], 1)
        b = jnp.stack([jnp.asarray(B0, F32) + theta, z, z], 1)
        e = emission.boundary(u, i, f, cr, a, b, jnp.asarray(W, F32), jnp.asarray(P, F32))
        w = jnp.asarray(W / P, F32)[e.i] * e.factor
        x = a[e.i, 0] + e.f * (b[e.i, 0] - a[e.i, 0])
        x = jnp.where(e.edge.on, jax.lax.stop_gradient(x), x)  # a flux row held at its step's end
        return w * _response(x, reg(jax.lax.stop_gradient(x)), planes if layer else None) * eps

    return np.asarray(jax.jvp(light, (F32(0.0),), (F32(1.0),))[1], np.float64)


def test_without_a_crossing_every_row_is_the_source_s_bitwise():
    i = jnp.asarray(np.random.default_rng(1).integers(0, 20, 4096), jnp.int32)
    f = jnp.asarray(np.random.default_rng(2).random(4096), F32)
    u = jnp.asarray(np.random.default_rng(3).random((4096, 3)), F32)
    z = jnp.zeros(20, F32)
    a, b = jnp.stack([jnp.asarray(A0, F32), z, z], 1), jnp.stack([jnp.asarray(B0, F32), z, z], 1)
    e = emission.boundary(u, i, f, _crossings([]), a, b, jnp.asarray(W, F32), jnp.asarray(P, F32))
    assert not bool(jnp.any(e.edge.on)) and bool(jnp.all(e.factor == 1.0))
    assert np.array_equal(np.asarray(e.i), np.asarray(i)) and np.array_equal(np.asarray(e.f), np.asarray(f))
    e = emission.boundary(u, i, f, _crossings([0.005]), a, b, jnp.asarray(W, F32), jnp.asarray(P, F32))
    off = ~np.asarray(e.edge.on) & (np.asarray(e.i) != 10)  # a photon of a step without a crossing: its own f, bitwise
    assert np.array_equal(np.asarray(e.f)[off], np.asarray(f)[off])


@pytest.mark.parametrize(
    "planes",
    [[0.005], [1e-6], [0.1 - 1e-6], [0.0033, 0.0033 + 1e-6]],
    ids=["mid-step", "a micron past a node", "a micron before the end", "a micron film"],
)
def test_the_boundary_rows_carry_the_leibniz_term(planes):
    """The mean is the closed form (photons held at their places alone miss the jump: their mean has the other sign
    here)."""
    t = _tangents(planes)
    se = t.std() / np.sqrt(N)
    assert abs(t.mean() - _exact(planes)) < z_limit() * se, (t.mean(), _exact(planes), se)


@pytest.mark.parametrize(
    "planes",
    [lambda d: [0.0 + d], lambda d: [0.1 - d], lambda d: [0.0033, 0.0033 + d]],
    ids=["past a node", "before the end", "a film"],
)
def test_the_variance_does_not_grow_as_a_crossing_nears_a_step_end(planes):
    """The per-sample variance at 1 um from a step's end (or the list's end, or another crossing) is the one at 3 mm:
    no piece of the step shrinks with the distance (the arc map's grew as one over it)."""
    near, far = _tangents(planes(1e-6)).var(), _tangents(planes(3e-3)).var()
    assert 1 / 1.2 < near / far < 1.2, (near, far)


def test_a_plane_on_a_node_is_the_later_step_s_crossing():
    """A plane exactly on a node (a Geant4 step list's joint on a volume boundary): one crossing, of the later step at
    s = 0 (the walk's record). The light has a kink there (the light per length differs between the steps); with the
    flux row at the later step's start on the plane's near side (its ``v0``), the mean is the derivative of a plane
    just past the node, the limit from that side."""
    planes = [float(NODES[10])]
    t = _tangents(planes)
    se = t.std() / np.sqrt(N)
    want = _exact([float(NODES[10]) + 1e-7])
    assert abs(t.mean() - want) < z_limit() * se, (t.mean(), want, se)


def test_a_boundary_layer_thinner_than_any_step_leaves_the_mean_the_closed_form():
    """The response right of the plane rises to 1.5 within 1e-12 m of it (an optically thick film, where a photon at
    the face escapes unabsorbed): the derivative is the jump of the values outside the layer, which the photons moved
    with the crossing see (a photon held at its place would leave the layer's gradient to samples that never fall in
    it, and a row started on the face would read 1.5)."""
    planes = [0.005]
    t = _tangents(planes, layer=True)
    se = t.std() / np.sqrt(N)
    assert abs(t.mean() - _exact(planes)) < z_limit() * se, (t.mean(), _exact(planes), se)


def test_a_crossing_s_place_moves_as_the_surface_s_crossing():
    """On a sphere of radius 0.5 m the place's derivative is the exact crossing's (the tangent plane's first order)."""
    a0, d0 = np.array([0.1, -0.7, 0.05]), np.array([0.05, 1.0, 0.1]) / np.linalg.norm([0.05, 1.0, 0.1])
    ln = 1.0

    def s_exact(a):  # |a + s d| = 0.5, the first root
        b, c = a @ d0, a @ a - 0.25
        return -b - np.sqrt(b * b - c)

    s0 = s_exact(a0)
    y = a0 + s0 * d0
    cr = dict(count=jnp.ones(1, jnp.int32), s=jnp.asarray([[s0]], F32), n=jnp.asarray([[-y / 0.5]], F32))
    for v in np.eye(3):
        a = jnp.asarray(a0, F32)[None]
        tan = jax.jvp(lambda t, v=v: emission.place(cr, a + t * v, a + t * v + ln * jnp.asarray(d0, F32)),
                      (F32(0.0),), (F32(1.0),))[1]  # fmt: skip
        h = 1e-5
        want = (s_exact(a0 + h * v) - s_exact(a0 - h * v)) / (2 * h) / ln
        assert float(tan[0, 0]) == pytest.approx(want, rel=1e-4, abs=1e-6), (v, float(tan[0, 0]), want)


# ------------------------------------------------------------------- the walk (``crossings``) on a real geometry
HOLDERS = (-0.25, -0.15, -0.05, 0.05, 0.15, 0.25)  # m: six CPA-like foil holders along x (lumen's film toy)
LINE = (0.05, 0.03)  # m: the walks' (y, z)


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """The film toy with six holders (each a 1 mm painted foil and a 25.4 um WLS film: three visible faces along x),
    and its operands."""
    from film_toy import RECIPE, film_gdml

    import lumen
    from lumen import api
    from lumen.build import pack
    from lumen.transport import step as steps

    tmp = tmp_path_factory.mktemp("film")
    src = tmp / "film.gdml"
    src.write_text(film_gdml(tuple(((1e3 * x, 0.0, 0.0), None) for x in HOLDERS)))
    det = lumen.load(lumen.convert(src, tmp / "film.lumen", recipe=RECIPE))
    model = api._model(det)
    return det, steps.operands(model, api._to_device(pack.pack(det, det.params())), None, steps.Controls())


def _record(film, a, b):
    """The float64 walk's record of the segments a -> b (N, 3) (called without JAX's 64-bit mode)."""
    from lumen import api

    return {k: np.asarray(v) for k, v in api._crossings(*film, (jnp.asarray(a), jnp.asarray(b)), "xla").items()}


def _walk(film, nodes):
    """Return per segment of the polyline through ``nodes`` (x, m; at LINE) the x of each recorded crossing."""
    x = np.asarray(nodes, np.float32)
    pts = np.stack([x, np.full_like(x, LINE[0]), np.full_like(x, LINE[1])], 1)
    cr = _record(film, pts[:-1], pts[1:])
    return [np.float64(x[j]) + cr["s"][j, : cr["count"][j]] for j in range(len(x) - 1)], cr


def _faces(film):
    """The faces along the line: the walk of one segment through the whole tank."""
    (xs,), _ = _walk(film, [-0.9, 0.9])
    assert len(xs) == 3 * len(HOLDERS) and np.all(np.diff(xs) > 0), xs
    return xs


@pytest.mark.parametrize("kind", ["joints on every face", "joints inside the foils and films", "even steps"])
def test_every_face_is_one_crossing_of_one_step(film, kind):
    """A step list along the line, joined (each step's end the next one's start) as Geant4 writes it: with its joints
    on the faces (transportation ends a step on every volume boundary; float32 places them up to 15 nm off, more than
    the walk's 4 nm reach), inside the foils and films, or at even spacing. Every face is one crossing of one step, and
    the volumes chain: a crossing's volume before is the one after the previous crossing, a step's first piece the
    previous step's last."""
    faces = _faces(film)
    tol = 1e-6  # m: the float32 rounding of a place at 0.9 m a few times over, below half the film (12.7 um)
    nodes = {"joints on every face": np.r_[-0.9, faces, 0.9],
             "joints inside the foils and films": np.r_[-0.9, faces[1::3] - 3e-4, faces[1::3] + 1.27e-5, 0.9],
             "even steps": np.linspace(-0.9, 0.9, 200)}[kind]  # fmt: skip
    nodes = np.sort(nodes)
    gap = np.min(np.abs(faces[:, None] - nodes[None]), 1)
    assert np.all(gap < 1e-6) if kind == "joints on every face" else np.all(gap > 1.2e-5)  # on a face, or off it
    per, cr = _walk(film, nodes)
    got = np.concatenate(per)
    assert len(got) == len(faces) and np.all(np.abs(got - faces) < tol), (got, faces)
    chain = []
    for j, c in enumerate(cr["count"]):
        k = [(int(b), int(a)) for b, a in zip(cr["vb"][j, :c], cr["va"][j, :c], strict=True)]
        chain += k
        assert (k[0][0], k[-1][1]) == (cr["v0"][j], cr["v1"][j]) if k else cr["v0"][j] == cr["v1"][j]
    assert all(p[1] == q[0] for p, q in zip(chain, chain[1:], strict=False)), chain
    assert np.array_equal(cr["v1"][:-1], cr["v0"][1:])


def test_every_crossing_is_recorded_and_the_walk_refuses_a_trace(film):
    """The walk records every crossing of every segment, however many (64 lines of 18 faces each, more than its first
    room ``EMISSION_SEGMENT_CROSSINGS``): no cap, nothing lost. Its decisions are host values: traced segments are
    refused."""
    from lumen import api
    from lumen.rules.choices import EMISSION_SEGMENT_CROSSINGS as K

    faces = _faces(film)
    assert len(faces) > K
    y = np.linspace(-0.15, 0.15, 64, dtype=np.float32)
    a = np.stack([np.full_like(y, -0.9), y, np.full_like(y, LINE[1])], 1)
    b = a + np.asarray([1.8, 0.0, 0.0], np.float32)
    cr = _record(film, a, b)
    assert np.all(cr["count"] == len(faces))
    with pytest.raises(NotImplementedError, match="its positions must be concrete"):
        jax.jit(lambda q: api._crossings(*film, (q, q + 1.0), "xla")["s"])(jnp.asarray(a))
    # which segments are lit may be traced (a jax.vmap over a charge): every one is walked
    lit = jax.vmap(lambda q: api._crossings(*film, (a[:1], b[:1], q[None] != 0.0), "xla")["count"])
    assert np.array_equal(np.asarray(lit(jnp.asarray([1.0, 2.0]))), np.full((2, 1), len(faces)))


def test_every_end_on_a_face_names_it_at_any_angle(film):
    """An end within a float32 rounding of a face is on it, whatever the track's angle to the face: joints on every
    face (up to 15 nm off, more than float64's reach), and tracks that meet the outer faces at 0.01 and 0.005 rad
    (measured along the track, 100 and 200 times farther: most of them were on no
    face; below 1 / GRAZE = 0.004 rad the navigator itself knows no start's face)."""
    faces = _faces(film)
    _, cr = _walk(film, np.r_[-0.9, faces, 0.9])
    assert np.all(cr["srf1"][:-1] >= 0) and np.all(cr["srf0"][1:] >= 0), (cr["srf0"], cr["srf1"])
    x, y = np.repeat(faces[::3], 40), np.tile(np.linspace(-0.15, 0.15, 40), len(faces[::3]))
    at = np.stack([x, y, np.full_like(x, LINE[1])], 1).astype(np.float32)
    for angle in (1e-2, 5e-3):
        off = 0.02 * np.array([np.sin(angle), 0.0, -np.cos(angle)], np.float32)
        assert np.all(_record(film, at - off, at)["srf1"] >= 0) and np.all(_record(film, at, at - off)["srf0"] >= 0)


def test_a_row_on_a_face_crosses_it_or_not_by_its_direction(film):
    """The first float32 query of the rows at each face the line crosses, one on either side: towards the face a
    crossing at no distance into the other side's volume, away from it none. The face and its normal say so, the
    normal's sign too: the place is up to 15 nm to either side."""
    from lumen import api
    from lumen.record import Photons
    from lumen.transport import state
    from lumen.transport import step as steps

    det, ops = film
    model = api._model(det)
    _, cr = _walk(film, [-0.9, 0.9])
    m = int(cr["count"][0])
    rng = np.random.default_rng(4)
    c = rng.uniform(0.1, 1.0, 64) * np.where(np.arange(64) % 2, 1.0, -1.0)  # the directions' cosines to the line
    phi = rng.uniform(0, 2 * np.pi, 64)
    dirs = np.stack([c, np.sqrt(1 - c * c) * np.cos(phi), np.sqrt(1 - c * c) * np.sin(phi)], 1).astype(np.float32)

    @jax.jit
    def first(x, d, vol, srf, sn):
        edge = emission.EdgeRow(on=jnp.bool_(True), vol=vol, srf=srf, sn=sn)
        row = Photons(x=x, d=d, t=F32(0), lam=F32(450.0), w=F32(1), pol=jnp.zeros((2, 3)), edge=edge)
        q = steps._query(model, ops, state.start(row, vol, 0, moving=True)._replace(chain=None), F32(1e3))
        return q["hit"], q["t"], q["vol_after"]

    for k in range(m):
        x = np.array([np.float32(-0.9) + cr["s"][0, k], *LINE], np.float32)
        for side, other, to in ((cr["vb"], cr["va"], 1.0), (cr["va"], cr["vb"], -1.0)):
            hit, t, after = (np.asarray(v) for v in jax.vmap(
                lambda d, k=k, x=x, side=side: first(x, d, jnp.asarray(side[0, k]), jnp.asarray(cr["srf"][0, k]),
                                                     jnp.asarray(cr["n"][0, k])))(dirs))  # fmt: skip
            towards = to * c > 0.0
            assert np.all((hit & (t < 1e-6))[towards]) and np.all(after[towards] == other[0, k]), (k, to)
            assert np.all((~hit | (t > 1e-6))[~towards]), (k, to)


def test_a_free_path_from_a_face_moves_with_the_row_until_it_leaves_the_face(film):
    """A row's start moves with its source, off the face's plane too: its free path's end is that of a photon that
    starts there on no face. A photon that met the face moves in its plane (the control). Once a row has met another
    surface it is such a photon: its ``edge`` names no face any more."""
    from types import SimpleNamespace

    from lumen import api
    from lumen.record import Photons
    from lumen.transport import moving_source as ms
    from lumen.transport import state
    from lumen.transport import step as steps

    n, d = jnp.asarray([-1.0, 0.0, 0.0]), jnp.asarray([0.6, 0.0, 0.8])
    model, z, on = SimpleNamespace(taper=(1e-3, 1e-2)), jnp.zeros(3), jnp.asarray
    jets = (dict(t=F32(1.0)), [dict(t=F32(0.0))] * 2, None)

    def end(q, srf, face):
        x = jnp.asarray([0.1, 0.0, 0.0]) + q
        ax = jnp.asarray([0.3, 0.0, 0.0])
        ch = ms.cone_start(x, d, ax, F32(0.0), F32(1.0), lambda v: (jnp.cross(v, n), z))
        ph = SimpleNamespace(x=x, d=d, srf=on(srf), sn=n, alive=on(True), chain=ch, edge=SimpleNamespace(srf=on(face)))
        sc = SimpleNamespace(ctx=dict(er=z, ei=z), end=SimpleNamespace(jets=jets), q=dict(hit=on(True)),
                             inside=on(False), chain=ch, s=F32(0.4), scatter=on(True))  # fmt: skip
        e = steps._free_end(model, None, ph, sc)
        return jnp.stack([e.f, e.s, e.vf])

    row, free, met = (np.asarray(jax.jacfwd(lambda q, a=a: end(q, *a))(z)) for a in ((3, 3), (-1, -1), (3, -1)))
    np.testing.assert_allclose(row, free, rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(met - free)) > 0.1  # (the start's normal motion dropped)

    det, ops = film
    x, cr = _walk(film, [-0.9, 0.9])
    k = 1  # the foil's far face, the film beyond it; back through the foil's own volume is opaque, so on through it
    edge = emission.EdgeRow(on=jnp.bool_(True), vol=on(cr["va"][0, k]), srf=on(cr["srf"][0, k]), sn=on(cr["n"][0, k]))
    ph = Photons(x=jnp.asarray([x[0][k], *LINE], F32), d=jnp.asarray([1.0, 0.0, 0.0]), t=F32(0), lam=F32(450.0),
                 w=F32(1), pol=jnp.zeros((2, 3)), edge=edge)  # fmt: skip
    start = state.start(ph, edge.vol, 0, moving=True)
    after, _ = jax.jit(lambda p: steps.step(api._model(det, moving=True), ops, p, jax.random.PRNGKey(0)))(start)
    assert int(start.edge.srf) == int(edge.srf) >= 0 and int(after.srf) not in (-1, int(edge.srf))
    assert int(after.edge.srf) == -1


def _bent_cr(faces, nseg=1):
    """The record of ``nseg`` segments, the first crossed at the arcs of ``faces`` = [(s, normal)], each a face."""
    k, nan = len(faces), np.zeros((nseg, len(faces)), np.int32)
    s, n = np.zeros((nseg, k), np.float32), np.zeros((nseg, k, 3), np.float32)
    s[0], n[0] = [f[0] for f in faces], [f[1] for f in faces]
    ends = {key: np.zeros(nseg, np.int32) for key in ("v0", "v1", "srf0", "srf1")}
    count = np.array([k] + [0] * (nseg - 1), np.int32)
    cr = dict(s=s, n=n, count=count, vb=nan, va=nan, srf=nan, n0=n[:, 0], n1=n[:, 0], **ends)
    return {key: jnp.asarray(v) for key, v in cr.items()}


@pytest.mark.parametrize("name", ["segment", "steps", "stopping"])
def test_the_chain_s_columns_are_those_of_the_place_a_photon_was_drawn_at(name):
    """Between two crossings that move differently a photon's place moves by f = g + Delta(g): its first chain's columns
    along the segment are the derivatives in the drawn g, so their tangents are the slopes along g of the tangents of
    x and of the direction's cosine to the segment. (In f alone, Delta' was missing, and with it a seventh of the x
    derivative of a track through a glass shell; one through both its sides had the wrong sign.)"""
    from lumen import sources as S  # noqa: N812
    from lumen.format.calibrations import Table

    p = {"materials/W/RINDEX": Table(np.array([2.0, 4.0]), np.array([1.33, 1.33]))}
    tab = S.RangeTable.of([20, 60, 100, 200, 300], [4.817, 2.654, 2.256, 2.015, 1.981], 1.0, 105.6583755)
    faces = [(0.2, (0.6, 0.0, -0.8)), (0.45, (-0.8, 0.0, -0.6))]
    z = jnp.asarray([0.0, 0.0, 1.0], F32)

    def source(t):
        a, d = jnp.stack([t, F32(0), F32(0)]), jnp.stack([jnp.sin(t), F32(0), jnp.cos(t)])
        if name == "segment":
            return S.CherenkovSegment("W", start=a, direction=d, length=0.7, beta=0.95)
        if name == "steps":
            b = jnp.asarray([0.95], F32)
            return S.CherenkovSteps("W", start=a[None], end=(a + 0.7 * d)[None], t_start=np.zeros(1), t_end=np.ones(1),
                                    beta_start=b, beta_end=0.9 * b, charge=-np.ones(1))  # fmt: skip
        return S.StoppingTrack("W", tab, tab.threshold(1.33), start=a, direction=d, energy=200.0, charge=-1.0)

    def rows(t):
        r = source(t).emitter(p, jax.random.PRNGKey(2), 4096, crossings=_bent_cr(faces))(0, 4096)
        return r.x, r.d, r.chain, r.edge.on

    (x, _, chain, on), (dx, dd, dchain, _) = jax.jvp(rows, (F32(0.0),), (F32(1.0),))
    length = float(chain.axis[0, 2])
    g, src = np.asarray(x[:, 2]), ~np.asarray(on)
    for lo, hi in ((0.0, 0.2), (0.2, 0.45), (0.45, length)):
        k = np.flatnonzero(src & (g > lo + 0.01) & (g < hi - 0.01))
        fit = lambda v, k=k: np.polyfit(g[k] / length, np.asarray(v, np.float64)[k], 1)[0]  # noqa: E731 -- d / dg
        for c in range(3):
            got = np.asarray(dchain.axis)[k, c]
            np.testing.assert_allclose(got, fit(dx[:, c]), atol=2e-3 * length + 0.02 * abs(fit(dx[:, c])))
        if chain.df is None:
            continue
        # the cosine to the segment, c = d . u (the segment's turn du = x at rest d: its own share taken out)
        turn = np.asarray(jax.jvp(lambda t: jnp.stack([jnp.sin(t), F32(0), jnp.cos(t)]), (F32(0),), (F32(1),))[1])
        cos = np.asarray(dd) @ np.asarray(z) + np.asarray(rows(F32(0.0))[1]) @ turn
        want = np.asarray(dchain.df) @ np.asarray(z) + np.asarray(chain.df) @ turn
        j = k[np.argsort(g[k])]
        mean = np.trapezoid(want[j], g[j] / length) / ((g[j[-1]] - g[j[0]]) / length)
        assert mean == pytest.approx((cos[j[-1]] - cos[j[0]]) / ((g[j[-1]] - g[j[0]]) / length), rel=0.02, abs=1e-3)


def _cone_rows(kink, n=1 << 16):
    """A sharp cone's rows on four unit steps: 0-1 and 2-3 collinear nodes, 1-2 a node turned by ``kink``, a gap after
    step 2 (free ends); no crossing."""
    t = np.array([np.cos(kink), np.sin(kink), 0.0])
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3.5, 0, 0]], np.float32)
    b = np.array([[1, 0, 0], [2, 0, 0], [2, 0, 0], [4.5, 0, 0]], np.float32)
    b[2] = a[2] + t
    light = jnp.asarray([1.0, 1.0, 1.0, 2.0], F32)
    u = jax.random.uniform(jax.random.PRNGKey(3), (n, 2))
    e = emission.cone_boundary(u, jnp.zeros(n, jnp.int32), jnp.full(n, 0.5, F32), _none(4), jnp.asarray(a),
                               jnp.asarray(b), light, light / light.sum(), lambda j, f: jnp.ones((), F32),
                               emission.pairs(n, 0, n))  # fmt: skip
    return e, np.asarray(light / light.sum())


@pytest.mark.parametrize("kink", [0.0, 0.1])
def test_a_cone_s_rows_come_in_pairs_and_carry_every_boundary_s_term(kink):
    """Each pair (photons 2m, 2m + 1) is rows or not as one; a node's second side (``mate``) is the photon after its
    first side, on the next step at f = 0; every side's weights sum, in expectation, to its term -+ p_j (the density
    1), a collinear node's too: its two steps may have different speeds, so different cones."""
    e, p = _cone_rows(kink)
    on, mate, i, f, w = (np.asarray(x) for x in (e.edge.on, e.edge.mate, e.i, e.f, e.factor))
    n = on.size
    assert np.array_equal(on[0::2], on[1::2])
    m = np.flatnonzero(mate)
    assert np.all(m % 2 == 1) and np.all(on[m - 1]) and np.all(f[m - 1] == 1.0) and np.all(f[m] == 0.0)
    assert np.all(i[m] == i[m - 1] + 1)
    for j in range(4):
        for fb in (0.0, 1.0):
            x = np.where(on & (i == j) & (f == fb), w, 0.0)
            assert abs(x.mean() - (1.0 if fb else -1.0) * p[j]) < z_limit(8) * x.std() / np.sqrt(n)


def _none(nseg):
    """A walk's record of ``nseg`` segments without a crossing."""
    i32 = jnp.int32
    none, vol, zero = jnp.full((nseg, 1), -1, i32), jnp.zeros(nseg, i32), jnp.zeros((nseg, 3))
    off = none[:, 0]
    return dict(s=jnp.zeros((nseg, 1), F32), n=jnp.zeros((nseg, 1, 3), F32), count=vol, vb=none, va=none, v0=vol,
                v1=vol, srf=none, srf0=off, srf1=off, n0=zero, n1=zero)  # fmt: skip


def test_a_face_on_a_cone_s_node_is_one_crossing_and_its_rows_start_on_it_in_their_side_s_volume():
    """A plane on a node is ONE crossing, of the later step (``crossings``; a second copy would count its term twice).
    Every row starts at its boundary; one at a face (both sides of each crossing, the node's two ends) starts
    on it (its code ``srf`` and normal ``sn``) and carries its side's volume: before and after a crossing, and
    at the node the volume before the plane on both its steps (the crossing at s = 0 holds the jump)."""
    n = 1 << 16
    a, b = jnp.asarray(np.stack([A0, 0 * A0, 0 * A0], 1), F32), jnp.asarray(np.stack([B0, 0 * B0, 0 * B0], 1), F32)
    on_node, inside = float(A0[7]), float(A0[12] + 0.004)
    cr = _crossings([on_node, inside])
    assert list(np.asarray(cr["count"])[[6, 7, 12]]) == [0, 1, 1]  # the walk's record: the node's later step
    u = jax.random.uniform(jax.random.PRNGKey(5), (n, 2))
    i, f = jax.random.randint(jax.random.PRNGKey(6), (n,), 0, 20), jax.random.uniform(jax.random.PRNGKey(7), (n,))
    e = emission.cone_boundary(u, i, f, cr, a, b, jnp.asarray(W, F32), jnp.asarray(P, F32),
                               lambda j, g: jnp.ones((), F32), emission.pairs(n, 0, n))  # fmt: skip
    on, mate, ii, ff, vol, srf, sn = (np.asarray(x) for x in (e.edge.on, e.edge.mate, e.i, e.f, e.edge.vol, e.edge.srf,
                                                              e.edge.sn))  # fmt: skip
    x = A0[ii] + ff * (B0[ii] - A0[ii])  # where each row starts (m)

    def rows(at, face):  # {(step, second side, volume)} of the rows that start on the plane at ``at``
        c = on & (np.abs(x - at) < 1e-8)
        assert np.all(srf[c] == face) and np.all(sn[c] == [-1.0, 0.0, 0.0])
        return set(zip(ii[c].tolist(), mate[c].tolist(), vol[c].tolist(), strict=True))

    assert rows(inside, 1) == {(12, False, 1), (12, True, 2)}  # a crossing: before the plane, after it
    # the plane on the node: a crossing of step 7 only, and the node's two ends, both before the plane
    assert rows(on_node, 0) == {(7, False, 0), (7, True, 1), (6, False, 0), (7, True, 0)}
    other = on & (np.abs(x - inside) > 1e-8) & (np.abs(x - on_node) > 1e-8)
    assert other.any() and np.all((ff[other] == 0.0) | (ff[other] == 1.0)) and np.all(srf[other] == -1)
    assert np.all(srf[~on] == -1) and np.all(sn[~on] == 0.0) and np.all(vol[~on] == -1)

"""The moving-source method's pin (lumen.transport.moving_source, lumen.transport.pin) with its own functions, float64:
a source above a plane, an isotropic direction, the end pinned on the plane, an integrand with an edge (a sensor's
rim) on the plane. Exact where the edge lies outside the taper ball about the source; NOT exact where it lies inside
(the documented limit: docs/explanation/position-derivatives.md)."""

import math

import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.tools.stats import z_limit
from lumen.transport import moving_source as ms
from lumen.transport import pin

R0 = 0.05  # m: the taper's radius in these toys
H = 0.02  # m: the source's height above the plane z = 0 (inside the taper radius)
DELTA = np.array([0.6, -0.3, -0.5])  # the source's motion per unit theta
SIG = 0.1  # m: the integrand's width on the plane
N = 1 << 18


def _f(y):
    return jnp.exp(-(y[..., 0] ** 2 + y[..., 1] ** 2) / (2 * SIG**2))


def _estimates(x_edge, d):
    """Per direction d (downward isotropic draws): d/dtheta of (pin factor) F(pinned end), F with the rim x < x_edge."""

    def one(d0):
        def est(th):
            x0 = jnp.array([0.0, 0.0, H]) + th * jnp.asarray(DELTA)
            ch = ms.drawn_start(x0, d0)

            def seg(x_, d_):
                return dict(y=x_ + (-x_[2] / d_[2]) * d_, t=-x_[2] / d_[2])

            G, G1, G2 = ms.jet(seg, x0, d0, ch)
            n = jnp.array([0.0, 0.0, 1.0])
            du, f = ms.surface_end(ch, d0, G["y"], n, [g["y"] for g in G1], [g["y"] for g in G2], jnp.bool_(True),
                                   G["t"], R0)  # fmt: skip
            y = ms.moved(G["y"], ms.col(G1, "y"), du)
            rim = (jax.lax.stop_gradient(y[0]) < x_edge).astype(y.dtype)
            return f * _f(y) * rim

        return jax.jvp(est, (0.0,), (1.0,))[1]

    return np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(d)))


def _truth(x_edge, n=600):
    """d/dtheta of E[F] = int_{x < x_edge} F(y) h / (4 pi r^3) dA (the isotropic flux on the plane), by quadrature and a
    central difference in theta (float64)."""
    gx, gw = np.polynomial.legendre.leggauss(n)

    def expect(th):
        x0 = th * DELTA + np.array([0.0, 0.0, H])
        lo, hi = -0.8, x_edge
        xs, wx = 0.5 * (hi - lo) * (gx + 1) + lo, 0.5 * (hi - lo) * gw
        ys, wy = 0.8 * gx, 0.8 * gw
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        r = np.sqrt((X - x0[0]) ** 2 + (Y - x0[1]) ** 2 + x0[2] ** 2)
        return float(
            np.sum(wx[:, None] * wy[None, :] * np.exp(-(X**2 + Y**2) / (2 * SIG**2)) * x0[2] / (4 * math.pi * r**3))
        )

    h = 1e-4
    return (expect(h) - expect(-h)) / (2 * h)


def _directions(seed):
    v = np.random.default_rng(seed).standard_normal((N, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v[v[:, 2] < -1e-6], N  # only the downward ones meet the plane


def _check(x_edge, seed):
    with jax.experimental.enable_x64():
        d, n_all = _directions(seed)
        e = _estimates(x_edge, d)
        tot = np.zeros(n_all)
        tot[: len(e)] = e  # the upward directions estimate 0
        return tot.mean(), tot.std(ddof=1) / math.sqrt(n_all), _truth(x_edge)


def test_the_pin_is_exact_with_the_rim_outside_the_taper_ball():
    assert R0 < 0.15
    m, se, want = _check(0.15, 3)
    assert abs(m - want) < z_limit() * se, (m, se, want)


@pytest.mark.xfail(strict=True, reason="a rim inside the taper ball co-moves with the source: its boundary term is "
                   "not carried (docs/explanation/position-derivatives.md)")  # fmt: skip
def test_the_pin_is_not_exact_with_the_rim_inside_the_taper_ball():
    m, se, want = _check(0.01, 4)
    assert abs(m - want) < z_limit() * se, (m, se, want)


# ------------------------------------------------------------------------------- a film: anchors, wall factor, ends
KAPPA, AXIS = 2.0, np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])
MOVE = np.array([0.6, -0.3, -0.75])


def _film(h, mu1, mu2, t):
    """A film toy: a source at height h above a film (top z = 0, bottom z = -t; index-matched, straight),
    a direction drawn from exp(kappa d . a); a free path in the medium above (mu1: a bulk event, F1 at its pinned end)
    or the crossing at z = 0 (deterministic: propagated and anchored), then in the film (mu2) a bulk event (F2 at the
    pinned volume end, the wall factor's far wall the bottom) or the exit at z = -t (the pinned surface end, G there).
    Returns (estimator, truth) per sample functions; the truth is the s-quadrature of the expectation per direction."""
    y1, y2, y3 = jnp.array([0.01, 0.0, 0.005]), jnp.array([0.03, -0.02]), jnp.array([0.05, 0.01])
    up = jnp.array([0.0, 0.0, 1.0])
    sg = jax.lax.stop_gradient

    def f1(y):
        return jnp.exp(-jnp.sum((y - y1) ** 2) / (2 * 0.05**2))

    def f2(y):
        return (1.0 + 0.5 * y[2] / t) * jnp.exp(-jnp.sum((y[:2] - y2) ** 2) / (2 * 0.1**2))

    def g(y):
        return jnp.exp(-jnp.sum((y[:2] - y3) ** 2) / (2 * 0.1**2))

    def plane(zp):
        def seg(x_, d_):
            t_ = (zp - x_[2]) / d_[2]
            return dict(y=x_ + t_ * d_, t=t_, d=d_)

        return seg

    def est(th, d0, s1, s2):
        x0 = jnp.array([0.0, 0.0, h]) + th * jnp.asarray(MOVE)
        ch = ms.drawn_start(x0, d0, KAPPA * jnp.asarray(AXIS))
        G, G1, G2 = ms.jet(plane(0.0), x0, d0, ch)
        pol = (jnp.zeros(3), jnp.zeros(3))
        e1 = ms.free_path_end(ch, (x0, d0), s1, pol, jnp.bool_(True), R0, None, (G["t"], ms.col(G1, "t")))
        lw1 = jnp.log(e1.f) - mu1 * e1.s + mu1 * s1
        bulk1 = jnp.exp(lw1 - sg(lw1)) * f1(e1.x)
        lw = -mu1 * G["t"] + mu1 * sg(G["t"])
        t_u = sg(ms.col(G1, "t"))
        mo, seg = ms.motion(ch, G["t"]), (ch, d0)
        G_ = pin.spread(ch, d0, G["t"])
        ch = ch._replace(G=G_,
                         A=ms.col(G1, "y"), B=ms.col(G1, "d"), CA=sg(ms.col(G2, "y")), CB=sg(ms.col(G2, "d")),
                         h=sg(ch.h) - mu1 * t_u)  # fmt: skip
        dua, DU = ms.anchor_field(ch, G["y"], up, jnp.bool_(True), mo, seg, R0)
        ch = ch._replace(DU=DU)
        x, d = ms.moved(G["y"], ch.A, dua), ms.moved(G["d"], ch.B, dua)
        lw = lw + jnp.sum(sg(ch.h) * dua)
        ch = ms.rebase(ch, dua)
        H2, H21, H22 = ms.jet(plane(-t), x, d, ch)
        e2 = ms.free_path_end(ch, (x, d), s2, pol, jnp.bool_(True), R0, up, (H2["t"], ms.col(H21, "t")))
        lw2 = lw + jnp.log(e2.f) - mu2 * e2.s + mu2 * s2
        bulk2 = jnp.exp(lw2 - sg(lw2)) * f2(e2.x)
        du, f = ms.surface_end(ch, d, H2["y"], up, [q["y"] for q in H21], [q["y"] for q in H22], jnp.bool_(True),
                               H2["t"], R0)  # fmt: skip
        t_c = ms.moved(H2["t"], ms.col(H21, "t"), du)
        lw3 = lw + jnp.log(f) - mu2 * t_c + mu2 * sg(H2["t"])
        out = jnp.exp(lw3 - sg(lw3)) * g(ms.moved(H2["y"], ms.col(H21, "y"), du))
        b1 = (d0[2] >= 0.0) | (s1 < sg(G["t"]))
        return jnp.where(b1, bulk1, jnp.where(s2 < sg(H2["t"]), bulk2, out))

    gx, gw = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(64))

    def seg_int(mu, tt, fun, x, d):
        if mu == 0.0:
            return jnp.zeros(())
        v_end = -jnp.expm1(-mu * tt)
        v = 0.5 * v_end * (gx + 1.0)
        return 0.5 * v_end * jnp.sum(gw * jax.vmap(lambda s_: fun(x + s_ * d))(-jnp.log1p(-v) / mu))

    def expect(th, d):
        x0 = jnp.array([0.0, 0.0, h]) + th * jnp.asarray(MOVE)
        dn = d[2] < 0.0
        dz = jnp.where(dn, d[2], -1.0)
        t1 = -x0[2] / dz
        x = x0 + t1 * d
        t2 = -t / dz
        film = seg_int(mu2, t2, f2, x, d) + jnp.exp(-mu2 * t2) * g(x + t2 * d)
        return jnp.where(dn, seg_int(mu1, t1, f1, x0, d) + jnp.exp(-mu1 * t1) * film, seg_int(mu1, jnp.inf, f1, x0, d))

    def per(d0, s1, s2):
        return jax.jvp(lambda th: est(th, d0, s1, s2), (0.0,), (1.0,))[1], jax.grad(expect)(0.0, d0)

    return jax.jit(jax.vmap(per))


@pytest.mark.parametrize("case", [(0.054, 0.0, 300.0, 1e-3), (0.01, 20.0, 1e9, 25e-6), (0.06, 20.0, 1e9, 25e-6)])
def test_a_film_s_far_wall_inside_the_taper_is_exact(case):
    """A free path ending in a film whose far wall lies inside the volume taper (the wall factor),
    an anchored crossing, a pinned exit: est - truth within its error, per direction (paired)."""
    h, mu1, mu2, t = case
    n = 1 << 17
    with jax.experimental.enable_x64():
        rng = np.random.default_rng(622220)
        v = rng.standard_normal((8 * n, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        v = v[rng.random(len(v)) < np.exp(KAPPA * (v @ AXIS - 1.0))][:n]
        s1 = rng.exponential(1 / mu1, len(v)) if mu1 > 0 else np.full(len(v), 1e30)
        s2 = rng.exponential(1 / mu2, len(v))
        e, tr = (np.asarray(a) for a in _film(h, mu1, mu2, t)(jnp.asarray(v), jnp.asarray(s1), jnp.asarray(s2)))
    d = e - tr
    assert np.all(np.isfinite(d))
    assert abs(d.mean()) < z_limit() * d.std(ddof=1) / math.sqrt(len(d)), (d.mean(), d.std(ddof=1))


def test_an_end_back_at_its_chain_s_origin_co_moves():
    """A path that retraces itself (d -> -d at a backscatter) meets its chain's origin again for every u: the end's
    Jacobian vanishes (float32 leaves it at rounding, 1e-10 against motions of ~1 m, which a test against J's own size
    passes and whose inverse's derivative overflows: NaN). The pin measures J against the motions that formed it, so the
    end co-moves: du = 0, factor 1, its derivative finite and 0 (the field's exact value at the origin, share 1)."""
    f32 = jnp.float32
    move, n = jnp.asarray([0.6, -0.3, 0.0], f32), jnp.asarray([0.0, 0.0, -1.0], f32)  # the origin stays on z = 0
    sg = jax.lax.stop_gradient

    def plane(zp):
        def seg(x_, d_):
            t_ = (zp - x_[2]) / d_[2]
            return dict(y=x_ + t_ * d_, t=t_, d=d_)

        return seg

    def est(th, x_base, d0):
        x0 = x_base + th * move
        ch = ms.drawn_start(x0, d0)
        G, G1, G2 = ms.jet(plane(2.0), x0, d0, ch)  # up to z = 2, then the backscatter: d -> -d, dd/du -> -dd/du
        back = ch._replace(A=ms.col(G1, "y"), B=-ms.col(G1, "d"), CA=sg(ms.col(G2, "y")), CB=-sg(ms.col(G2, "d")))
        H, H1, H2 = ms.jet(plane(0.0), G["y"], -G["d"], back)
        du, f = ms.surface_end(back, -G["d"], H["y"], n, [h["y"] for h in H1], [h["y"] for h in H2], jnp.bool_(True),
                               H["t"], R0)  # fmt: skip
        return du, f, H["y"] - x0, jnp.stack([h["y"] for h in H1], 1)

    # origins and directions whose rounded J is full rank (det / |J|^2 ~ 0.5: what a test against J's own size passes)
    cases = [((0.4563236, 0.06865796), (-0.29156771, -0.06449727, 0.9543733)),
             ((0.4046219, 0.07420834), (-0.35623017, 0.18026483, 0.91684496)),
             ((-0.6914419, 0.22228156), (-0.09824965, 0.53151202, 0.84133345)),
             ((0.6347391, 0.16729383), (-0.06749965, -0.88516301, 0.4603588)),
             ((0.5167745, -0.55509073), (0.163155, -0.11181876, 0.98024333))]  # fmt: skip
    for xy, d in cases:
        x_base, d0 = jnp.asarray([*xy, 0.0], f32), jnp.asarray(d, f32)
        (du, f, off, Y), (ddu, df, _, _) = jax.jvp(lambda th, x=x_base, d=d0: est(th, x, d), (f32(0.0),), (f32(1.0),))
        assert float(jnp.max(jnp.abs(off))) < 1e-6 and float(jnp.max(jnp.abs(Y))) < 1e-6  # at the origin, J ~ 0
        assert np.all(np.isfinite(np.asarray(du))) and np.all(np.isfinite(np.asarray(ddu))) and np.isfinite(float(df))
        assert float(f) == 1.0 and float(df) == 0.0 and np.all(np.asarray(du) == 0.0) and np.all(np.asarray(ddu) == 0.0)


# ------------------------------------------------------------- through the transport: what the method does not cover
@pytest.fixture(scope="module")
def toy_det(tmp_path_factory):
    from test_api import RECIPE, _toy, write

    import lumen

    tmp = tmp_path_factory.mktemp("moving")
    return lumen.load(lumen.convert(write(tmp, _toy()), tmp / "toy.lumen", recipe=RECIPE))


INSIDE = (0.0, 0.0, 0.3)  # m: in the toy's water
EZ = jnp.asarray([0.0, 0.0, 1.0], jnp.float32)


def _arrivals(det, x, t0=0.0):
    import lumen

    src = lumen.sources.Point(x, lam=400.0, n_photons=1.0, time=t0)
    p = src.parameters(det.params())
    return lumen.simulate(det, src, p, samples=256, seed=1, gate=(0.0, 150.0), backend="xla").arrivals.sum()


def test_a_second_derivative_through_a_position_is_refused(toy_det):
    """The moving-source method carries first derivatives only (its second-order terms are held), and a run without
    it differentiates a position pathwise: a nested jvp, a Hessian, and a mixed derivative of a position and a time
    (either nesting) raise GradientNotAvailable instead of a silent number."""
    from lumen.sources import GradientNotAvailable

    x0, f32 = jnp.asarray(INSIDE, jnp.float32), jnp.float32
    cases = {
        "jvp of jvp": lambda: jax.jvp(lambda x: jax.jvp(lambda y: _arrivals(toy_det, y), (x,), (EZ,))[1], (x0,), (EZ,)),
        "hessian": lambda: jax.hessian(lambda x: _arrivals(toy_det, x))(x0),
        "position over time": lambda: jax.jvp(
            lambda x: jax.jvp(lambda t: _arrivals(toy_det, x, t), (f32(0.0),), (f32(1.0),))[1], (x0,), (EZ,)
        ),
        "time over position": lambda: jax.jvp(
            lambda t: jax.jvp(lambda y: _arrivals(toy_det, y, t), (x0,), (EZ,))[1], (f32(0.0),), (f32(1.0),)
        ),
    }
    for run in cases.values():
        with pytest.raises(GradientNotAvailable, match="second derivative through a source position"):
            run()


@pytest.mark.slow
def test_the_health_comes_out_of_a_gradient_as_values(toy_det):
    """``value_and_grad(..., has_aux=True)`` with the run's health as the aux: numbers, not the derivative's tracers."""
    import lumen

    p, key = toy_det.params(), "materials/Water/ABSLENGTH"
    src = lumen.sources.Point(INSIDE, lam=400.0, n_photons=1.0)

    def light(a):
        out = lumen.simulate(toy_det, src, p.scale(key, a), samples=256, seed=1, gate=(0.0, 150.0), backend="xla")
        return out.arrivals.sum(), out.health

    (value, health), slope = jax.value_and_grad(light, has_aux=True)(jnp.float32(1.0))
    assert float(value) > 0.0 and np.isfinite(float(slope)) and int(health.nonfinite) == 0


def test_a_position_tangent_reaching_a_step_without_the_method_is_refused(toy_det):
    """Rows whose positions carry a tangent run through a photon loop built without the moving-source method (a plain
    Model: lumen.run, lumen.compare, a loop of one's own) are refused; so is a tangent on their directions."""
    import lumen
    from lumen import api
    from lumen import run as runner
    from lumen.build import pack
    from lumen.transport import step as steps

    model = api._model(toy_det)
    ops = steps.operands(model, api._to_device(pack.pack(toy_det, toy_det.params())), None, steps.Controls())
    key = jax.random.key_data(jax.random.PRNGKey(0))

    def loop(rows):
        return runner.trace(model, ops, rows, key, fields=runner.record_fields((), False), capacity=64, backend="xla")

    def at(x):
        return loop(lumen.sources.Point(x, lam=400.0).emit(None, jax.random.PRNGKey(0), 64)).count

    with pytest.raises(lumen.sources.GradientNotAvailable, match="without the moving-source method"):
        jax.jvp(at, (jnp.asarray(INSIDE, jnp.float32),), (EZ,))
    rows = lumen.sources.Point(INSIDE, lam=400.0, direction=(0.0, 0.0, 1.0)).emit(None, jax.random.PRNGKey(0), 64)
    with pytest.raises(lumen.sources.GradientNotAvailable, match="start directions"):
        jax.jvp(lambda d: loop(rows._replace(d=d)).count, (rows.d,), (jnp.ones_like(rows.d),))


def test_a_grazing_end_s_factor_is_finite():
    """A ray that meets a plane at cosine 2.6e-5: the end's columns are 4e4 long along the ray and of order 1 across
    it. A share formed in the scale of the whole columns divided by the square of 5e-20 (past float32's range): NaN,
    which exp(lw - sg(lw)) brings into the value. The factor is 1 and its derivative finite."""
    f32 = jnp.float32
    d0 = jnp.asarray([-2.5838614e-05, 0.254723, 0.967014], f32)
    n, x = jnp.asarray([1.0, 0.0, 0.0], f32), jnp.asarray([0.00605, 0.11514, 1.44229], f32)

    def seg(x_, d_):
        t_ = (0.0060245 - x_[0]) / d_[0]
        return dict(y=x_ + t_ * d_, t=t_)

    def factor(th):
        x0 = x + th * jnp.asarray([1.0, 0.3, -0.2], f32)
        ch = ms.drawn_start(x0, d0)
        G, G1, G2 = ms.jet(seg, x0, d0, ch)
        return ms.surface_end(ch, d0, G["y"], n, [g["y"] for g in G1], [g["y"] for g in G2], jnp.bool_(True), G["t"],
                              R0)[1]  # fmt: skip

    v, dv = jax.jvp(factor, (f32(0.0),), (f32(1.0),))
    assert float(v) == 1.0 and np.isfinite(float(dv))


@pytest.mark.parametrize("anchor", [False, True])
def test_the_focus_rule_is_its_eigenvalues_function(anchor):
    """``pin.near_focus``, formed without an eigen-decomposition, against one in float64: the move V, the co-moving
    share C and V's derivative, with equal, near and far apart eigenvalues on either side of its pieces."""
    from types import SimpleNamespace

    from lumen.rules.choices import FOCUS

    f2 = FOCUS**2
    if anchor:

        def share(z):
            w = np.clip((z / f2 - 1) / 3, 0, 1)
            return 1 - w * w * (3 - 2 * w)
    else:

        def share(z):
            return np.where(z < f2, (1 - z / f2) ** 2, 0.0)

    def want(J, m, Qn):
        X = J @ Qn
        z, U = np.linalg.eigh(X.T @ X)
        return Qn @ U @ np.diag((1 - share(z)) / z) @ U.T @ X.T @ m, Qn @ U @ np.diag(share(z)) @ U.T @ np.linalg.inv(
            Qn
        )

    rng = np.random.default_rng(3)
    a32 = lambda *a: [jnp.asarray(q, jnp.float32) for q in a]  # noqa: E731
    rule = jax.jit(jax.vmap(lambda J, dJ, m, r, No, Q: jax.jvp(
        lambda j: pin.near_focus(j, m, r, SimpleNamespace(No=No, Q=Q), anchor), (J,), (dJ,))))  # fmt: skip
    args, ref = [], []
    for i in range(600):
        rot = [np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(2)]
        Q, r = rot[0] @ np.diag([1.0, 10 ** rng.uniform(-1, 1)]) @ rot[1], 10 ** rng.uniform(-1, 1)
        Qi = np.linalg.inv(Q / r)
        s = 10 ** rng.uniform(-2, 0.5)
        J = (
            np.linalg.qr(rng.normal(size=(3, 2)))[0]
            @ np.diag([s, s * (1 + [1e-6, 1e-3, 0.3, 3.0][i % 4])])
            @ rot[0]
            @ Qi
        )
        dJ, m = rng.normal(size=(3, 2)) @ Qi * s, rng.normal(size=3)
        V, C = want(J, m, Q / r)
        e = 1e-6
        dV = (want(J + e * dJ, m, Q / r)[0] - want(J - e * dJ, m, Q / r)[0]) / (2 * e)
        args.append((J, dJ, m, r, np.array([0.0, 1.0, 1.0]), Q))
        ref.append((V, C, dV))
    (near, V, C), (_, dV, _) = rule(*a32(*(np.stack(a) for a in zip(*args, strict=True))))
    on = np.asarray(near)
    assert on.sum() > 200
    for got, k in ((V, 0), (C, 1), (dV, 2)):
        b = np.stack([q[k] for q in ref]).reshape(600, -1)
        err = np.linalg.norm(np.asarray(got, np.float64).reshape(600, -1) - b, axis=1) / (
            np.linalg.norm(b, axis=1) + 1e-2
        )
        assert err[on].max() < 1e-2, (k, err[on].max())


@pytest.mark.parametrize("anchor", [False, True])
def test_the_focus_rule_of_a_stretched_beam_is_finite_in_reverse_mode(anchor):
    """The branches a beam does not take overflow float32 at widths of 1e5 and more (a photon next to its track's
    threshold, whose cone turns fast): masked, they must leave no inf for a cotangent of 0 to meet."""
    from types import SimpleNamespace

    ch = SimpleNamespace(No=jnp.asarray([0.0, 1.0, 1.0]), Q=jnp.eye(2))

    def pull(J, dJ, m):
        def move(m, dJ):  # the move V and its derivative along the beam's variables, as an end takes them
            def f(t):
                near, V, _ = pin.near_focus(J + t * dJ, m, jnp.float32(1.0), ch, anchor)
                return jnp.where(near, V, 0.0)

            return jnp.sum(sum(jax.jvp(f, (jnp.float32(0.0),), (jnp.float32(1.0),))))

        return jax.grad(move, (0, 1))(m, dJ)

    wide = [(a, b) for a in (0.1, 1.0, 1e5, 1e10, 1e15, 1e19) for b in (0.1, 1.0, 1e5, 1e10, 1e15, 1e19)]
    J = jnp.stack([jnp.asarray([[a, 0.0], [0.0, b], [0.0, 0.0]], jnp.float32) for a, b in wide])
    for g in jax.vmap(lambda j: pull(j, 0.3 * j[::-1] + 0.1, jnp.asarray([0.3, 0.2, 0.1])))(J):
        assert np.all(np.isfinite(np.asarray(g)))


def test_a_beam_s_widening_is_free_of_the_detector_s_size():
    """The width against straight light's (``widening``, what the magnification bound reads) is 1 for straight light at
    any distance, the root of its segments' squared widths past a convex mirror, and the same for a detector scaled as a
    whole."""

    def beam(a, b, R):  # columns on axis: a from the source to the mirror, b on; the turn 1 + 2 a / R
        d, m = jnp.asarray([0.0, 0.0, 1.0], jnp.float32), 1.0 + 2.0 * a / R
        ch = ms.drawn_start(jnp.zeros(3, jnp.float32), d)
        return ch._replace(G=(a * a + (b * m) ** 2) * jnp.ones(2, jnp.float32), L=jnp.float32(a + b))

    for size in (1.0, 50.0):
        assert float(ms.widening(beam(size, 0.0, 1.0))) == pytest.approx(1.0, abs=1e-6)
        a, b, R = 2.0 * size, 3.0 * size, 0.5 * size
        want = math.sqrt(a * a + (b * (1 + 2 * a / R)) ** 2) / (a + b)
        assert float(ms.widening(beam(a, b, R))) == pytest.approx(want, rel=1e-5)
    assert np.isinf(float(ms.widening(beam(1.0, 1.0, 1.0)._replace(CA=jnp.full((3, 3), jnp.inf, jnp.float32)))))

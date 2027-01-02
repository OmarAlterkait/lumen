"""Position derivatives through ``lumen.simulate`` against an independent truth, one row per optics and per source.

Every source lies on the axis of concentric spheres (the sphere toy). A ray there stays in one plane, keeps
n r sin(angle) at every sphere and its s and p shares apart, so the light a photon leaves on the sensor is a
one-dimensional recurrence in float64 (``detected``), whatever the mirrors and the glass. A row passes only when its
error is small too: a derivative without a finite variance has a large error and would agree with anything.
Runs on the CPU target as on a GPU: GitHub runs the black sphere's points and segments there, the GPU host the file.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import toys
from test_cpu_target import needs_openmp
from toys import GLASS, N_WATER, A

import lumen
from lumen.format.sensorsets import SensorGroup
from lumen.recipe import Recipe
from lumen.tools.stats import z_limit

S, F32 = lumen.sources, jnp.float32
N, K = 1 << 14, 8  # photons, seeds
L_ABS, L_GLASS, N_GLASS = 2.0, 1e3, 1.5  # m, m: the toy's
BETA = 0.95
pytestmark = needs_openmp
OPTICS = {"black": dict(r=0.0), "mirror": dict(r=0.3), "glass": dict(r=0.0, glass=True)}
SHELLS = {  # other shells than the glass one: of the water's own index, a 10 um film
    "matched": dict(r=0.0, glass=True, shell_index=N_WATER),
    "film": dict(r=0.0, glass=True, shell_radii=(0.6, 0.60001)),
}


# ------------------------------------------------------------------------------------------------------- the truth
def detected(z, mu, r=0.0, glass=False, p_share=0.5):
    """Return the light a photon from (0, 0, z) at cosine ``mu`` to the axis leaves on the sphere of reflectivity r.

    A layer k between the radii R[k] and R[k + 1], impact parameter b_k = n z sin / n_k: ``up[k]`` is the light still
    to come from a photon arriving outwards at R[k + 1], ``down[k]`` inwards at R[k]; the recurrence is iterated.
    """
    z, mu = np.broadcast_arrays(np.asarray(z, float), np.asarray(mu, float))
    R = np.array([0.0, *GLASS, A]) if glass else np.array([0.0, A])
    n = np.array([N_WATER, N_GLASS, N_WATER]) if glass else np.array([N_WATER])
    mfp = np.array([L_ABS, L_GLASS, L_ABS]) if glass else np.array([L_ABS])
    m, k0 = len(n), np.clip(np.searchsorted(R, np.abs(z), side="right") - 1, 0, len(R) - 2)
    h = n[k0] * np.abs(z) * np.sqrt(1.0 - mu**2)  # the invariant
    b = [h / x for x in n]
    half = lambda x, k: np.sqrt(np.maximum(x**2 - b[k] ** 2, 0.0))  # noqa: E731 -- the half chord at the radius x

    def trans(i, s):  # the transmitted share at R[i] between layers i - 1 and i, either way
        c1, c2 = (np.sqrt(np.maximum(1.0 - (h / (n[k] * R[i])) ** 2, 0.0)) for k in (i - 1, i))
        x, y = (n[i - 1] * c1, n[i] * c2) if s else (n[i] * c1, n[i - 1] * c2)
        return np.where((c1 > 0) & (c2 > 0), 4.0 * x * y / np.maximum(x + y, 1e-300) ** 2, 0.0)

    def one(s):
        up, down = [np.zeros_like(h) for _ in n], [np.zeros_like(h) for _ in n]
        T = [None, *(trans(i, s) for i in range(1, m))]

        def out(k, x):  # outwards from the radius x in layer k
            return np.exp(-(half(R[k + 1], k) - half(x, k)) / mfp[k]) * up[k]

        def inw(k, x):  # inwards from x: past the closest approach and out, or to the inner sphere
            turn = np.exp(-(half(x, k) + half(R[k + 1], k)) / mfp[k]) * up[k]
            return np.where(b[k] >= R[k], turn, np.exp(-(half(x, k) - half(R[k], k)) / mfp[k]) * down[k])

        for _ in range(200):
            for k in range(m):
                far = inw(k, R[k + 1])
                up[k] = 1.0 - r + r * far if k == m - 1 else T[k + 1] * out(k + 1, R[k + 1]) + (1.0 - T[k + 1]) * far
                if k:
                    down[k] = T[k] * inw(k - 1, R[k]) + (1.0 - T[k]) * out(k, R[k])
        w = np.zeros_like(h)
        for k in range(m):
            w = np.where(k0 == k, np.where(z * mu >= 0.0, out(k, np.abs(z)), inw(k, np.abs(z))), w)
        return w

    return p_share * one(False) + (1.0 - p_share) * one(True)


GX, GW = np.polynomial.legendre.leggauss(4000)


def isotropic(z, **kw):
    """The light of an isotropic photon at each height of ``z``."""
    return np.array([0.5 * np.sum(GW * detected(x, GX, **kw)) for x in np.atleast_1d(z)])


def along(f, a, b, n=60):
    """int_a^b f(z) dz, split where the axis crosses the glass."""
    x, w = np.polynomial.legendre.leggauss(n)
    cuts = [a, *(c for c in GLASS if a < c < b), b]
    return sum(0.5 * (q - p) * np.sum(w * f(0.5 * (q - p) * (x + 1) + p)) for p, q in zip(cuts, cuts[1:], strict=False))


# ----------------------------------------------------------------------------------------------------- the sources
YIELD = 1000.0  # photons / MeV
SCINT = """<property name="SCINTILLATIONYIELD" ref="Y"/><property name="SCINTILLATIONYIELD1" ref="Y1"/>
<property name="SCINTILLATIONCOMPONENT1" ref="C1"/><property name="SCINTILLATIONTIMECONSTANT1" ref="T1"/>"""
TABLES = """<matrix name="Y" coldim="1" values="1000/MeV"/><matrix name="Y1" coldim="1" values="1"/>
<matrix name="C1" coldim="2" values="2*eV 1 4*eV 1"/><matrix name="T1" coldim="1" values="6*ns"/>"""
START, END = -0.2, 0.75  # m: a track along the axis, through the glass shell where there is one


def _cone(a, b, **kw):  # per emitted photon: every photon p-polarised at the cone's cosine
    return along(lambda z: detected(z, 1.0 / (BETA * N_WATER), p_share=1.0, **kw), a, b) / (b - a)


def _line(a, b, **kw):
    return along(lambda z: isotropic(z, **kw), a, b) / (b - a)


def _axis(z):
    return jnp.stack([F32(0.0), F32(0.0), jnp.asarray(z, F32)])


def _steps(x, n=5):
    z = jnp.linspace(START, END, n + 1) + x
    p = jnp.stack([jnp.zeros(n + 1), jnp.zeros(n + 1), z], 1)
    return dict(start=p[:-1], end=p[1:], t_start=np.arange(n) * 1.0, t_end=np.arange(n) + 1.0)


def _point(p, x):
    return S.Point(_axis(0.3 + x), lam=400.0, n_photons=1.0)


def _cherenkov_segment(p, x):
    return S.CherenkovSegment("Liquid", start=_axis(START + x), length=END - START, beta=BETA)


def _cherenkov_steps(p, x):
    b = np.full(5, BETA)
    return S.CherenkovSteps("Liquid", **_steps(x), beta_start=b, beta_end=b, charge=-np.ones(5))


def _scintillation_point(p, x):
    return S.ScintillationPoint.of(p, "Liquid", position=_axis(0.3 + x), energy=1.0 / YIELD)


def _scintillation_segment(p, x):
    a, b = _axis(START + x), _axis(END + x)
    return S.ScintillationSegment.of(p, "Liquid", start=a, end=b, t_start=0.0, t_end=1.0, energy=1.0 / YIELD)


def _scintillation_steps(p, x):
    return S.ScintillationSteps.of(p, "Liquid", **_steps(x), edep=np.full(5, 0.2 / YIELD))


def _at_point(x, **kw):
    return isotropic(0.3 + x, **kw)[0]


def _on_line(x, **kw):
    return _line(START + x, END + x, **kw)


def _on_cones(x, **kw):
    return _cone(START + x, END + x, **kw)


SOURCES = {  # name: (the source moved by x along the axis, its light per photon with x)
    "point": (_point, _at_point),
    "cherenkov segment": (_cherenkov_segment, _on_cones),
    "cherenkov steps": (_cherenkov_steps, _on_cones),
    "scintillation point": (_scintillation_point, _at_point),
    "scintillation segment": (_scintillation_segment, _on_line),
    "scintillation steps": (_scintillation_steps, _on_line),
}


@pytest.fixture(scope="module")
def ball(tmp_path_factory):
    """Return ball(name): the toy of ``OPTICS`` (or "box": a black box above the centre, the only sensor), loaded."""
    root, made = tmp_path_factory.mktemp("matrix"), {}

    def get(name):
        if name not in made:
            box = name == "box"
            kw = (
                dict(r=0.0, absorption=1e3, occluder=("box", BOX, BOX_Z))
                if box
                else dict((OPTICS | SHELLS)[name], absorption=L_ABS)
            )
            gdml, rec = toys.sphere(**kw)
            rindex = '<property name="RINDEX" ref="Liquid_RINDEX"/>'
            gdml = gdml.replace("</define>", TABLES + "</define>").replace(rindex, rindex + SCINT)
            if box:
                rec = Recipe("box", "WorldLV", groups=(SensorGroup("box", rule="any_entry", lv="OccLV",
                                                                   settings={"entry_efficiency": 1.0}),))  # fmt: skip
            src = root / f"{name}.gdml"
            src.write_text(gdml)
            made[name] = lumen.load(lumen.convert(src, root / f"{name}.lumen", recipe=rec))
        return made[name]

    return get


def light(det, make, x, seed, n=N, **kw):
    return lumen.simulate(det, make(det.params(), x), samples=n, seed=seed, **kw).arrivals.sum()


def _check(det, make, truth, per_photon, n=N, tol=0.1):
    """The value and the slope at x = 0 are the truth's within their errors, and the slope's error is below ``tol``."""
    va = [jax.jvp(lambda x, s=s: light(det, make, x, s, n), (F32(0.0),), (F32(1.0),)) for s in range(K)]
    v, a = np.asarray(va, np.float64).T / per_photon
    h = 1e-4
    want = (truth(0.0), (truth(h) - truth(-h)) / (2 * h))
    for x, w in zip((v, a), want, strict=True):
        e = x.std(ddof=1) / math.sqrt(K)
        assert abs(x.mean() - w) < z_limit(df=K - 1) * e + 1e-3 * abs(w), (x.mean(), e, w)
    assert a.std(ddof=1) / math.sqrt(K) < tol, (a.mean(), a.std(ddof=1) / math.sqrt(K), want[1])


def _photons(det, make):
    """The photons of the source at x = 0 (its weights' sum: every photon of a cone on a flat index weighs the same)."""
    return float(jnp.sum(make(det.params(), F32(0.0)).emit(det.params(), jax.random.PRNGKey(0), 1 << 10).w))


slow = pytest.mark.slow
MATRIX = [
    *(("black", s) for s in SOURCES),
    ("mirror", "point"),
    ("glass", "point"),
    pytest.param("glass", "scintillation steps", marks=slow),
    pytest.param("mirror", "cherenkov steps", marks=slow),
    pytest.param("glass", "cherenkov steps", marks=slow),
    pytest.param("glass", "cherenkov segment", marks=slow),
]


@pytest.mark.parametrize(("optics", "source"), MATRIX)
def test_a_position_derivative_is_the_closed_form_s(ball, optics, source):
    make, truth = SOURCES[source]
    det = ball(optics)
    _check(det, make, lambda x: truth(x, **OPTICS[optics]), _photons(det, make))


def _track(p, x, end, n=1):
    """A charge on the axis from START to ``end`` at the speed BETA + x, in n steps (1: a segment)."""
    if n == 1:
        return S.CherenkovSegment("Liquid", start=_axis(START), length=end - START, beta=BETA + x)
    z = jnp.linspace(START, end, n + 1)
    q, b = jnp.stack([0.0 * z, 0.0 * z, z], 1), jnp.full(n, BETA + x)
    return S.CherenkovSteps("Liquid", start=q[:-1], end=q[1:], t_start=np.zeros(n), t_end=np.ones(n), beta_start=b,
                            beta_end=b, charge=-np.ones(n))  # fmt: skip


@slow
@pytest.mark.parametrize(("end", "n"), [(0.62, 1), (0.62, 4), (GLASS[0], 1)], ids=["in the glass", "steps", "on it"])
def test_a_speed_s_derivative_through_glass_is_the_closed_form_s(ball, end, n):
    """The cone's angle turns with the speed, so its rows on the glass's faces must refract there: read as photons that
    know no face, one float32 rounding past it, they crossed it straight (d/dbeta -26 % for the track that ends in the
    glass). A track that ends on the face within float32, too."""

    def truth(x):
        b = (BETA + x) * N_WATER
        light = along(lambda z: detected(z, 1.0 / b, p_share=1.0, glass=True), START, end) / (end - START)
        return light * (1.0 - 1.0 / b**2) / (1.0 - 1.0 / (BETA * N_WATER) ** 2)

    det = ball("glass")
    make = lambda p, x: _track(p, x, end, n)  # noqa: E731
    _check(det, make, truth, _photons(det, make))


def _against_difference(det, make, h, n, tol):
    """The slope at 0 is the held-reference difference of value runs at the same seeds, both within ``tol`` of it."""
    ref = make(det.params(), F32(0.0)).parameters(det.params())
    f = lambda x, s, **kw: light(det, make, x, s, n, **kw)  # noqa: E731
    ad = np.array([float(jax.jvp(lambda x, s=s: f(x, s), (F32(0.0),), (F32(1.0),))[1]) for s in range(K)])
    fd = [float(f(F32(h), s, reference=ref) - f(F32(-h), s, reference=ref)) / (2 * h) for s in range(K)]
    e = math.hypot(np.std(ad, ddof=1), np.std(fd, ddof=1)) / math.sqrt(K)
    assert abs(ad.mean() - np.mean(fd)) < z_limit(df=K - 1) * e, (ad.mean(), np.mean(fd), e)
    assert e < tol * abs(np.mean(fd)), (ad.mean(), np.mean(fd), e)


@slow
def test_a_direction_s_derivative_through_glass_is_the_same_seed_difference(ball):
    """A track off the axis that crosses the glass, turned."""

    def make(p, x):
        d = jnp.stack([jnp.sin(0.2 + x), F32(0.0), jnp.cos(0.2 + x)])
        return S.CherenkovSegment("Liquid", start=(0.1, 0.0, -0.2), direction=d, length=0.8, beta=BETA)

    _against_difference(ball("glass"), make, 1e-3, 4 * N, 0.4)


def _crossing(p, x, what):
    """A track off the axis from the shell's inside out through both its faces, or ("chord") through the whole ball:
    moved along x, turned about its start ("turn"), or its speed or energy changed by x."""
    a = (0.0 if "chord" in what else 0.2) + (x if "turn" in what else 0.0)
    d = jnp.stack([jnp.sin(a), F32(0.0), jnp.cos(a)])
    at = lambda q, z: jnp.stack([q + (x if what in ("x", "chord x") else 0.0), F32(0.0), F32(z)])  # noqa: E731
    if "chord" in what:
        return S.CherenkovSegment("Liquid", start=at(0.3, -0.8), direction=d, length=1.6, beta=BETA)
    if what == "energy":
        t, dedx = [20, 30, 40, 60, 100, 200, 300], [4.817, 3.738, 3.192, 2.654, 2.256, 2.015, 1.981]
        tab = S.RangeTable.of(t, dedx, 1.0, 105.6583755)
        return S.StoppingTrack("Liquid", tab, tab.threshold(N_WATER), start=at(0.1, 0.1), direction=d,
                               energy=200.0 * (1.0 + x), charge=-1.0)  # fmt: skip
    if what == "slowing":
        s = at(0.1, -0.2)
        b0, b1 = jnp.full(1, BETA), jnp.full(1, 0.82) + x
        return S.CherenkovSteps("Liquid", start=s[None], end=(s + d)[None], t_start=np.zeros(1), t_end=np.ones(1),
                                beta_start=b0, beta_end=b1, charge=-np.ones(1))  # fmt: skip
    beta = BETA * (1.0 + x) if what == "speed" else BETA
    return S.CherenkovSegment("Liquid", start=at(0.1, -0.2), direction=d, length=1.0, beta=beta)


@pytest.mark.parametrize(
    ("optics", "what", "n"),
    [
        ("matched", "chord x", 16 * N),
        ("glass", "slowing", 2 * N),
        ("film", "speed", 2 * N),
        pytest.param("matched", "chord turn", 16 * N, marks=slow),
        pytest.param("glass", "x", 256 * N, marks=slow),
        pytest.param("glass", "energy", 32 * N, marks=slow),
    ],
)
def test_a_track_across_two_faces_is_the_same_seed_difference(ball, optics, what, n):
    """Two crossings that move differently stretch the places between them (``emission.Rows.stretch``): counted twice,
    the track through the ball had the wrong sign, the others were 5 to 15 % off. Through the film the
    azimuth's width was rounding, and a third of the rows in it kept no derivative (d/dbeta 8 % low)."""
    _against_difference(ball(optics), lambda p, x: _crossing(p, x, what), 1e-3, n, 0.05)


@slow
def test_a_scintillation_joint_on_an_index_step_is_the_same_seed_difference(tmp_path):
    """Steps with a joint on a refracting plane, as Geant4's end on every volume boundary, moved through it: the joint's
    rows start on the face and refract there (read as photons that know no face: d/dz +47 %)."""
    gdml, rec = toys.cell(1.0, index=1.6, below=1.33)
    rindex = '<property name="RINDEX" ref="Liq_RINDEX"/>'
    gdml = gdml.replace("</define>", TABLES + "</define>").replace(rindex, rindex + SCINT)
    (tmp_path / "cell.gdml").write_text(gdml)
    det = lumen.load(lumen.convert(tmp_path / "cell.gdml", tmp_path / "cell.lumen", recipe=rec))
    z = jnp.asarray([0.0, 0.25, 0.375], F32)

    def make(p, x):
        q = jnp.stack([jnp.full(3, 0.05), jnp.full(3, 0.03), z + x], 1)
        return S.ScintillationSteps.of(p, "Liq", start=q[:-1], end=q[1:], t_start=np.zeros(2), t_end=np.ones(2),
                                       edep=jnp.diff(z) / 0.375)  # fmt: skip

    _against_difference(det, make, 5e-3, 16 * N, 0.06)


def test_a_point_under_a_sensor_has_no_light_to_gain_along_it(tmp_path):
    """A point 50 um under a flush sensor, moved along it: the light is the sensor's half of it, its slope -3e-4 per m.
    Of the photons, 3e-4 run in the face to sqrt(eps), where the crossing's distance has no slope
    (``surface_id.in_face``): held there all the same, each gave 1e6 to 1e7 per m (a slope of 1800 +- 130)."""
    gdml, rec = toys.cell(1.0)
    (tmp_path / "cell.gdml").write_text(gdml)
    det = lumen.load(lumen.convert(tmp_path / "cell.gdml", tmp_path / "cell.lumen", recipe=rec))
    _check(det, lambda p, x: S.Point(jnp.stack([0.1 + x, F32(0.03), F32(0.5 - 50e-6)]), lam=400.0, n_photons=1.0),
           lambda x: _solid_angle(0.1 + x, 0.03, 50e-6), 1.0, n=16 * N, tol=0.2)  # fmt: skip


def _solid_angle(x, y, h):
    """The share of a full sphere the cell's sensor (|x|, |y| < 0.25) fills from a height h under it."""
    a = [(sx * 0.25 - x, sy * 0.25 - y, sx * sy) for sx in (1, -1) for sy in (1, -1)]
    return sum(s * math.atan(p * q / (h * math.sqrt(p * p + q * q + h * h))) for p, q, s in a) / (4.0 * math.pi)


BOX, BOX_Z = 0.1, 0.5  # m: the box's half side and its centre's height


def test_a_rim_s_term_is_in_the_derivative(ball):
    """A point below a small box that alone counts: the light is the solid angle of its lower face, and the derivative
    all the face's rim, which a sliding path crosses."""
    a = 2 * BOX

    def truth(x):
        d = BOX_Z - BOX - (0.1 + x)
        return 4.0 * math.asin(a * a / (a * a + 4.0 * d * d)) / (4.0 * math.pi)

    _check(ball("box"), lambda p, x: S.Point(_axis(0.1 + x), lam=400.0, n_photons=1.0), truth, 1.0, n=4 * N, tol=0.02)


def _slope(det, name, n=1 << 12, **kw):
    f = lambda x: light(det, SOURCES[name][0], x, 1, n, **kw)  # noqa: E731
    return f, lambda x: jax.jvp(f, (x,), (F32(1.0),))[1]


def test_reverse_mode_jit_and_vmap_give_the_forward_derivative(ball):
    """The same photons by ``jax.grad`` of a step list, and by ``jax.jit`` and ``jax.vmap`` of a point's jvp."""
    det, x0 = ball("black"), F32(0.0)
    f, g = _slope(det, "cherenkov steps")
    assert float(jax.grad(f)(x0)) == pytest.approx(float(g(x0)), rel=2e-3)
    _, g = _slope(det, "point")
    want = float(g(x0))
    assert float(jax.jit(g)(x0)) == pytest.approx(want, rel=1e-4)
    assert float(jax.vmap(g)(jnp.zeros(2, F32))[1]) == pytest.approx(want, rel=1e-4)


def test_a_dark_track_on_the_axis_has_a_zero_gradient(ball):
    """Below threshold every photon goes along the track, and on a sphere's axis meets it at its pole, at normal
    incidence, with a beam of no width: a masked branch's inf times a cotangent of 0 was NaN there."""
    make = lambda p, x: S.CherenkovSegment("Liquid", start=x, length=0.3, beta=0.6)  # noqa: E731
    slope = jax.grad(lambda x: light(ball("black"), make, x, 1, 256))(jnp.zeros(3, F32))
    assert np.array_equal(slope, np.zeros(3))


@pytest.mark.parametrize("name", ["cherenkov steps", "scintillation steps"])
def test_launches_of_an_odd_size_give_the_same_derivative(ball, name):
    """A cone's two photons at common random numbers are one estimate: no launch splits them."""
    det, x0 = ball("black"), F32(0.0)
    want = float(_slope(det, name)[1](x0))
    assert float(_slope(det, name, chunk=1001)[1](x0)) == pytest.approx(want, rel=2e-3)

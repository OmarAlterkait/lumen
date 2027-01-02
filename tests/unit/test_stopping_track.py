"""lumen.sources.StoppingTrack: its table, its light and its first chain's columns, in float64 against differences and
quadrature."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.sources import RangeTable, StoppingTrack
from lumen.sources import cherenkov as ch

# PDG 2024 muons in liquid water: T (MeV), total dE/dx (MeV cm2/g), CSDA range (g/cm2)
PDG = np.array([[20, 4.817, 2.392], [30, 3.738, 4.782], [40, 3.192, 7.696], [50, 2.867, 11.01], [60, 2.654, 14.65],
                [80, 2.398, 22.61], [100, 2.256, 31.24], [140, 2.104, 49.68], [200, 2.015, 78.94], [300, 1.981, 129.1],
                [400, 1.988, 179.6], [600, 2.025, 279.3], [800, 2.064, 377.1], [1000, 2.099, 473.2],
                [1400, 2.156, 661.1], [2000, 2.218, 935.3]])  # fmt: skip
INDEX = (np.array([1.6, 3.0, 4.5, 6.0]), np.array([1.33, 1.34, 1.36, 1.40]))


@pytest.fixture(scope="module")
def table():
    return RangeTable.of(PDG[:, 0], PDG[:, 1], density=1.0, mass=105.6583755)


def test_the_range_is_the_table_s_own_csda_range(table):
    r = np.array([float(table.range(jnp.float32(t))) for t in PDG[:, 0]]) * 100.0
    np.testing.assert_allclose(r + PDG[0, 2], PDG[:, 2], rtol=2e-3)


def test_a_table_built_again_is_the_same_table(table):
    """A source's table is static in its compiled emission: compared by identity, a table built inside a fit's function
    compiled it again in every call."""
    from lumen.format.calibrations import Table
    from lumen.sources._base import _EMIT

    again = RangeTable.of(PDG[:, 0], PDG[:, 1], density=1.0, mass=105.6583755)
    assert again is not table and again == table and hash(again) == hash(table)
    assert table != RangeTable.of(PDG[:, 0], PDG[:, 1], density=1.0, mass=139.57) != "a table"
    assert table != RangeTable.of(PDG[:, 0], PDG[:, 1] * 1.001, density=1.0, mass=105.6583755)

    def emit(tab, seed):
        src = StoppingTrack("W", tab, tab.threshold(1.40), energy=600.0)
        return src.emit({"materials/W/RINDEX": Table(*INDEX)}, jax.random.PRNGKey(seed), 64)

    emit(table, 0)
    size = _EMIT._cache_size()
    emit(again, 1)
    assert _EMIT._cache_size() == size


def test_table_derivatives_against_differences(table):
    with jax.experimental.enable_x64():
        x = jnp.linspace(0.05, 9.0, 60, dtype=jnp.float64)
        for f in (table.energy, table.stopping, table.time):
            g, q = jax.vmap(jax.grad(f))(x), (f(x + 1e-5) - f(x - 1e-5)) / 2e-5
            assert float(jnp.max(jnp.abs(g - q)) / jnp.max(jnp.abs(q))) < 1e-3


def _values(e, table):
    v = {"start": jnp.zeros(3), "direction": jnp.array([0.0, 0.6, 0.8]), "energy": e, "charge": jnp.asarray(-1.0),
         "time": jnp.asarray(0.0)}  # fmt: skip
    src = StoppingTrack("W", table, table.threshold(1.40), energy=600.0)
    return src, v


def test_light_and_its_energy_derivative(table):
    from lumen.format.calibrations import Table

    with jax.experimental.enable_x64():
        idx = Table(jnp.asarray(INDEX[0]), jnp.asarray(INDEX[1]))
        n, key = 100_000, jax.random.key_data(jax.random.PRNGKey(3))

        def rows(e):
            src, v = _values(e, table)
            v0 = dict(v, energy=jnp.asarray(600.0))
            k = src.reads()[0]
            ph = src.draw(v | {k: idx}, v0 | {k: idx}, key, n, 0, jnp.asarray(float(n)))
            return jnp.concatenate([ph.x.ravel(), ph.d.ravel(), ph.w / 2.0, ph.t])

        e0 = jnp.asarray(600.0)
        out, ad = jax.jvp(rows, (e0,), (jnp.ones(()),))
        fd = (rows(e0 + 1e-3) - rows(e0 - 1e-3)) / 2e-3
        assert float(jnp.max(jnp.abs(ad - fd))) < 1e-4 * float(jnp.max(jnp.abs(fd)))
        w = np.asarray(out[6 * n : 7 * n]) * 2.0
        src, _ = _values(e0, table)
        r1, length = (float(a) for a in src._track(e0))
        f, e = np.linspace(0, 1, 2001), np.linspace(1.6, 6.0, 2001)
        b = np.asarray(table.beta(table.energy(r1 + (1.0 - jnp.asarray(f)) * length)))
        s = np.maximum(1.0 - 1.0 / (b[:, None] * np.interp(e, *INDEX)) ** 2, 0.0)
        want = 2.0 * np.pi / 137.035999 / 1.239841984e-6 * length * np.trapezoid(np.trapezoid(s, e, axis=1), f)
        assert abs(w.sum() - want) < 4.0 * w.std() * np.sqrt(n) + 1e-3 * want


def test_the_chain_s_columns_are_the_direction_s_derivatives(table):
    with jax.experimental.enable_x64():
        src, _ = _values(600.0, table)
        r1, length = src._track(jnp.asarray(600.0))
        axis, n = jnp.array([0.0, 0.6, 0.8]), 1.34
        u, w = ch.frames.basis(axis)

        def beta(f):
            return table.beta(table.energy(r1 + (1.0 - f) * length))

        def direction(y):
            c = 1.0 / (beta(y[0]) * n)
            return c * axis + jnp.sqrt(1.0 - c * c) * (jnp.cos(y[1]) * u + jnp.sin(y[1]) * w)

        y = jnp.array([0.37, 1.1])
        index = (jnp.array([1.0, 6.0]), jnp.array([n, n]))
        one = (jnp.zeros(1, int), y[None, 0], direction(y)[None], jnp.array([400.0]))
        c = src._chain(index, axis[None], length, lambda f, _: beta(f), *one)
        j, h = jax.jacfwd(direction)(y), jax.jacfwd(jax.jacfwd(direction))(y)
        np.testing.assert_allclose(c.df[0], j[:, 0], rtol=1e-6)
        np.testing.assert_allclose(c.dff[0], h[:, 0, 0], rtol=1e-3)
        np.testing.assert_allclose(c.dfp[0], h[:, 0, 1], rtol=1e-6, atol=1e-9)


def _draw(table, direction, e=600.0, n=4096):
    from lumen.format.calibrations import Table

    src, v = _values(jnp.asarray(e), table)
    v = v | {"direction": jnp.asarray(direction), src.reads()[0]: Table(jnp.asarray(INDEX[0]), jnp.asarray(INDEX[1]))}
    key = jax.random.key_data(jax.random.PRNGKey(3))
    return src, v, src.draw(v, v, key, n, 0, jnp.asarray(float(n)))


BENT = np.array([[0.0, 0.6, 0.8], [0.0, 0.8, 0.6], [0.6, 0.0, 0.8]])


def test_a_track_of_equal_pieces_is_the_straight_track(table):
    """N pieces along one direction: the straight track's photons (its joints are no jump of anything)."""
    with jax.experimental.enable_x64():
        one, many = (_draw(table, d)[2] for d in (BENT[0], np.tile(BENT[0], (8, 1))))
        for f in ("x", "d", "t", "lam", "w"):
            np.testing.assert_allclose(getattr(many, f), getattr(one, f), rtol=1e-12, atol=1e-12)


def test_a_bent_track_s_photons_lie_on_its_pieces_with_the_straight_track_s_cone(table):
    """Each photon starts on its piece, at the straight track's time, wavelength, weight and angle to the axis there."""
    with jax.experimental.enable_x64():
        src, v, p = _draw(table, BENT)
        s = _draw(table, BENT[0])[2]
        for f in ("t", "lam", "w"):
            np.testing.assert_allclose(getattr(p, f), getattr(s, f), rtol=1e-12)
        length = float(src._track(v["energy"])[1])
        at = np.asarray(s.x) @ BENT[0]  # the distance along the track
        i = np.minimum((at / (length / 3)).astype(int), 2)
        nodes = np.r_[np.zeros((1, 3)), np.cumsum(BENT * length / 3, 0)]
        np.testing.assert_allclose(p.x, nodes[i] + (at - i * length / 3)[:, None] * BENT[i], atol=1e-12)
        np.testing.assert_allclose(np.sum(p.d * BENT[i], 1), np.asarray(s.d) @ BENT[0], atol=1e-12)
        a, b, lit = src.emission_segments(v)
        assert np.all(lit) and np.array_equal(a[1:], b[:-1])  # one joint, bitwise (``emission.cone_boundary``)
        np.testing.assert_allclose(np.r_[a, b[-1:]], nodes, atol=1e-6)


def test_a_track_whose_last_pieces_are_dark_keeps_its_boundary_rows(table):
    """A track followed below its threshold: its dark pieces have no light and no density, and the lit ones' faces keep
    their boundary rows (a density 0 / 0 there took every row away: the derivative lost its boundary terms)."""
    from test_sources import no_crossing

    from lumen.format.calibrations import Table
    from lumen.rules.choices import CONE_BOUNDARY_SHARE

    m, n, end = 32, 1 << 12, float(table.t[0])
    r0, r1, r2 = (float(table.range(jnp.float32(t))) for t in (200.0, table.threshold(1.40), end))
    assert r1 - r2 > (r0 - r2) / m  # a piece wholly below threshold
    src = StoppingTrack("W", table, end, direction=np.tile(BENT[0], (m, 1)), energy=200.0)
    p = {"materials/W/RINDEX": Table(*INDEX)}
    met = np.isin(np.arange(m), [2, m - 1])  # a face across a lit piece and one across the last, dark one
    cr = no_crossing(m) | dict(s=jnp.full((m, 1), 0.5 * (r0 - r2) / m), count=jnp.asarray(met.astype(np.int32)))
    cr |= dict(n=jnp.tile(BENT[0], (m, 1, 1)).astype(jnp.float32), vb=jnp.asarray(met - 1)[:, None],
               va=jnp.asarray(2 * met - 1)[:, None], v1=jnp.asarray(met.astype(np.int32)))  # fmt: skip
    e = src.emitter(p, jax.random.PRNGKey(0), n, crossings=cr)(0, n)
    assert abs(np.asarray(e.edge.on).mean() - CONE_BOUNDARY_SHARE) < 0.05 and np.all(np.isfinite(np.asarray(e.w)))


def test_a_track_below_threshold_all_along_has_no_light_and_no_derivative(table):
    """In a gas no speed of the table emits: every photon has a place, no weight and a derivative of 0."""
    from test_sources import no_crossing

    from lumen.format.calibrations import Table

    p = {"materials/W/RINDEX": Table(INDEX[0], np.full(4, 1.0003))}

    def total(energy, crossings=None):
        src = StoppingTrack("W", table, table.threshold(1.40), energy=energy)
        q = src.emitter(p, jax.random.PRNGKey(0), 64, **({} if crossings is None else dict(crossings=crossings)))(0, 64)
        return jnp.sum(q.w * (1.0 + q.t)) + 0.0 * jnp.sum(q.x), q

    q = total(jnp.float32(200.0))[1]
    assert np.all(np.isfinite(np.asarray(q.x))) and np.all(np.asarray(q.w) == 0.0)
    for how in (jax.grad, jax.jacfwd):
        assert float(how(total, has_aux=True)(jnp.float32(200.0), no_crossing(1))[0]) == 0.0


def test_a_photon_next_to_the_threshold_starts_its_chain_in_its_beam_s_size():
    """There the cone turns as 1 / sin theta and its second derivative grows as 1 / sin^3 (a photon of a muon in
    Super-K: 3e9, whose products left float32 and made the whole gradient NaN): the chain starts regauged."""
    from types import SimpleNamespace

    from lumen.record import ChainStart
    from lumen.transport import state

    row = ChainStart(axis=jnp.asarray([0.6, 0.0, 0.8]), hf=jnp.float32(-5.1e6), tf=jnp.float32(4.0),
                     df=jnp.asarray([-1216.0, -858.6, 913.4]), dff=jnp.asarray([-3.08e9, -2.17e9, 2.31e9]),
                     dfp=jnp.asarray([858.6, -1216.0, 10.0]))  # fmt: skip
    d = jnp.asarray([0.6004810, 0.00033947, 0.7996390])
    ch = state._chain(SimpleNamespace(chain=row), jnp.zeros(3), d)
    assert all(float(jnp.abs(a).max()) < 1.0 + 1e-5 for a in (ch.A, ch.B))
    assert float(jnp.abs(ch.CB).max()) < 1e5 and float(jnp.abs(ch.h).max()) < 1e5


@pytest.mark.parametrize("key", [False, True], ids=["field", "key"])
def test_a_traced_energy_outside_the_table_is_counted(table, key):
    """As ``simulate`` counts every value it cannot refuse (``health.invalid``), the energy given by the field or by its
    parameter: a fit's step below the track's end gave NaN light and a count of 0."""
    from lumen.build import values
    from lumen.format.calibrations import Table
    from lumen.params import Params

    end, base = table.threshold(1.40), Params({"materials/W/RINDEX": Table(*INDEX)}, {}, {})
    at = StoppingTrack("W", table, end, energy=600.0)

    def invalid(e):
        src = at if key else StoppingTrack("W", table, end, energy=e)
        return values.check(None, src.parameters(base).set("source/energy", e) if key else base, src)[2]

    got = jax.jit(jax.vmap(invalid))(jnp.asarray([0.5 * end, end, 600.0, 2000.0, 2001.0], jnp.float32))
    assert np.asarray(got).tolist() == [1, 1, 0, 0, 1]


def test_an_energy_outside_the_table_is_refused(table):
    """At or below the track's end, or past the table's last energy: refused; traced, its light is NaN."""
    end = table.threshold(1.40)
    for e in (0.5 * end, end, 2001.0):
        with pytest.raises(ValueError, match="outside"):
            StoppingTrack("W", table, end, energy=e).check({"materials/W/RINDEX": INDEX[1]})
        assert np.all(np.isnan(_draw(table, BENT[0], e, n=16)[2].w))
    with pytest.raises(ValueError, match="end .* is outside the table"):
        StoppingTrack("W", table, 5.0, energy=600.0).check({"materials/W/RINDEX": INDEX[1]})
    assert np.all(np.isfinite(_draw(table, BENT[0], 2000.0, n=16)[2].w))

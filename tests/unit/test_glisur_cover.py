"""GLISUR with r a parameter (``facets.covered("glisur")``): facets drawn with the shell as its cover, so the
r-derivative of a path's weight is bounded and its expectation is the derivative of Geant4's own draw.

Drawn from the GLISUR ball alone the score has tail index 3/2 (infinite variance; gradfam_p3.md §3).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import grid_uniforms

from lumen._core import frames
from lumen.rules.choices import DEFENSIVE_SHARE
from lumen.surfaces import facets
from lumen.tools import stats

R0, N = 0.5, 1 << 16
UP = jnp.array([0.0, 0.0, 1.0], jnp.float32)
F32 = jnp.float32


def _paths(theta):
    wi = jnp.array([math.sin(theta), 0.0, -math.cos(theta)], jnp.float32)
    lobe = facets.FACET_LOBES["glisur+cover"]

    def one(u):
        def w(r):
            def visit(c, w0, w1, dr):  # the path's live density at r and the density drawn from at R0, by facet
                lp, lq = c
                lp = lp + lobe.facet_logpdf({"sigma_alpha": r}, w0, UP, w1, dr)
                return lp, lq + lobe.facet_proposal_logpdf({"sigma_alpha": jnp.float32(R0)}, w0, UP, w1, dr)

            z = jnp.float32(0.0)
            (lp, lq), _, wo, k = lobe.path({"sigma_alpha": jnp.float32(R0)}, wi, UP, u, visit, (z, z))
            wo = jax.lax.stop_gradient(wo)
            on = lq > 0.5 * facets.LOG_TINY
            return jnp.where(on, jnp.exp(lp - jnp.where(on, lq, 0.0)), 0.0) * (wo[2] >= 0.0), wo, k

        (v, d, k), (t, _, _) = jax.jvp(w, (jnp.float32(R0),), (jnp.float32(1.0),))
        return v, t, d, k

    return jax.jit(jax.vmap(one))(grid_uniforms(3, N))


@pytest.mark.parametrize("theta", [0.0, 1.3])  # h = cos(theta) above r, and below it (the V . M cut bites)
def test_the_weight_is_unbiased_and_its_derivative_bounded(theta):
    v, t, _, k = (np.asarray(x, np.float64) for x in _paths(theta))
    assert np.all(v > 0.0), "a drawn facet is on its support: a test on its rounded directions dropped some"
    # E_q[p / q] = 1; with no spread (one facet, uncut) p / q is 1 to its float32 rounding (8 ulps: a few operations)
    assert abs(v.mean() - 1.0) < stats.z_limit() * v.std() / math.sqrt(N) + 8 * np.finfo(np.float32).eps
    if theta == 0.0:  # one facet, uncut ball: |d p / dr| / q <= (A / V) / e = (3 / r) / e
        assert np.all(k == 1) and np.abs(t).max() <= 3.0 / R0 / DEFENSIVE_SHARE * (1 + 1e-3)


def test_the_derivative_is_geant4s():
    """d/dr E[d_z] from the weights against Geant4's draw at r0 +- h with common uniforms (grazing incidence)."""
    _, t, d, _ = _paths(1.3)
    ad = np.asarray(t, np.float64) * np.asarray(d[:, 2], np.float64)
    wi = jnp.array([math.sin(1.3), 0.0, -math.cos(1.3)], jnp.float32)

    def analog(r):
        def one(u):
            wo = facets.FACET_LOBES["glisur"].path({"sigma_alpha": r}, wi, UP, u, lambda c, w0, w1, dr: c, ())[2]
            return wo[2] * (wo[2] >= 0.0)

        return np.asarray(jax.jit(jax.vmap(one))(grid_uniforms(4, 4 * N)), np.float64)

    fd = [(analog(jnp.float32(R0 + h)) - analog(jnp.float32(R0 - h))) / (2 * h) for h in (0.02, 0.01)]
    rich = (4 * fd[1] - fd[0]) / 3
    err = math.hypot(ad.std() / math.sqrt(N), rich.std() / math.sqrt(len(rich)))
    assert abs(ad.mean() - rich.mean()) < stats.z_limit() * err, (ad.mean(), rich.mean(), err)


# ------------------------------------------------------------------------------------------------ the drawn facet
# A drawn facet carries the variables its support is decided on (``lumen.surfaces.facets.Drawn``).
#
# GLISUR's q^2 = r^2 - sin^2(alpha) rounds to <= 0 in float32 at the ball's tangent cone, and a reflection's facet
# rebuilt as unit(w1 - w0) from two float32 directions fails the facing test near the cut's apex: both dropped drawn
# events. The draw returns q^2 = r^2 ((1 - rad^2) + (rad d . m)^2) and V . m from its own variables. What is checked:
# they are the float64 values of the same draw (q^2 to its own scale, not r^2's), never <= 0, and a density read on
# them equals the density read from the directions wherever those are not near an edge.
def _drawn(r, theta, e):
    Vl = jnp.array([np.sin(theta), 0.0, np.cos(theta)], F32)
    keys = jax.vmap(facets.seed_key)(grid_uniforms(3, 1 << 14))
    m, cos1, q2 = jax.jit(jax.vmap(lambda k: facets.glisur_facet(F32(r), Vl, k, e)))(keys)
    f64 = lambda a: np.asarray(a, np.float64)  # noqa: E731
    return f64(Vl), f64(m), f64(cos1), f64(q2)


@pytest.mark.parametrize("e", [0.0, 0.5])  # the ball, and half the draws on its shell (q^2 = r^2 (d . m)^2)
@pytest.mark.parametrize("theta", [0.3, 1.45])
def test_the_carried_support_variables_are_the_draw_s_own(theta, e):
    r = 0.5
    Vl, m, cos1, q2 = _drawn(r, theta, e)
    m64 = m / np.linalg.norm(m, axis=1, keepdims=True)
    s2 = m64[:, 0] ** 2 + m64[:, 1] ** 2
    assert np.all(q2 > 0.0) and np.all(cos1 > 0.0)
    # q^2 = r^2 - sin^2(alpha) of the drawn facet: float32 m carries ~1e-7 of sin^2 alpha, so agree to that of r^2
    np.testing.assert_allclose(q2, r * r - s2, rtol=0, atol=4e-7 * r * r)
    np.testing.assert_allclose(cos1, m64 @ Vl, rtol=0, atol=4e-7)


def test_a_density_read_on_the_drawn_facet_is_the_one_read_from_the_directions():
    """Away from the edges (q^2 and V . h well above float32's reach) the carried reading equals the rebuilt one."""
    r, theta = 0.5, 0.7
    Vl, m, cos1, q2 = _drawn(r, theta, 0.0)
    n = jnp.array([0.0, 0.0, 1.0], F32)
    wi = -jnp.asarray(Vl, F32)
    keep = (q2 > 1e-2) & (cos1 > 1e-2)
    mm, c1, qq = (jnp.asarray(x[keep], F32) for x in (m, cos1, q2))
    wo = jax.vmap(lambda h: facets.reflect_local(-wi, h))(mm)
    lobe = facets.FACET_LOBES["glisur"]

    def both(h, c, q, w):
        dr = facets.Drawn(frames.to_world(h, n), c, q, F32(r))
        p = {"sigma_alpha": F32(r)}
        return lobe.facet_logpdf(p, wi, n, w, dr), lobe.facet_logpdf(p, wi, n, w)

    a, b = jax.jit(jax.vmap(both))(mm, c1, qq, wo)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=2e-4)

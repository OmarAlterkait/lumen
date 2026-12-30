"""The facet hold on a GLISUR ground dielectric_dielectric surface's facet path (the moving-source method's one rule at
a glossy vertex, ``lumen.transport.surface_event._dielectric_hold``), with the branch's own functions: the derivative
of an integrand of the outgoing direction, side and polarisation in the incoming direction's angle against the
central difference of the branch's value with its random numbers held. With the hold it agrees; read without it (the
live density at the live incoming direction, as the plain step reads it) it has no mean."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from lumen.surfaces import facets
from lumen.tools.stats import z_limit
from lumen.transport import surface_event as se

F32 = jnp.float32
N, BATCHES = 1 << 20, 16
A_F = jnp.asarray([0.8, 0.3, 0.5], F32)
U_POL = jnp.asarray([0.0, 1.0, 0.0], F32)
NZ = jnp.asarray([0.0, 0.0, 1.0], F32)
LOBE = facets.FACET_LOBES["glisur_dielectric+cover"]
CASE = dict(cos_in=0.24, idx=(1.0, 1.5), sigma=0.5)  # a grazing photon into the denser side, a fixed polarisation


def _one(th, rand):
    """The integrand times the branch's weight, the incoming direction turned by ``th`` in the x-z plane."""
    a = F32(math.acos(CASE["cos_in"])) + th
    wi = -jnp.stack([jnp.sin(a), jnp.zeros_like(a), jnp.cos(a)]).astype(F32)
    s_ax = jnp.asarray([0.0, 1.0, 0.0], F32)
    er = (jnp.cos(F32(0.4)) * s_ax + jnp.sin(F32(0.4)) * jnp.cross(wi, s_ax)).astype(F32)
    width = {"sigma_alpha": F32(CASE["sigma"])}
    lb = se.Lobes(wi=wi, n=NZ, er=er, ei=jnp.zeros(3, F32), width=width, width_ref=width, rand=rand, shared=False,
                  idx=tuple(F32(x) for x in CASE["idx"]), moving=True)  # fmt: skip
    o = se._dielectric_path_branch(LOBE, lb)(None)
    f = jnp.exp(jnp.sum(o.d * A_F)) * (1.0 + 0.3 * o.far.astype(F32)) * (1.0 + 0.5 * jnp.sum(o.er * U_POL) ** 2)
    return f * o.w


def _mean(per, seed):
    """Return (mean, standard error) of ``per(uniforms)`` over BATCHES x N draws."""
    s1 = s2 = 0.0
    for b in range(BATCHES):
        r = jax.random.uniform(jax.random.PRNGKey(seed + b), (N, LOBE.n_rand), F32, 1e-7, 1 - 1e-7)
        d = np.asarray(per(r), np.float64)
        assert np.all(np.isfinite(d))
        s1, s2 = s1 + d.sum(), s2 + (d * d).sum()
    n = N * BATCHES
    m = s1 / n
    return m, math.sqrt(max(s2 / n - m * m, 0.0) / n)


def _z():
    """Return the score of the jvp's mean against the held-random-number difference's (Richardson of 1 and 2 cdeg)."""
    ad = _mean(jax.jit(jax.vmap(lambda r: jax.jvp(lambda t: _one(t, r), (F32(0.0),), (F32(1.0),))[1])), 646)
    fd = []
    for h in (0.01, 0.02):
        val = jax.jit(jax.vmap(lambda r, h=h: (_one(F32(h), r) - _one(F32(-h), r)) / (2 * h)))
        fd.append(_mean(val, 7646))
    rich, se_ = (4 * fd[0][0] - fd[1][0]) / 3, math.hypot(4 * fd[0][1], fd[1][1]) / 3
    return (ad[0] - rich) / math.hypot(ad[1], se_), ad, rich


def test_the_dielectric_facet_hold_is_exact():
    z, ad, rich = _z()
    assert abs(z) < z_limit(), (z, ad, rich)


def _tail(k=1000):
    """Return the Hill index of the largest ``k`` of the jvp's magnitudes: below 1 the derivative has no mean, above 2
    it has a variance (its standard error: the index over sqrt(k))."""
    g = jax.jit(jax.vmap(lambda r: jax.jvp(lambda t: _one(t, r), (F32(0.0),), (F32(1.0),))[1]))
    top = np.zeros(0)
    for b in range(BATCHES):
        r = jax.random.uniform(jax.random.PRNGKey(646 + b), (N, LOBE.n_rand), F32, 1e-7, 1 - 1e-7)
        top = np.sort(np.concatenate([top, np.abs(np.asarray(g(r), np.float64))]))[-k - 1 :]
    return 1.0 / np.mean(np.log(top[1:] / top[0]))


def test_without_the_hold_the_derivative_has_no_mean(monkeypatch):
    """Each facet event's live density read at the live incoming direction (the plain step's reading, the outgoing
    direction held where it was drawn): the density's score is unbounded at the edge of the facets' support and the jvp
    has no mean, so no number of photons gives the derivative. With the hold it has a variance."""

    def plain(lobe, lb, idx, ev, live):
        w0, er, ei = live
        lp, _, er1, ei1 = lobe.facet_logpdf({**lb.width, "idx": lb.idx}, ev._replace(w0=w0), (er, ei), lb.n)
        return lp, er1, ei1, ev.w1

    held = _tail()
    monkeypatch.setattr(se, "_dielectric_hold", plain)
    bare = _tail()
    assert bare < 1.0 and held > 2.0, (bare, held)

"""The light of a Geant4 charged-step dump, one step per photon: ``CherenkovSteps`` and ``ScintillationSteps``.

    src = CherenkovSteps("Water", start=a, end=b, t_start=t0, t_end=t1, beta_start=b0, beta_end=b1,
                         charge=q)                                        # (n, 3) m, (n,) ns, c, e
    src = ScintillationSteps.of(det.params(), "LS", start=a, end=b, t_start=t0, t_end=t1, edep=e)   # (n,) MeV
    src = CherenkovSteps(..., step_length=L)                              # (n,) m: Geant4's StepLength

A step's light counts over ``step_length`` when given (Geant4's G4Step::GetStepLength, the true path: G4Cerenkov's
photon number and the Birks dE/dx use it), else over the chord; its photons are emitted along the chord. A photon
draws step i with probability p_i proportional to a fixed reference light e_i (Cherenkov L q^2 (1 - 1 / (beta
n_max)^2)_+, scintillation the visible energy) and is one photon of that step as the segment sources emit it, weighted
by 1 / (samples p_i); Cherenkov keeps a defensive share for the moving steps dark at the reference (below
threshold). A step of reference light 0 for another reason (an ``edep``, a charge or a length of 0) is never drawn,
so its derivative there is 0: right for a light yield or Birks parameter and for a charge (q^2 has slope 0 at 0), not
for a tangent on that step's own ``edep`` (its light's slope is not 0). A ``label`` per step (int,
(n,)) is the label of the photons drawn from it (one label: all of them).

Cherenkov: a step's speed is the mean of its ends (G4Cerenkov's). Its photons are placed as G4Cerenkov 10.7.4 places
them (PostStepDoIt): at a fraction f of the step drawn from the density linear between the photon numbers at the pre-
and post-step speeds (``cherenkov.photons_per_length``), at time t_start + f L / (v_pre + f (v_post - v_pre) / 2).
Scintillation: the material's light read as ``ScintillationSegment.of`` reads it, the energy deposited ``edep`` (MeV,
Geant4's unit) quenched by Birks' law over the step. Its photons are isotropic: a tangent on the steps' places runs the
moving-source method: on a step with visible crossings each photon's place moves with them (no photon crosses one), and
a share of the photons are emitted at those steps' ends with the flux of that motion (the emission layer's boundary
term, ``lumen.transport.emission``). Cherenkov's sharp cone runs it with each photon's first chain on (place, azimuth),
and the boundary rows at each step's ends and crossings carry the flux of its field
(``lumen.sources.cherenkov.cone_rows``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp

from lumen._core import rng
from lumen._core.safe import safe_div
from lumen.params import Param
from lumen.record import ChainStart, Photons
from lumen.rules.choices import DEFENSIVE_SHARE
from lumen.sources import scintillation as sc
from lumen.sources._base import CROSSINGS, F32, INF, POSITION, TIME, Source, lit, photon_uniforms
from lumen.sources.cherenkov import (
    LAYOUT,
    CherenkovSegment,
    along_step,
    bounds,
    cone,
    cone_rows,
    mated,
    photons_per_length,
)
from lumen.transport import emission
from lumen.units import C_VACUUM

sg = jax.lax.stop_gradient
SPEED = Param("", (0.0, 1.0), method="moving_paths")
STEP_FIELDS = {
    "start": POSITION,
    "end": POSITION,
    "t_start": TIME,
    "t_end": TIME,
    "step_length": Param("m", (0.0, INF), method="reweight"),
}  # fmt: skip -- step_length: the light count only
STEP_ROWS = {"start": 1, "end": 1, "t_start": 0, "t_end": 0, "step_length": 0}  # a row is a step


def _paths(v):
    """Return (each step's chord length, the length its light counts over: ``step_length``, else the chord) (m)."""
    length = jnp.linalg.norm(v["end"] - v["start"], axis=1)
    true = v.get("step_length")
    return length, length if true is None else true


def _steps(e, u, samples):
    """Return (each photon's step, its weight factor 1 / (samples p_i)): the step drawn by its reference light ``e``.

    Never a step without light (``lit``): one drawn (a step at rest, beta 0) had weight 0, time 0 / 0 = NaN and a NaN
    index tangent, and with a drawn direction deposited NaN (lumen-compare: about 2 photons in 1e6).
    """
    cdf = jnp.cumsum(e)
    i = lit(jnp.searchsorted(cdf, u * cdf[-1], side="right"), e)
    return i, safe_div(jnp.sum(e), samples * e[i])


def _density(n0, n1, f):
    """Return the density of a Cherenkov photon's place f on its step (normalised on (0, 1)): G4Cerenkov's, linear
    between the photon numbers at the step's ends ``n0``, ``n1`` (``along_step``); uniform where both are 0."""
    tot = n0 + n1
    return jnp.where(tot > 0.0, 2.0 * (n0 + f * (n1 - n0)) / jnp.where(tot > 0.0, tot, 1.0), 1.0)


def _labels(v, i, n):
    """Return each photon's label: its step's (None: no labels)."""
    lab = v.get("label")
    return None if lab is None else jnp.broadcast_to(lab, (n,)) if jnp.ndim(lab) == 0 else jnp.asarray(lab)[i]


@dataclasses.dataclass(frozen=True)
class CherenkovSteps(Source):
    """A step dump's Cherenkov light in ``material`` (see the module docstring): ``start``, ``end`` (n, 3) m,
    ``t_start``, ``t_end`` (n,) ns, ``beta_start``, ``beta_end`` (n,), ``charge`` (n,) e, ``step_length`` (n,) m
    or None; its light over the RINDEX table's span."""

    material: str = ""
    start: Any = None
    end: Any = None
    t_start: Any = None
    t_end: Any = None
    beta_start: Any = None
    beta_end: Any = None
    charge: Any = None
    step_length: Any = None
    FIELDS = {**STEP_FIELDS, "beta_start": SPEED, "beta_end": SPEED, "charge": CherenkovSegment.FIELDS["charge"]}
    ROWS = {**STEP_ROWS, "beta_start": 0, "beta_end": 0, "charge": 0}
    LIGHTLESS = ("charge",)  # a padding step: q^2 = 0

    @property
    def cone(self) -> bool:
        """Return True: every photon is on the sharp cone about its step (``Source.cone``)."""
        return True

    def reads(self) -> tuple:
        """Return the medium's RINDEX key."""
        return (f"materials/{self.material}/RINDEX",)

    def _reference_light(self, r):
        """Return each step's light at the values ``r`` (the reference: the step choice's proposal), stop-gradient:
        L q^2 (1 - 1 / (beta n_max)^2)_+."""
        r = sg(r)
        _, path = _paths(r)
        beta, n_max = 0.5 * (r["beta_start"] + r["beta_end"]), jnp.max(r[self.reads()[0]].value)
        return path * r["charge"] ** 2 * jnp.maximum(1.0 - 1.0 / (beta * beta * n_max * n_max), 0.0)

    def _proposal(self, r):
        """Return the step choice's shares at the reference ``r``: its light (``_reference_light``) under the one
        defensive mixture (``lumen.rules.choices.DEFENSIVE_SHARE`` e): e of the draws over the moving steps the
        reference leaves dark (below threshold at its n_max), by L q^2, since a live RINDEX can light them; the light
        itself where there are none (e is not paid), as ``lumen.media.spectra.covered`` covers a spectrum."""
        e = self._reference_light(r)
        beta = 0.5 * (sg(r["beta_start"]) + sg(r["beta_end"]))
        g = jnp.where((beta > 0.0) & (e <= 0.0), _paths(sg(r))[1] * sg(r["charge"]) ** 2, 0.0)
        G = jnp.sum(g)
        mixed = (1.0 - DEFENSIVE_SHARE) * safe_div(e, jnp.sum(e)) + DEFENSIVE_SHARE * safe_div(g, G)
        return jnp.where(G > 0.0, mixed, e)

    def draw(self, v, ref, key, n, first_id, samples):
        """Return the Photons (see the module docstring); the step is chosen by its light at the reference ``ref``,
        with a defensive share (``_proposal``); with the steps' visible crossings (``CROSSINGS``, a moving run) its
        first chains on (place, azimuth) and a share of boundary rows (``cone_rows``)."""
        v = dict(v)
        cr = v.pop(CROSSINGS, None)
        a, b, t0, q = v["start"], v["end"], v["t_start"], v["charge"]
        length, path = _paths(v)
        beta = 0.5 * (v["beta_start"] + v["beta_end"])
        lay = rng.Layout(step=1, **dict(LAYOUT.sizes))
        rand = lay.split(photon_uniforms(key, lay.n, n, first_id))
        prop = self._proposal(ref)
        i, scale = _steps(prop, rand["step"][:, 0], samples)
        index = v[self.reads()[0]]
        axis = (b - a) / jnp.where(length > 0.0, length, 1.0)[:, None]
        tab = (index.energy, index.value)
        lo, hi = bounds(tab)
        b0, b1 = v["beta_start"], v["beta_end"]

        def per_length(bs, tb):
            return jax.vmap(lambda x: photons_per_length(tb, x))(bs)

        n0, n1 = per_length(b0, tab), per_length(b1, tab)
        # G4Cerenkov's place along the step, drawn at the reference speeds and weighted by the live density over it. A
        # step that ends below threshold at the reference has a density falling to 0 there, so a photon's weight is not
        # bounded; such steps carry so little light that the run's noise does not see it (a slowing muon in 1 mm to
        # 10 cm steps, live speeds 1 % off the reference's: the weights' relative variance is below 4e-4, 3 %: 6e-3)
        tab_r = (sg(ref[self.reads()[0]].energy), sg(ref[self.reads()[0]].value))
        n0r, n1r = per_length(sg(ref["beta_start"]), tab_r), per_length(sg(ref["beta_end"]), tab_r)
        f = along_step(rand["pos"][:, 0], n0r[i], n1r[i])
        e = None
        if cr is not None:
            p = safe_div(prop, jnp.sum(prop))  # the step probabilities (the shares need not be normalised)
            e = cone_rows(cr, key, n, first_id, samples, i, f, (a, b), self._reference_light(ref), p,
                          lambda j, g: _density(n0r[j], n1r[j], g))  # fmt: skip
            i, f, rand = e.i, e.f, mated(rand, e, axis)
            scale = safe_div(jnp.ones((), F32), samples * p[i]) * e.factor
        x, d, lam, w, er, _ = jax.vmap(lambda u_, j: cone(u_, tab, a[j], axis[j], length[j], beta[j], q[j], lo, hi,
                                                          1.0))(dict(rand, pos=f[:, None]), i)  # fmt: skip
        # both at the live place: a place that moves with a crossing carries the drawing density's change in ``factor``
        w = w * safe_div(_density(n0[i], n1[i], f), _density(n0r[i], n1r[i], f))

        def time(g, j):
            return t0[j] + safe_div(g * path[j], C_VACUUM * (b0[j] + g * (b1[j] - b0[j]) * 0.5))  # (at rest: no light)

        t, pol = jax.vmap(time)(f, i), jnp.stack([er, jnp.zeros_like(er)], 1)
        if (
            v.get("step_length") is not None
        ):  # the cone counts over the chord it emits along: rescale to the true length
            w = w * safe_div(path[i], length[i])
        out = {}
        if e is not None:
            tf = jax.vmap(lambda g, j: jax.jvp(lambda gg: time(gg, j), (g,), (jnp.ones((), F32),))[1])(f, i)
            hf = safe_div(n1[i] - n0[i], n0[i] + f * (n1[i] - n0[i]))  # d log _density / df; 0 where there is no light
            out = dict(chain=ChainStart(axis=e.stretch[:, None] * (b - a)[i], hf=hf, tf=tf), edge=e.edge)
        return Photons(x=x, d=d, t=t, lam=lam, w=w * scale, pol=pol, label=_labels(v, i, n), **out)

    def emission_segments(self, v):
        """Return the steps the light is emitted along (starts (N, 3), ends (N, 3), lit (N,): a step with charge, chord
        and speed) at the values ``v`` (``lumen.transport.emission.crossings`` walks them)."""
        lit_ = (v["charge"] != 0.0) & (_paths(v)[0] > 0.0) & (v["beta_start"] + v["beta_end"] > 0.0)
        return v["start"], v["end"], lit_


@dataclasses.dataclass(frozen=True)
class ScintillationSteps(sc._Scintillation):
    """A step dump's scintillation light in ``material`` (see the module docstring): ``start``, ``end`` (n, 3) m,
    ``t_start``, ``t_end`` (n,) ns, ``edep`` (n,) MeV, ``step_length`` (n,) m or None, Birks' ``birks`` (m/MeV);
    build it with ``of``."""

    start: Any = None
    end: Any = None
    t_start: Any = None
    t_end: Any = None
    edep: Any = None
    step_length: Any = None
    birks: Any = 0.0
    FIELDS = {**STEP_FIELDS, "edep": sc.ENERGY, "birks": sc.BIRKS}
    ROWS = {**STEP_ROWS, "edep": 0}
    LIGHTLESS = ("edep",)  # a padding step: no energy

    def _reference_light(self, r):
        """Return each step's visible energy at the values ``r`` (the reference: the step choice's proposal),
        stop-gradient."""
        r = sg(r)
        return sc.visible_energy(r["edep"], _paths(r)[1], r["birks"])

    def draw(self, v, ref, key, n, first_id, samples):
        """Return the Photons (see the module docstring); the step is chosen by its light at the reference ``ref``;
        with the steps' visible crossings (``CROSSINGS``, a moving run) their places move with the crossings and a share
        of them are flux rows (``lumen.transport.emission.boundary``)."""
        v, ref = dict(v), dict(ref)
        cr = v.pop(CROSSINGS, None)
        a, b, t0, t1 = v["start"], v["end"], v["t_start"], v["t_end"]
        y, light = self.light_of(v)
        light_ref = self.light_of(ref)[1]
        vis = sc.visible_energy(v["edep"], _paths(v)[1], v["birks"])
        lay = rng.Layout(step=1, **dict(sc.layout(True, self.rises).sizes))
        rand = lay.split(photon_uniforms(key, lay.n, n, first_id))
        e_ref = self._reference_light(ref)
        i, scale = _steps(e_ref, rand["step"][:, 0], samples)
        e = None
        if cr is not None:
            e = emission.boundary(emission.uniforms(key, n, first_id), i, rand["pos"][:, 0], cr, a, b, e_ref,
                                  safe_div(e_ref, jnp.sum(e_ref)))  # fmt: skip
            i, rand = e.i, dict(rand, pos=e.f[:, None])
            scale = safe_div(jnp.sum(e_ref), samples * e_ref[i]) * e.factor
        x, d, t, lam, w = jax.vmap(lambda u_, j: sc.flash(u_, a[j], b[j], t0[j], t1[j], y * vis[j], light, light_ref,
                                                          1.0))(rand, i)  # fmt: skip
        if e is not None:  # a flux row at its step's end: held there
            x = jnp.where(e.edge.on[:, None], sg(x), x)
        return Photons(x=x, d=d, t=t, lam=lam, w=w * scale, pol=jnp.zeros((n, 2, 3), F32), label=_labels(v, i, n),
                       edge=None if e is None else e.edge)  # fmt: skip

    def emission_segments(self, v):
        """Return the steps the light is emitted along (starts (N, 3), ends (N, 3), lit (N,): a step with visible
        energy) at the values ``v`` (``lumen.transport.emission.crossings`` walks them)."""
        return v["start"], v["end"], sc.visible_energy(v["edep"], _paths(v)[1], v["birks"]) > 0.0

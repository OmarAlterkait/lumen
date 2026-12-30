"""A surface event: the surface row's outcome probabilities at a crossing, and the continuing outcome drawn there.

The crossed pair's row of the surface table (``lumen.build.lookup.SurfaceTable``: its columns gathered by the row and
read by the one kernel, ``lumen.surfaces.types.kernel``) gives the continuing shares and the detected share. The detect
deposit is made in expectation by the step; one continuing outcome is drawn from the reference probabilities and
weighted live / reference. Its direction: a deterministic map (straight, refraction, mirror, backscatter) with the Jones
map of the row's complex amplitudes, Geant4's facet path for GLOSSY (``lumen.surfaces.facets``, weighted as a whole path
by its live / reference path density; a dielectric one may end beyond the surface: ``Outcome.far``) and a Lambertian
lobe for DIFFUSE. What each type means: G4OpBoundaryProcess
(PostStepDoIt, DielectricMetal, DoReflection).

The moving-source method (``lumen.transport.moving_source``) reads a drawn outcome at its pinned end: the incoming
direction is live. A facet's density is then read on the variables it was drawn on (the method's one rule): its
facet, held where the photon stays in the surface near the apex (w_out -> w_in, where the facing cut's edge collapses
to a point and the density in w_out is ~ 1 / rho: the score there has no mean), its outgoing direction elsewhere
(``_facet_hold``). Geant4 redraws a facet that does not face the photon, a no-op of the loop, so the facing cut's
boundary term cancels the normalisation's dependence on w_in exactly: neither is carried.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lumen import lobes
from lumen._core.safe import literal, ratio, safe_div, unit
from lumen.rules.choices import BLEND_REACH, FLOOR32
from lumen.surfaces import facets, outcomes, polar, types
from lumen.surfaces.outcomes import DIFFUSE, GLOSSY, N_OUTCOMES
from lumen.transport import moving_source as ms
from lumen.transport import pin
from lumen.transport.estimator import reweight_log

sg = jax.lax.stop_gradient
F32 = jnp.float32


def _per_row(a, r):
    """Return row r's entry of a per-row array of the table's structure: a constant when every row has the same."""
    a = np.asarray(a)
    if a.shape[0] == 0 or np.all(a == a[:1]):
        return jnp.asarray(a[0]) if a.shape[0] else jnp.asarray(0, a.dtype)
    return jnp.asarray(a)[r]


def _reader(tab, pk, r, lam):
    """Return get(column): row r's value of a table column at the wavelengths ``lam`` (``types.kernel``)."""

    def get(c):
        if c not in tab.params:  # no row reads it as a parameter and the rows' constant is one: a literal
            a = np.asarray(tab.consts[c])
            v = a[0] if a.shape[0] else np.zeros(a.shape[1:], a.dtype)  # (no rows: a value no crossing reads)
            return literal(v) if np.ndim(v) else F32(v)
        v = pk[c]
        if c not in tab.laws:
            return v[r]
        row = {q: x[r] for q, x in v.items() if q != "const"}
        forms = tab.laws[c]
        if len(forms) == 1:
            x = forms[0](row, lam)
        else:
            x = jax.lax.switch(_per_row(tab.law_of[c], r), [lambda _, f=f: f(row, lam) for f in forms], None)
        reads = np.asarray([c in rd for rd in tab.reads])
        return x if reads.all() else jnp.where(_per_row(reads, r), x, v["const"][r])

    return get


def type_probs(tables, pk, row, ctx):
    """Return the TypeEval of the surface table's row ``row`` at ctx (``pk``: the packed columns); row < 0 (never
    crossed): zeros."""
    tab = tables.table
    r = jnp.maximum(row, 0)
    f = types.Flags(*(_per_row(a, r) for a in tab.flags))
    ev = types.kernel(_reader(tab, pk, r, ctx["lam"]), f, ctx, tab.models, tab.any_per_normal)
    none = types.TypeEval(probs=jnp.zeros(N_OUTCOMES, F32), detect=F32(0.0),
                          sigma_alpha=F32(types.DEFAULT_WIDTH), amps8=literal(types.MIRROR_AMPS8),
                          inv_an=F32(1.0))  # fmt: skip
    return jax.tree_util.tree_map(lambda a, b: jnp.where(row >= 0, a, b), ev, none)


def _amplitudes(a8):
    return tuple(a8[2 * i] + 1j * a8[2 * i + 1] for i in range(4))


class RuleContext(NamedTuple):
    """The deterministic outcome's rule at a crossing (``propagate``): the surface table, the live surface parameters,
    the row, the crossing's context, the total attenuation rate (1/m), the group velocity (m/ns) and whether the
    segment is a zero-length one in an opaque medium."""

    tables: Any
    pk: Any
    row: Any
    ctx: dict
    mu_tot: Any
    v_g: Any
    zero: Any


def propagate(ch, jets, o, rule_ctx):
    """Return the chain through a deterministic outcome o at the segment's end (``moving_source``).

    The ray after it from the jets of the segment function (G: y, t, n, d), the log weight's u-gradient (attenuation
    and the outcome's probability), the time's and the polarisation's (the outcome's Jones map), by forward mode.
    ``rule_ctx``: a RuleContext.
    """
    tables, pk, row, ctx = rule_ctx.tables, rule_ctx.pk, rule_ctx.row, rule_ctx.ctx
    mu_tot, v_g, zero = rule_ctx.mu_tot, rule_ctx.v_g, rule_ctx.zero
    G, G1, G2 = jets
    A, B = ms.col(G1, "y"), ms.col(G1, "d")
    CA, CB = (sg(ms.col(G2, k)) for k in ("y", "d"))
    t_u = jnp.where(zero, 0.0, sg(ms.col(G1, "t")))  # a zero-length segment in an opaque medium: none (step)

    def rule(wi_, n_, er_, ei_):
        out = type_probs(tables, pk, row, dict(ctx, wi=wi_, n=n_, er=er_, ei=ei_))
        lpo = jnp.log(jnp.maximum(out.probs[o], FLOOR32))
        d_o = outcomes.direction(o, wi_, n_, ctx["n1"] / ctx["n2"])
        s_ax = polar.s_axis(wi_, n_)
        comps = polar.components(er_, ei_, wi_, s_ax)
        maps = outcomes.jones_rules(comps, _amplitudes(out.amps8), s_ax, (er_, ei_), unit(d_o))
        e_r, e_i = jax.lax.switch(o, [lambda _, f=f: f() for f in maps], None)
        return lpo, e_r, e_i

    wi0, n0 = sg(ctx["wi"]), sg(G["n"])
    er0, ei0 = sg(ctx["er"]), sg(ctx["ei"])
    tans = [jax.jvp(rule, (wi0, n0, er0, ei0), (sg(ch.B[:, i]), sg(G1[i]["n"]), sg(ch.Er[:, i]), sg(ch.Ei[:, i])))[1]
            for i in range(2)]  # fmt: skip
    lp_u = jnp.stack([t[0] for t in tans])
    Er, Ei = (sg(jnp.stack([t[c] for t in tans], 1)) for c in (1, 2))
    h = sg(ch.h) - sg(mu_tot) * t_u + lp_u
    G_ = pin.spread(ch, ctx["wi"], G["t"])
    return ms.Chain(A=A, B=B, CA=CA, CB=CB, h=h, ht=sg(ch.ht) + t_u / sg(v_g), Er=Er, Ei=Ei, xo=ch.xo, DU=ch.DU,
                    Vf=ch.Vf, Lf=ch.Lf, Ao=ch.Ao, G=G_, No=ch.No, Q=ch.Q,
                    L=sg(ch.L) + sg(G["t"]))  # fmt: skip


# ---------------------------------------------------------------------------------------- the outcome's direction
class Lobes(NamedTuple):
    """The drawn outcome's inputs: incoming direction, normal and state at the crossing (the pinned end under the
    moving-source method, ``moving``), the widths, uniforms, and the crossing's live indices (n1, n2) (a dielectric
    facet path's)."""

    wi: jax.Array
    n: jax.Array
    er: jax.Array
    ei: jax.Array
    width: dict
    width_ref: dict
    rand: jax.Array
    shared: bool
    idx: tuple
    moving: bool = False


class Outcome(NamedTuple):
    """The drawn outcome's direction, lobe weight, drawn lobe weight (``outcome_direction``) and Jones vector; ``far``:
    its lobe left the photon beyond the surface (a dielectric facet path's last direction points there); ``sens``
    (moving source) the live log density's gradient in the outgoing direction and the state's sensitivity to it, ()
    without."""

    d: jax.Array
    w: jax.Array
    w_drawn: jax.Array
    er: jax.Array
    ei: jax.Array
    far: jax.Array
    sens: tuple = ()


def _chi(s):
    """Return chi = (1 - x^2)^2 for x^2 = s < 1, else 0 (C1, 1 at the apex x = 0)."""
    return jnp.where(s < 1.0, (1.0 - s) ** 2, 0.0)


def _facet_hold(w0, nf, drawn):
    """Return (chi0, h, wR, cL): the facet hold of a reflection of the live incoming w0 on the facet ``drawn``
    (``facets.Drawn``) about the facing normal nf (the method's one rule at a facet; module docstring).

    chi0 = chi(rho^2 / (c |w0 . nf|)^2), rho = |w1 - w0| = 2 V . h from the drawn variables, c = ``BLEND_REACH``: 1 at
    the apex, 0 for rho >= c |w0 . nf| (always for a facet the photon leaves by, so a pinned outgoing direction never
    moves); the facet h held (value), wR the mirror of the live w0 about it (the outgoing direction where the facet is
    held), cL chi's own value along the moved outgoing direction (its derivative is the partition's). The weight's
    w0-dependence is the outgoing direction's score at fixed w1 times 1 - chi0, with the normalisation's direction part
    dropped.
    """
    w0v, nv = sg(w0), sg(nf)
    h, rho2 = sg(drawn.m), (2.0 * sg(drawn.cos1)) ** 2
    cz = jnp.maximum(jnp.abs(jnp.sum(w0v * nv, -1)), FLOOR32)
    scale = (BLEND_REACH * cz) ** 2
    chi0 = sg(_chi(rho2 / scale))
    wR = w0 - 2.0 * jnp.sum(w0 * h, -1) * h
    dR = wR - w0v
    return chi0, h, wR, _chi(jnp.sum(dR * dR, -1) / scale)


def _path_weight(lp, lr, shared, covered):
    """Return (live / reference weight, the density drawn from over itself: what the reference weight carries) of a
    facet path of log densities ``lp`` live and ``lr`` drawn from; ``covered``: drawn from the lobe's cover mixture."""
    if not covered:
        w = reweight_log(lp, sg(lp) if shared else lr)
        return w, jnp.ones_like(w)
    on = lr > 0.5 * facets.LOG_TINY  # off the support at the reference (never a drawn facet): weight 0
    w = jnp.where(on, reweight_log(lp, jnp.where(on, lr, 0.0)), 0.0)
    return w, on.astype(w.dtype)


def _facet_path_branch(lobe, lb):
    def f(_):
        proposal = lobe.facet_proposal_logpdf  # a covered lobe: drawn from its mixture at the reference width

        def visit(c, w0, w1, drawn):
            """Add one facet's live and reference (or drawn-from) log density, read on the facet as drawn
            (``facets.Drawn``); mirror the polarisation. The incoming direction is the carry's (the path's in value).

            The moving-source method: each facet read by its hold (``_facet_hold``): the width's and the normal's
            derivative from the full density at w0 held, w0's from the score at fixed w1 (weight 1 - chi0, the
            normalisation's direction part dropped) and from the held facet (the outgoing direction follows w0,
            weight chi0), and chi's own derivative.
            """
            (lp, lr, er, ei), held = c[:4], ()
            if not lb.moving:
                lp = lp + lobe.facet_logpdf(lb.width, w0, lb.n, w1, drawn)
                hm = facets.live(drawn.m, unit(w1 - w0))
            else:
                w0 = c[4][2]  # live: the path's in value
                w0v, nv, wd = sg(w0), sg(lb.n), sg(lb.width)
                chi0, h, wR, cL = _facet_hold(w0, lb.n, drawn)
                lp = lp + lobe.facet_logpdf(lb.width, w0v, lb.n, w1, drawn)
                lz = lobe.facet_logpdf(wd, w0, nv, w1, drawn) + lobe.facet_lognorm(wd, w0, nv)
                lp = lp + (1.0 - chi0) * (lz - sg(lz)) + (cL - sg(cL))
                held = (er, ei, w1 + chi0 * (wR - sg(wR)), jax.tree_util.tree_map(sg, drawn))
                hs = unit(w1 - w0)
                hm = h + (1.0 - chi0) * (hs - sg(hs))  # the mirror's normal: held (chi) or following w0 at fixed w1
            if proposal is not None:
                lr = lr + sg(proposal(lb.width_ref, sg(w0), lb.n, w1, drawn))
            elif not lb.shared:
                lr = lr + lobe.facet_logpdf(lb.width_ref, w0, lb.n, w1, drawn)
            m_r, m_i = polar.mirror(er, ei, hm)
            return lp, lr, m_r, m_i, held

        z = jnp.zeros((), lb.wi.dtype)
        # the last facet's (the state before it, the live outgoing direction, its draw), replaced by the first
        held = (lb.er, lb.ei, lb.wi, facets.Drawn(sg(lb.n), z, z, z)) if lb.moving else ()
        c, w0, d_, _ = lobe.path(lb.width_ref, lb.wi, lb.n, lb.rand, visit, (z, z, lb.er, lb.ei, held))
        lp, lr, er, ei, held = c
        d_ = sg(d_)
        w_, wd_ = _path_weight(lp, lr, lb.shared, proposal is not None)
        sens = ()
        if lb.moving:  # the path's last direction is the one the next end pins: only its last facet sees it
            w0, (er_b, ei_b, _, dr_l) = sg(w0), held
            g = sg(jax.jacfwd(lambda wl: lobe.facet_logpdf(sg(lb.width), w0, sg(lb.n), wl, dr_l))(d_))
            E = ms.sensitivity(lambda wl: polar.mirror(sg(er_b), sg(ei_b), unit(wl - w0)), d_)
            sens = (g, *E)
        return Outcome(d=d_, w=w_, w_drawn=sg(wd_), er=er, ei=ei, far=jnp.bool_(False), sens=sens)

    return f


def _dielectric_path_branch(lobe, lb):
    def f(_):
        """Return the GLISUR dielectric facet path's Outcome.

        Drawn at the reference width and at the live indices and state (held), weighted as a whole path, live over the
        density drawn from; its Jones vector the live one.
        The indices drawn at are the live ones, as a polished interface refracts (``outcome_direction``): a refracted
        direction is a map of the facet whose size is the index gap, so a direction drawn at other indices implies
        another facet, outside the reference ball once the index moves by a share of the gap (at matched indices at
        any move), and no weight corrects it.

        The moving-source method: each facet event read by its hold as the reflection path's (``_facet_hold``). A
        reflection near the apex holds its facet (its reflectance's dependence on w0 at the held facet carried); a
        refraction is read on its outgoing direction (its density vanishes on the facing cut's edge, where the
        reflectance is 1: no edge term). The normalisation's direction part is dropped (the redraw's no-op).
        """
        proposal = lobe.facet_proposal_logpdf
        idx = (sg(lb.idx[0]), sg(lb.idx[1]))

        def visit(c, ev):
            lp, lr, er, ei, er_r, ei_r, held = c
            if not lb.moving:
                lp_k, _, er1, ei1 = lobe.facet_logpdf({**lb.width, "idx": lb.idx}, ev, (er, ei), lb.n)
            else:
                w0 = held[0]  # live: the path's in value
                lp_k, er1, ei1, w1n = _dielectric_hold(lobe, lb, idx, ev, (w0, er, ei))
                held = (w1n, (sg(w0), ev.refracted, ev.side, sg(er), sg(ei), jax.tree_util.tree_map(sg, ev.drawn)))
            lp = lp + lp_k
            if proposal is not None or not lb.shared:
                q = proposal if proposal is not None else lobe.facet_logpdf
                ev_r = ev._replace(w0=sg(ev.w0))
                lr_k, _, er_r, ei_r = q({**lb.width_ref, "idx": idx}, ev_r, (er_r, ei_r), lb.n)
                lr = lr + sg(lr_k)
            return lp, lr, er1, ei1, er_r, ei_r, held

        z = jnp.zeros((), lb.wi.dtype)
        p_ref = {**lb.width_ref, "idx": idx, "er": lb.er, "ei": lb.ei}
        # the moving-source method's: the live outgoing direction and the last event, replaced by the first
        held = (lb.wi, (sg(lb.wi), jnp.bool_(False), jnp.ones((), lb.wi.dtype), sg(lb.er), sg(lb.ei),
                        facets.Drawn(sg(lb.n), z, z, z))) if lb.moving else ()  # fmt: skip
        start = (z, z, lb.er, lb.ei, sg(lb.er), sg(lb.ei), held)
        c, d_, far, _ = lobe.path(p_ref, lb.wi, lb.n, lb.rand, visit, start)
        lp, lr, er, ei, _, _, held = c
        d_ = sg(d_)
        w_, wd_ = _path_weight(lp, lr, lb.shared, proposal is not None)
        sens = ()
        if lb.moving:  # the last event's density and Jones map in its outgoing direction (the next end pins it)
            w0l, refr, side, er_l, ei_l, dr_l = held[1]
            p_l = {**{k: sg(v) for k, v in lb.width.items()}, "idx": idx}

            def ev_at(wl):
                return facets.FacetEvent(w0l, wl, refr, side, dr_l)

            g = sg(jax.jacfwd(lambda wl: lobe.facet_logpdf(p_l, ev_at(wl), (er_l, ei_l), sg(lb.n))[0])(d_))
            E = ms.sensitivity(lambda wl: tuple(lobe.facet_logpdf(p_l, ev_at(wl), (er_l, ei_l), sg(lb.n))[2:]), d_)
            sens = (g, *E)
        return Outcome(d=d_, w=w_, w_drawn=sg(wd_), er=er, ei=ei, far=far, sens=sens)

    return f


def _dielectric_hold(lobe, lb, idx, ev, live):
    """Return (log density, Jones vector after, outgoing direction) of one dielectric facet event read by its hold
    (``_dielectric_path_branch``); ``live`` = (w0, er, ei) the live incoming direction and state."""
    w0, er, ei = live
    w0v, nv, wd = sg(w0), sg(lb.n), {k: sg(v) for k, v in lb.width.items()}
    refl = ~ev.refracted
    chi0, h, wR, cL = _facet_hold(w0, ev.side * lb.n, ev.drawn)
    chi0, cL = jnp.where(refl, chi0, 0.0), jnp.where(refl, cL, sg(cL))
    p_live, p_s = {**lb.width, "idx": lb.idx}, {**wd, "idx": idx}
    lp_k = lobe.facet_logpdf(p_live, ev._replace(w0=w0v), (er, ei), lb.n)[0]  # the width's, index's, normal's, state's
    ev_s = ev._replace(w0=w0)
    lz = lobe.facet_logpdf(p_s, ev_s, (sg(er), sg(ei)), nv)[0] + lobe.facet_lognorm(p_s, ev_s, nv)
    lR = jnp.log(jnp.maximum(facets.dielectric_reflectance(idx, ev.side, w0, h, (sg(er), sg(ei))), FLOOR32))
    lp_k = lp_k + (1.0 - chi0) * (lz - sg(lz)) + chi0 * (lR - sg(lR)) + (cL - sg(cL))
    w1n = ev.w1 + chi0 * (wR - sg(wR))
    m_s = facets.dielectric_implied_facet(idx, ev_s)
    m_e = jnp.where(refl, h, sg(m_s)) + (1.0 - chi0) * (m_s - sg(m_s))  # the facet held (chi) or following w0
    _, _, er1, ei1 = lobe.facet_logpdf(p_live, ev._replace(w0=w0, w1=w1n), (er, ei), lb.n, facet=m_e)
    return lp_k, er1, ei1, w1n


def _lambert_branch(lobe, state, lb):
    def f(_):
        d_ = sg(lobe.sample({}, lb.wi, lb.n, lb.rand))
        w_ = reweight_log(lobe.logpdf({}, lb.wi, lb.n, d_), lobe.logpdf({}, sg(lb.wi), sg(lb.n), d_))
        er, ei = state(d_)
        sens = ()
        if lb.moving:
            g = sg(jax.jacfwd(lambda wo: lobe.logpdf({}, sg(lb.wi), sg(lb.n), wo))(d_))
            sens = (g, *ms.sensitivity(state, d_))
        return Outcome(d=d_, w=w_, w_drawn=jnp.ones_like(w_), er=er, ei=ei, far=jnp.bool_(False), sens=sens)

    return f


def _by_row(index, branches):
    """Return the branch of a row's lobe (``index``: the row's entry in the distinct lobes ``branches``)."""
    if len(branches) == 1:
        return branches[0]
    return lambda _: jax.lax.switch(index, branches, None)


def outcome_direction(tables, row, o, cross, lb):
    """Return the Outcome after outcome o (a ``lax.switch``).

    The drawn lobe weight is the weight at the reference values: the density drawn from over itself (what the reference
    weight carries): 1 for every lobe drawn from its reference density, the proposal's support indicator for a lobe
    drawn from its own proposal.

    ``cross`` = (wi, nrm, eta = n1 / n2, (er, ei, amps8)) at the crossing for the deterministic maps;
    ``lb`` (Lobes) for the drawn ones (at the pinned end under the moving-source method).
    """
    wi, nrm, eta, (er0, ei0, a8) = cross
    s_ax = polar.s_axis(wi, nrm)
    comps = polar.components(er0, ei0, wi, s_ax)
    amps = _amplitudes(a8)
    one = jnp.ones((), wi.dtype)

    def delta(k_):
        def f(_):
            d_ = outcomes.direction_rules(wi, nrm, eta)[k_]()
            e_ = outcomes.jones_rules(comps, amps, s_ax, (er0, ei0), unit(d_))[k_]()
            return Outcome(d=d_, w=one, w_drawn=one, er=e_[0], ei=e_[1], far=jnp.bool_(False),
                           sens=ms.no_sensitivities() if lb.moving else ())  # fmt: skip

        return f

    def facet_e(d_):  # Geant4's DoReflection: the implied facet
        return polar.mirror(lb.er, lb.ei, unit(d_ - lb.wi))

    tab, r = tables.table, jnp.maximum(row, 0)
    br = [delta(k_) for k_ in range(N_OUTCOMES)]
    paths = [facets.FACET_LOBES[c] for c in tab.lobes]
    branch = [(_dielectric_path_branch if L.refracts else _facet_path_branch)(L, lb) for L in paths]
    br[GLOSSY] = _by_row(_per_row(tab.lobe_of, r), branch)
    br[DIFFUSE] = _lambert_branch(lobes.LAMBERT, facet_e, lb)
    return jax.lax.switch(o, br, None)


def outcome_weight(w, sc, delta_o=None):
    """Return the weight ``w`` after the drawn outcome: reached (live / reference), attenuated, times p_live / q.

    Under the moving-source method (``sc.end``, ``delta_o``: the outcome is a deterministic map) a drawn outcome is
    read at the pinned end (``step._pinned_end``), a deterministic one as met (its chain goes on).
    """
    os_, E = sc.os_, sc.end
    if E is None:
        w_surf = w * ratio(sc.reach_live, sc.reach_ref) * sc.att_if
        r_o = safe_div(sc.live_eval.probs[os_], sg(sc.p_proposal[os_]))  # a drawn outcome has q > 0 (estimator.choose)
        return w_surf * jnp.where(sc.drawn, r_o, 0.0)
    w_surf = jnp.where(delta_o, w * ratio(sc.reach_live, sc.reach_ref) * sc.att_if,
                       w * ratio(E.reach, sc.reach_ref) * E.att * E.f)  # fmt: skip
    r_o = safe_div(jnp.where(delta_o, sc.live_eval.probs[os_], E.pr[os_]), sg(sc.p_proposal[os_]))
    return w_surf * jnp.where(sc.drawn, r_o, 0.0)


__all__ = ["type_probs"]

"""Helpers the unit tests share that the package itself does not use: reports, checks and literal forms of lumen's
own pieces, kept out of src so that the package carries only what it runs."""

import jax
import jax.numpy as jnp
import numpy as np

from lumen.geometry import solids
from lumen.media import laws
from lumen.rules import optics as rules
from lumen.rules.keys import CONST_KEYS, G4_10_KEYS, TABLE_KEYS
from lumen.rules.optics import OpticsRefused, SensorEntry
from lumen.rules.tolerances import CONVEX_TOL
from lumen.surfaces import polar
from lumen.surfaces import types as stypes

T_FAR = 1e3  # m: oracle_first_visible's ray length
DN_FLOOR = 1e-3  # mismatch: |d.n| below this is taken as this (grazing crossings)


def grid_uniforms(seed, n):
    """Return (n, 3) uniforms on the grid ``facets.seed_key`` reads exactly (cell centres of 2^-23)."""
    u = jax.random.uniform(jax.random.PRNGKey(seed), (n, 3), jnp.float32, 1e-7, 1 - 1e-7)
    return ((u * 2.0**23).astype(jnp.int32).astype(jnp.float32) + 0.5) * 2.0**-23


# ---------------------------------------------------------------------------------------------------------- optics
def key_report(materials: dict) -> list[str]:
    """Return report lines naming the Geant4-10 keys and the keys no Geant4 optical process reads, per material."""
    out = []
    for m, rec in sorted(materials.items()):
        legacy_keys = sorted(k for k in rec.properties if k in G4_10_KEYS)
        user = sorted(k for k in rec.properties if k not in TABLE_KEYS | CONST_KEYS | set(G4_10_KEYS))
        if legacy_keys:
            out.append(
                f"  {m!r}: Geant4-10 keys {legacy_keys}: inert user keys under Geant4 >= 11 (scintillation(...))"
            )
        if user:
            out.append(f"  {m!r}: user keys {user}: read by no Geant4 optical process")
    return out


def rt_sensor(s, eff=None) -> SensorEntry:
    """Return the sensor form of a polished dielectric_dielectric surface (DIELECTRIC_RT, detecting).

    Its absorbed share is detected with ``eff``: by default the surface's EFFICIENCY (Geant4's Detection status); a
    sensitive detector that counts every absorption (WCSim's) passes 1.
    """
    e = rules.sensor(s, eff=eff)
    if e.surface_type is not stypes.DIELECTRIC_RT:
        raise OpticsRefused(f"opticalsurface {s.name!r}: {e.surface_type.name}, not a polished dielectric_dielectric")
    return e


def jones(er, ei, wi, n, k, amplitudes):
    """Return the state after an outcome with amplitudes (a_s, a_p) into direction k (n the facing normal)."""
    s = polar.s_axis(wi, n)
    e_s, e_p = polar.components(er, ei, wi, s)
    return polar.recombine(e_s, e_p, amplitudes[0], amplitudes[1], s, k)


def safe_norm(v, axis=-1):
    """Return |v|, with derivative 0 (not NaN) at v = 0."""
    import jax.numpy as jnp

    from lumen._core import safe

    return safe.safe_sqrt(jnp.sum(v * v, axis=axis))


# -------------------------------------------------------------------------------------------------------- geometry
def is_single_convex(c: solids.Compiled) -> bool:
    """Return whether a compiled solid is one convex leaf (a convex quadric, or planes only)."""
    lf = c.leaves[0]
    return isinstance(c.expr, int) and lf.kind == "q" and (
        not lf.has_q or bool(np.all(np.linalg.eigvalsh(lf.A) >= -CONVEX_TOL)))  # fmt: skip


def oracle_first_visible(orc, origins, dirs, push, t_min=1e-7, medium=None):
    """Return the oracle's first visible change of each ray, as arrays (hit, t, after, sensor, before, amb, start)."""
    recs = [orc.query(origins[i], dirs[i], t_min, T_FAR, push=push, medium=None if medium is None else int(medium[i]))
            for i in range(len(origins))]  # fmt: skip
    return dict(hit=np.array([r["hit"] for r in recs]), t=np.array([r["t"] if r["hit"] else np.inf for r in recs]),
                after=np.array([r["after"][0] for r in recs]), sensor=np.array([r["after"][1] for r in recs]),
                before=np.array([r["before"][0] for r in recs]), amb=np.array([r["ambiguous"] for r in recs]),
                start=np.array([r["start"] for r in recs]))  # fmt: skip


def mismatch(e, o, t_tol=2e-5, push=0.0, early=None, ulps=8):
    """Return, per ray, whether an engine's first visible crossing disagrees with the oracle's.

    A crossing reported earlier than the oracle's by at most the push, with the same medium and sensor after, is the
    push contract consuming a layer of the starting medium: not a mismatch; ``early`` (a dict) receives its mask. The
    t tolerance is the larger of t_tol * max(1, t) and ``ulps`` float32 ulps of the hit's coordinates along the normal
    (|dt| |d.n|): a grazing crossing's t is only resolved to ulp / |d.n|.
    """
    bad = (e["hit"] != o["hit"]) | (e["before"] != o["before"])
    both = e["hit"] & o["hit"]
    tol = t_tol * np.maximum(1.0, np.where(np.isfinite(o["t"]), o["t"], 1.0))
    if "dn" in e:
        ulp = np.spacing(np.maximum(e["xabs"], 1.0).astype(np.float32)).astype(float)
        tol = np.maximum(tol, ulps * ulp / np.maximum(e["dn"], DN_FLOOR))
    dt = np.where(both, e["t"] - o["t"], 0.0)
    same = (e["after"] == o["after"]) & (e["sensor"] == o["sensor"])
    ok_t = np.abs(dt) <= tol
    early_ok = (dt < -tol) & (dt >= -(push + tol))
    bad |= both & ~(same & (ok_t | early_ok))
    if early is not None:
        early["mask"] = both & same & early_ok
    return bad


# laws that no detector file reads: the Law machinery's test cases (index and length laws in closed form)
def sellmeier(out="index", terms=3):
    """Return the Sellmeier index: n^2 = 1 + sum_i B_i lam^2 / (lam^2 - C_i), with lam in um and C_i in um^2."""
    names = tuple(f"B{i}" for i in range(1, terms + 1)) + tuple(f"C{i}" for i in range(1, terms + 1))

    def fn(p, lam):
        l2 = (lam * 1e-3) ** 2
        n2 = 1.0 + sum(p[f"B{i}"] * l2 / (l2 - p[f"C{i}"]) for i in range(1, terms + 1))
        return jnp.sqrt(n2)

    return laws.Law("sellmeier", out, names, fn)


def VISIBLE(p):  # noqa: N802
    """Return a closed-form law's points (nm): where a test checks it."""
    return np.linspace(300.0, 600.0, 301)


def cauchy(out="index", points=None):
    """Return the Cauchy index: n = A + B / lam^2 + C / lam^4, with lam in um (checked at ``points``)."""

    def fn(p, lam):
        l2 = (lam * 1e-3) ** 2
        return p["A"] + p["B"] / l2 + p["C"] / (l2 * l2)

    return laws.Law("cauchy", out, ("A", "B", "C"), fn, points)


def power(out, points=None):
    """Return the power law v0 (lam / lam0)^k; a Rayleigh scattering length has k = 4 (checked at ``points``)."""
    return laws.Law("power", out, ("v0", "lam0", "k"), lambda p, lam: p["v0"] * (lam / p["lam0"]) ** p["k"], points)

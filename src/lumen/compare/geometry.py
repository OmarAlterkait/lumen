"""The geometry-import check: lumen's point location on a detector file against Geant4's navigator on the GDML.

Points: uniform in the detector volume's world box, and pairs straddling surfaces (a random solid instance near the
detector, a random ray through its box, one of its leaf roots, the points at +- ``DELTA`` along the ray). lumen's
answer comes from the whole world as the detector file lowers it (every placement kept, as Geant4 has it) and the
float64 oracle; Geant4's from g4ref ``--probe`` (G4Navigator::LocateGlobalPointAndSetup) on the same GDML (the one
the detector file names as its source: a repaired copy where Geant4 refused the original), and on the detector
file's overlap-free export (``lumen.compare.ownership``: lumen's resolution of overlapping volumes written out). The
manifest check gates on the export and reports the original (``validate``). Compared per point: the
material, and where both place the point inside some placed volume, the optical surfaces at it: the skin surfaces of
the placement's logical volume and the border surfaces naming the placement (``surfaces``; placements matched by name,
stripped of the ``0x`` suffix, as Geant4 strips them). A point passes when the material and the surfaces agree; a
different placement name alone (two volumes of one material and the same surfaces, as where siblings overlap by less
than the contact tolerance, which lumen treats as touching and the export writes as it is) is counted and reported,
with an example, never failed. Then the scene as simulated (the detector volume lowered as ``lumen.build.build``
lowers it, the sensors kept): its material where it places the point inside the detector.

The verdict counts the points in the detector volume, the region lumen simulates (``detector_points``): those the
scene as simulated places inside it, or Geant4 places in the detector's placement or one below it (by placement name;
a name used both inside and outside counts as inside). The box holds points outside it too (the box of a curved
detector reaches its surroundings); there lumen transports no light and its export resolves no overlap
(``lumen.compare.ownership`` writes the detector volume's), so their mismatches are counted and reported
(``mismatch_outside_detector``), never failed.

    python -m lumen.compare geometry-file DETECTOR_FILE --gdml FILE --g4ref BINARY --out DIR [--uniform N --surface N]

Writes ``DIR/geometry.json`` (the counts and the most common mismatches) and ``DIR/mismatches.npz``. To probe with a
Geant4 that runs in another image (g4ref built for Geant4 11.2.2), split the run in three: ``--write-points FILE``
writes the points (mm, one per line, as ``g4ref --probe`` reads them) and exits; g4ref ``--probe FILE --out PREFIX``
runs in the other image; ``--probe-csv PREFIX_probe.csv`` (in place of ``--g4ref``) reads its answers. The points
depend only on the detector file and the seed, so they are the same in every run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen import _env
from lumen.build import lowering
from lumen.compare import oracle, records, references
from lumen.format import io, sensorsets
from lumen.gdml.reader import g4_strip
from lumen.geometry import solids
from lumen.units import MM_PER_M

DELTA = 1e-6  # m: the surface pairs' offset along the ray
SEED = 0


def detector_box(df, lowering, solids):
    """Return (detector LV, world box low corner, high corner) of the detector volume (m)."""
    mapper = lowering.SolidMapper(df)
    det = lowering.find_detector(df, df.detector_volume, mapper=mapper)
    lv, rot, t = det.lv, det.R, det.t
    lo, hi = solids.node_bbox(mapper.solid(df.volumes[lv].solid))
    cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ rot.T + t
    return lv, cs.min(0), cs.max(0)


def detector_names(df):
    """Return (the stripped placement names in the detector volume: its own placement and every one below it, the
    names of every other placement), or (None, set()) when the detector volume is the world (every point is in it)."""
    det = lowering.find_detector(df, df.detector_volume)
    if det.placement is None:
        return None, set()
    inside, todo = {g4_strip(det.placement)}, [det.lv]
    while todo:
        for i in df.volumes[todo.pop()].daughters:
            inside.add(g4_strip(df.placements[i].name))
            todo.append(df.placements[i].volume)
    return inside, {g4_strip(p.name) for p in df.placements} - inside


def surface_points(orc, blo, bhi, n, rng):
    """Return n points: pairs +- DELTA along random rays at leaf roots of solid instances whose box meets the box."""
    fin = np.all(np.isfinite(orc.lo), 1) & np.all(orc.lo <= bhi, 1) & np.all(orc.hi >= blo, 1)
    cand = np.flatnonzero(fin)
    out: list = []
    while len(out) < n:
        i = int(rng.choice(cand))
        lo, hi = np.maximum(orc.lo[i], blo), np.minimum(orc.hi[i], bhi)
        o = rng.uniform(lo, hi)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        ol, dl = orc.R[i].T @ (o - orc.t[i]), orc.R[i].T @ d
        r = orc.solids[orc.sol[i]].roots(ol, dl)
        r = r[np.isfinite(r) & (np.abs(r) < np.linalg.norm(hi - lo) + 1e-6)]
        if not len(r):
            continue
        x = o + rng.choice(r) * d
        if np.all((x >= blo) & (x <= bhi)):
            out += [x - DELTA * d, x + DELTA * d]
    return np.asarray(out[:n])


@dataclass(frozen=True)
class Precomputed:
    """Geant4's probe answers computed elsewhere: the CSV of a ``g4ref --probe`` run on the points written here."""

    csv: str


def write_points(points, path) -> None:
    """Write probe points (m) as ``g4ref --probe`` reads them: x y z in mm, one point per line."""
    np.savetxt(path, points * MM_PER_M, fmt="%.9f")


def geant4_probe(g4ref, gdml, points, prefix):
    """Return Geant4's (material, placement, depth) per point (names stripped) and the seconds it took.

    ``g4ref`` is the g4ref binary, run here, or a ``Precomputed`` CSV of a run made elsewhere on the same points.
    """
    t0 = time.time()
    csv = Path(f"{prefix}_probe.csv")
    if isinstance(g4ref, Precomputed):
        csv = Path(g4ref.csv)
    else:
        write_points(points, f"{prefix}_points.txt")
        r = subprocess.run([str(g4ref), "--gdml", str(gdml), "--probe", f"{prefix}_points.txt", "--out", prefix],
                           capture_output=True, text=True)  # fmt: skip
        if r.returncode != 0:
            raise RuntimeError(f"g4ref failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    rows = [ln.split(",") for ln in csv.read_text().splitlines()[1:]]
    if len(rows) != len(points):
        raise RuntimeError(f"{csv}: {len(rows)} answers for {len(points)} points (probed on other points?)")
    mat = np.array([g4_strip(x[1]) for x in rows], object)
    pv = np.array([g4_strip(x[2]) for x in rows], object)
    return mat, pv, np.array([int(x[4]) for x in rows]), time.time() - t0


def ours(orc, loaded, points, world_material):
    """Return lumen's (material, placement, instance) per point (names stripped)."""
    med, _, inst = orc.label_many(points)
    name = {v: k for k, v in loaded.media.items()}
    mat = np.array([g4_strip(name.get(int(m), world_material)) if i >= 0 else g4_strip(world_material)
                    for m, i in zip(med, inst, strict=True)], object)  # fmt: skip
    pv = np.array([g4_strip(orc.inst_placement[i]) if i >= 0 else "" for i in inst], object)
    return mat, pv, inst


def probe_points(df, n_uniform=20000, n_surface=20000):
    """Return (the world lowered, its oracle, the detector LV, the points (m), their kind: 0 uniform, 1 surface)."""
    world = lowering.lower(df)
    orc = oracle.Oracle(world.scene)
    lv, blo, bhi = detector_box(df, lowering, solids)
    rng = np.random.default_rng(SEED)
    pts = np.concatenate([rng.uniform(blo, bhi, (n_uniform, 3)), surface_points(orc, blo, bhi, n_surface, rng)])
    return world, orc, lv, pts, np.r_[np.zeros(n_uniform, int), np.ones(len(pts) - n_uniform, int)]


def located(path, n_uniform=20000, n_surface=20000) -> dict:
    """Return lumen's side of the check on a detector file: the points and their kind, and per point the material,
    placement and instance of the whole world, the material of the scene as simulated, and the seconds taken."""
    t0 = time.time()
    df = io.read(path)
    world, orc, lv, pts, kind = probe_points(df, n_uniform, n_surface)
    t1 = time.time()
    o_mat, o_pv, inst = ours(orc, world, pts, df.volumes[df.world].material)
    t2 = time.time()
    sset = sensorsets.read(path)
    used = lowering.lower(df, detector=df.detector_volume, sensors=sset.is_sensor)  # as lumen.build.build lowers it
    u_mat, _, u_inst = ours(oracle.Oracle(used.scene), used, pts, "")
    meshes = {lv for lv, v in df.volumes.items() if v.solid and df.solids[v.solid].type == "tessellated"}
    return dict(df=df, lv=lv, pts=pts, kind=kind, n_uniform=n_uniform, mat=o_mat, pv=o_pv, inst=inst, used_mat=u_mat,
                used_inst=u_inst, mesh_pv={g4_strip(p.name) for p in df.placements if p.volume in meshes},
                detector_pv=detector_names(df)[0],
                seconds=dict(load=round(t1 - t0, 1), ours=round(t2 - t1, 1),
                             as_used=round(time.time() - t2, 1)))  # fmt: skip


def compare(lum, gdml, g4ref, out) -> dict:
    """Return lumen's side (``located``) against Geant4's on ``gdml``; write ``out/geometry.json`` and
    ``out/mismatches.npz``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pts, kind, n_uniform = lum["pts"], lum["kind"], lum["n_uniform"]
    o_mat, o_pv, inst = lum["mat"], lum["pv"], lum["inst"]
    g_mat, g_pv, g_dep, t_g4 = geant4_probe(g4ref, gdml, pts, str(out / "g4"))
    bad_m = o_mat != g_mat
    in_mesh = np.array([p in lum["mesh_pv"] for p in g_pv])
    both_in = (inst >= 0) & (g_dep > 0)
    other_pv = both_in & (o_pv != g_pv)
    surf = surfaces(lum["df"])
    unknown = frozenset({"?"})  # a placement the detector file does not name: its surfaces are not known to agree
    bad_p = other_pv & np.array([surf.get(a, unknown) != surf.get(b, unknown) for a, b in zip(o_pv, g_pv, strict=True)])
    name_only = other_pv & ~bad_p & ~bad_m
    i = int(np.argmax(name_only))  # one point of a different placement name alone: lumen's, Geant4's, the point (m)
    example = [str(o_pv[i]), str(g_pv[i]), [float(x) for x in pts[i]]] if name_only.any() else None
    used_in = lum["used_inst"] >= 0
    bad_u = used_in & (lum["used_mat"] != g_mat)
    names = lum.get("detector_pv")  # None: the detector volume is the world
    in_det = np.ones(len(pts), bool) if names is None else used_in | np.array([p in names for p in g_pv])
    bad = (bad_m | bad_p | bad_u) & ~in_mesh
    res = dict(detector=lum["df"].name, gdml=str(gdml), detector_volume=lum["lv"], points=int(len(pts)),
               uniform=n_uniform, surface=int(len(pts) - n_uniform), material_mismatch=int(bad_m.sum()),
               material_mismatch_uniform=int((bad_m & (kind == 0)).sum()),
               material_mismatch_surface=int((bad_m & (kind == 1)).sum()),
               material_mismatch_in_mesh=int((bad_m & in_mesh).sum()), placement_compared=int(both_in.sum()),
               placement_mismatch=int(bad_p.sum()), placement_name_only=int(name_only.sum()),
               placement_name_example=example,
               as_used_compared=int(used_in.sum()),
               as_used_mismatch=int(bad_u.sum()),
               mismatch_outside_meshes=int(bad.sum()), detector_points=int(in_det.sum()),
               mismatch_in_detector=int((bad & in_det).sum()), mismatch_outside_detector=int((bad & ~in_det).sum()),
               seconds=dict(lum["seconds"], g4=round(t_g4, 1)),
               material_pairs=Counter(f"{a} | g4 {b}" for a, b in zip(o_mat[bad_m], g_mat[bad_m], strict=True))
               .most_common(12),
               placement_pairs=Counter(f"{a} | g4 {b}" for a, b in zip(o_pv[bad_p], g_pv[bad_p], strict=True))
               .most_common(12))  # fmt: skip
    (out / "geometry.json").write_text(json.dumps(res, indent=1, default=str))
    np.savez(out / "mismatches.npz", points=pts, kind=kind, bad_material=bad_m, in_mesh=in_mesh, bad_placement=bad_p,
             bad_as_used=bad_u, in_detector=in_det)  # fmt: skip
    return res


def surfaces(df) -> dict:
    """Return {placement name (stripped as Geant4 strips it): frozenset of the optical surfaces at its points}: the
    skin surfaces of its logical volume and the border surfaces naming it on either side."""
    skins: dict = {}
    for k in df.skins:
        skins.setdefault(k.volume, set()).add(f"skin {k.surface}")
    borders: dict = {}
    for b in df.borders:
        for pv in (b.pv1, b.pv2):
            borders.setdefault(g4_strip(pv), set()).add(f"border {b.surface}")
    return {g4_strip(p.name): frozenset(skins.get(p.volume, set()) | borders.get(g4_strip(p.name), set()))
            for p in df.placements}  # fmt: skip


def check(path, gdml, g4ref, out, n_uniform=20000, n_surface=20000) -> dict:
    """Run the check on a detector file; return the result (also written to ``out/geometry.json``).

    ``g4ref``: the g4ref binary, or a ``Precomputed`` probe CSV (see the module docstring).
    """
    return compare(located(path, n_uniform, n_surface), gdml, g4ref, out)


KEEP = ("points", "detector_points", "mismatch_outside_detector", "material_mismatch", "material_mismatch_in_mesh",
        "placement_compared", "placement_mismatch", "placement_name_only", "placement_name_example", "as_used_compared",
        "as_used_mismatch", "seconds", "material_pairs", "placement_pairs")  # fmt: skip


def validate(name, *, detector=None, g4ref=None, extra=()) -> list:
    """Run the geometry check named ``name`` (a manifest entry); return its record rows (``lumen.compare.records``).

    One rule for every detector (``references.gated``'s): Geant4 on the overlap-free export of the detector file
    (``lumen.compare.ownership.export``, written here) gates, passing when every point in the detector volume (the
    module docstring) outside the opaque meshes agrees (100 %); Geant4 on the original GDML, the manifest's dataset
    (refused unless its sha256 is the one the detector file was converted from), is reported: where volumes really
    overlap, Geant4 places the shared region by its own navigation, lumen by its static rule.
    """
    import contextlib
    import tempfile

    from lumen.compare import ownership, recipes

    spec = references.spec("geometry", name, extra)
    if str(g4ref).endswith(".csv"):
        raise ValueError("the geometry check probes two GDMLs (the export and the original): give the g4ref binary")
    g4ref = g4ref or recipes.G4ref.binary()  # in the lumen-sim image: compiled from lumen's g4ref.cc once
    path = Path(detector or spec["detector"])  # a detector file's path (lumen.load takes a path only)
    want = io.read(path).provenance["source"]["sha256"]
    work = _env.cache_dir() / "validate" / "geometry"
    work.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        if spec.get("reference"):  # a GDML of a fixed product
            gdml, ref_name = references.product(spec["reference"], spec, extra) / spec["gdml"], spec["reference"]
        else:  # the GDML the package's detector is converted from (shipped, or fetched and checked)
            from lumen import api

            entry = stack.enter_context(api.package_detector(f"{spec['_package']}:{spec['detector']}"))
            gdml, ref_name = Path(entry.gdml), f"{spec['_package']}:{spec['detector']}"
        if io.sha256_file(gdml) != want:
            raise ValueError(f"{gdml} is not the GDML {path} was converted from ({want})")
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=work))
        exported, notes = ownership.export(str(path), Path(tmp) / "owned.gdml")
        lum = located(path)
        r_exp = compare(lum, exported.path, g4ref, Path(tmp) / "export")
        r_orig = compare(lum, gdml, g4ref, Path(tmp) / "original")
    rows = []
    for r, what, ref, passed in ((r_exp, "Geant4 on the overlap-free export", f"export sha256 {exported.sha256}",
                                  r_exp["mismatch_in_detector"] == 0),
                                 (r_orig, "Geant4 on the original GDML", ref_name, None)):  # fmt: skip
        bad = r["mismatch_in_detector"]
        extra_ = {k: r[k] for k in KEEP} | ({"export_notes": len(notes)} if passed is not None else {})
        rows.append(records.row("geometry", name, f"points in the detector volume located as {what} locates them "
                                "(outside opaque meshes)", 1.0 - bad / max(r["detector_points"], 1), passed=passed,
                                reference=ref, **extra_))  # fmt: skip
    return rows


def main(argv=None) -> int:
    """Run the check from the command line; exit 1 when any point in the detector volume disagrees outside the opaque
    meshes (the module docstring).

    A mesh (tessellated solid) is an opaque part that holds no point by design, so a point Geant4 places inside one
    is lumen's mother volume: those points are counted and listed, never a failure.
    """
    ap = argparse.ArgumentParser(prog="python -m lumen.compare geometry-file", description=__doc__.splitlines()[0])
    ap.add_argument("detector_file")
    ap.add_argument("--gdml", required=True, help="the GDML the detector file was converted from")
    ap.add_argument("--g4ref", help="the g4ref binary (Geant4 10.7.4; default: compiled in the lumen-sim image)")
    ap.add_argument("--write-points", help="write the probe points to this file (mm, for g4ref --probe) and exit")
    ap.add_argument("--probe-csv", help="Geant4's answers: the CSV of g4ref --probe run elsewhere on those points")
    ap.add_argument("--out", help="the result directory (required unless --write-points)")
    ap.add_argument("--uniform", type=int, default=20000, help="points drawn uniformly in the detector volume's box")
    ap.add_argument(
        "--surface", type=int, default=20000, help="points in pairs just inside and outside solids' surfaces"
    )
    a = ap.parse_args(argv)
    if a.write_points:
        from lumen.format import io

        write_points(probe_points(io.read(a.detector_file), a.uniform, a.surface)[3], a.write_points)
        return 0
    if (a.g4ref and a.probe_csv) or a.out is None:
        ap.error("give --out, and --g4ref or --probe-csv or neither (g4ref compiled in the lumen-sim image)")
    if a.probe_csv:
        g4ref = Precomputed(a.probe_csv)
    else:
        from lumen.compare import recipes

        g4ref = a.g4ref or recipes.G4ref.binary()
    res = check(a.detector_file, a.gdml, g4ref, a.out, a.uniform, a.surface)
    sys.stdout.write(json.dumps(res, indent=1, default=str) + "\n")
    return 1 if res["mismatch_in_detector"] else 0

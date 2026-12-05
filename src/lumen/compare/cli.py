"""``python -m lumen.compare``: the one command of the validation harness; a check writes its JSON record.

    python -m lumen.compare charge sk --detector-file sk.lumen [--out DIR]       # every check: --references MANIFEST
    python -m lumen.compare gradients sbnd [--[no-]reverse]
    python -m lumen.compare events sbnd_scint --package lumen_tpc                 # Geant4 events (lumen.compare.event)
    python -m lumen.compare geometry sk --g4ref BINARY                           # a manifest entry
    python -m lumen.compare geometry-file DET.lumen --gdml FILE --g4ref BINARY --out DIR   # lumen.compare.geometry
    python -m lumen.compare overlaps coinc_sib
    python -m lumen.compare report DIR [DIR ...] [--out docs/validation/report.md]
    python -m lumen.compare list                                                 # the checks every manifest lists
    python -m lumen.compare charge sk --package lumen_wc                         # a detector package's manifest
    python -m lumen.compare gate --package lumen_wc [sk ...] [--base v0.2.1]     # the MC gate: base against tree
    python -m lumen.compare mc run|compare|agree ...                             # its records (lumen.compare.mc)
    python -m lumen.compare export DET.lumen OUT.gdml                            # lumen.compare.ownership
    python -m lumen.compare reference list|build NAME --package lumen_wc         # lumen.compare.recipes

A check's name is a manifest entry (``lumen.compare.references``): lumen's own detectors, or a manifest given with
``--references`` or by a detector package (``--package PKG``: its ``REFERENCES``). Every check takes its own
flags only (``--help`` per check) and runs the entries named, or every entry of the check with ``--all`` (never by
default: an entry is a detector's run). Records go to ``--out`` (default ``./validation``), never into a reference
store. The exit status is 0 when some row passes and none fails
(``lumen.tools.stats.gate``: a check with nothing gated fails).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lumen.compare import charge, event, geometry, gradients, mc, overlaps, ownership, records, references, report
from lumen.compare.recipes import RecipeError
from lumen.tools import stats

CHECKS = ("charge", "events", "gradients", "geometry", "overlaps")


def _parser() -> argparse.ArgumentParser:
    """Return the parser of the manifest-driven commands: one sub-parser per check, each with its own flags only."""
    also = "also: gate, mc, export, reference, geometry-file (each with its own --help)"
    v = argparse.ArgumentParser(prog="python -m lumen.compare", description=__doc__.splitlines()[0], epilog=also)
    sub = v.add_subparsers(dest="check", required=True)

    def check(name, help_):
        c = sub.add_parser(name, help=help_)
        c.add_argument("names", nargs="*", help="manifest entries (`python -m lumen.compare list` lists them)")
        c.add_argument("--all", action="store_true", help="every entry of the check, in place of names")
        c.add_argument("--references", action="append", default=[], help="another reference manifest (JSON)")
        c.add_argument("--package", action="append", default=[],
                       help="a detector package whose manifest (REFERENCES) to read")  # fmt: skip
        c.add_argument("--out", help="the records' directory")
        return c

    c = check("charge", "charge per sensor against a reference run")
    c.add_argument("--detector-file", help="the path of the entry's detector file (lumen.load takes a path)")
    c.add_argument("--photons-factor", type=float, help="lumen's photons over the reference's")

    c = check("events", "Geant4 events' light against lumen's from their steps, per light")
    c.add_argument("--detector-file", help="the path of the entry's detector file (lumen.load takes a path)")
    c.add_argument("--samples", type=int, help="lumen's photons per source and event (default: the manifest's)")

    c = check("gradients", "the photon loop's derivatives against finite differences")
    c.add_argument("--detector-file", help="the path of the entry's detector file (lumen.load takes a path)")
    c.add_argument("--seeds", type=int, help="the independent runs (seeds) that give the errors")
    c.add_argument("--photons", type=int, help="photons per seed")
    c.add_argument("--reverse", action=argparse.BooleanOptionalAction,
                   help="also reverse mode (default: the manifest's)")  # fmt: skip
    c.add_argument("--only", help="comma-separated prefixes of the parameter families to check")
    c.add_argument("--shard", help="I/N, run the families j with j %% N == I (one job each, on many GPUs)")
    c.add_argument("--merge", action="store_true", help="merge the shards' records into the check's")

    c = check("geometry", "points located as Geant4 locates them, on the entry's GDML")
    c.add_argument("--detector-file", help="the path of the entry's detector file (lumen.load takes a path)")
    c.add_argument("--g4ref", help="the g4ref binary (Geant4 10.7.4; default: compiled in the lumen-sim image)")

    check("overlaps", "the overlap toys")

    r = sub.add_parser("report", help="write the report of the records in DIR [DIR ...]")
    r.add_argument("names", nargs="*", help="record files and directories (default: validation)")
    r.add_argument("--references", action="append", default=[], help="another reference manifest (JSON)")
    r.add_argument("--package", action="append", default=[], help="a detector package whose manifest to read")
    r.add_argument("--out", help="the report's file")

    li = sub.add_parser("list", help="the checks every manifest lists")
    li.add_argument("--references", action="append", default=[], help="another reference manifest (JSON)")
    li.add_argument("--package", action="append", default=[], help="a detector package whose manifest to read")
    li.set_defaults(names=[], out=None)
    return v


def _run(a, name):
    common = dict(extra=a.references)
    if a.check == "charge":
        return charge.check(name, detector=a.detector_file, photons_factor=a.photons_factor, **common)
    if a.check == "events":
        return event.check(name, detector=a.detector_file, samples=a.samples, **common)
    if a.check == "gradients":
        only = tuple(a.only.split(",")) if a.only else ()
        log = lambda s: sys.stderr.write(s + "\n")  # noqa: E731 -- one line per family, as it finishes
        shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None
        return gradients.check(name, detector=a.detector_file, photons=a.photons, seeds=a.seeds,
                               reverse=a.reverse, only=only, log=log, shard=shard, **common)  # fmt: skip
    if a.check == "geometry":
        return geometry.validate(name, detector=a.detector_file, g4ref=a.g4ref, **common)
    return overlaps.check(name, **common)


def validate(a) -> int:
    """Run a check or make the report (see the module docstring); return the exit status."""
    if a.check == "list":
        for c in CHECKS:
            sys.stdout.write(f"{c}: {' '.join(references.names(c, a.references))}\n")
        return 0
    if a.check == "report":
        path = report.write(records.read(a.names or ["validation"]), a.out or "validation/report.md")
        sys.stdout.write(f"{path}\n")
        return 0
    ok = True
    for name in references.names(a.check, a.references) if a.all else a.names:
        t0 = time.time()
        out, tag = a.out or "validation", f"{a.check}_{name}"
        if getattr(a, "merge", False):
            files = sorted(Path(out).glob(f"{tag}_shard*.json"))
            rows = gradients.merge(name, [records.read([f]) for f in files])
        else:
            try:
                rows = _run(a, name)
            except FileNotFoundError as e:  # no --detector-file and the entry's detector is not a file here
                if getattr(a, "detector_file", "") is not None:
                    raise
                det = references.spec(a.check, name, a.references)["detector"]
                pkg = (getattr(a, "package", None) or ["PACKAGE"])[0]
                fix = f'python -c \'import lumen; lumen.convert("{pkg}:{det}", out="{det}.lumen")\''
                raise SystemExit(
                    f"{a.check} {name}: {e}; convert it once, {fix}, and give --detector-file {det}.lumen"
                ) from None
            except references.ReferenceUnavailableError as e:  # a reference its user makes, not made: not a failure
                sys.stdout.write(f"{a.check} {name}: skipped: {e}\n")
                continue
            except (references.ReferenceStoreError, RecipeError) as e:  # an unknown name, a product missing
                # or changed, a Geant4 run outside lumen-sim's tool chain: a failure, stated in one line
                hint = " (or give --g4ref, a g4ref binary: tools/g4ref/build.sh)" if a.check == "geometry" else ""
                sys.stdout.write(f"{a.check} {name}: FAIL: {e}{hint}\n")
                ok = False
                continue
            if getattr(a, "shard", None):
                tag += "_shard{}of{}".format(*a.shard.split("/"))
        path = records.write(rows, out, tag, a.references)
        gated = [r for r in rows if r["pass"] is not None]
        bad = [r["quantity"] for r in gated if not r["pass"]]
        ok &= stats.gate(r["pass"] for r in rows)  # nothing gated fails: a check never passes on nothing
        failing = "; failing: " + ", ".join(bad[:8]) if bad else ""
        sys.stdout.write(f"{a.check} {name}: {len(gated) - len(bad)}/{len(gated)} pass ({time.time() - t0:.0f} s) -> "
                         f"{path}{failing}\n")  # fmt: skip
    return 0 if ok else 1


def package_references(packages) -> list:
    """Return the reference manifests of detector packages (each package's ``REFERENCES``), as paths."""
    import importlib

    out = []
    for p in packages:
        try:
            out.append(str(importlib.import_module(p).REFERENCES))
        except ModuleNotFoundError as e:
            raise SystemExit(f"--package {p}: {e}: install the package (its README), or put its src on "
                             "PYTHONPATH") from e  # fmt: skip
    return out


def _gate(argv) -> int:
    import os

    from lumen import _env

    if not _env.gate_parent():  # the coordinator holds no device: it runs again on the CPU, in place of this process
        os.execve(
            sys.executable, [sys.executable, "-m", "lumen.compare", "gate", *argv], _env.gate_parent_environment()
        )
    g = argparse.ArgumentParser(prog="python -m lumen.compare gate", description=mc.__doc__.splitlines()[0])
    g.add_argument("names", nargs="*", help="the package's mc entries (default: all)")
    g.add_argument("--package", required=True, help="the detector package (its REFERENCES and DETECTORS)")
    g.add_argument("--base", help="the base release, a ref of both lumen's and the package's clones "
                   "(default: lumen's latest release tag)")  # fmt: skip
    g.add_argument("--out", default="validation/mc", help="the photons, records and detector files (base/, work/)")
    g.add_argument("--envs", help="where the base's environment is installed (default: LUMEN_GATE_ENVS, else lumen's "
                   "cache root); a few GB, kept per commit")  # fmt: skip
    g.add_argument("--data", help="the package's data directory (default: LUMEN_DATA)")
    a = g.parse_args(argv)
    try:
        return mc.gate(a.package, a.names, base=a.base, out=a.out, envs=a.envs, data=a.data)
    except RuntimeError as e:  # the gate's own refusals ("gate: ..."): the message, not a traceback
        sys.stderr.write(f"{e}\n")
        return 1


def main(argv=None) -> int:
    """Run ``python -m lumen.compare`` (see the module docstring)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    head = argv[:1]
    if head == ["gate"]:
        return _gate(argv[1:])
    if head == ["mc"]:
        return mc.main(argv[1:])
    if head == ["reference"]:  # build the references the recipes describe (lumen.compare.recipes)
        from lumen.compare import recipes

        return recipes.main(argv[1:])
    if head == ["export"]:
        return ownership.main(argv[1:])
    if head == ["geometry-file"]:  # the check on a detector file and its GDML, not a manifest entry
        return geometry.main(argv[1:])
    v = _parser()
    a = v.parse_args(argv)
    if a.check in CHECKS and bool(a.names) == a.all:
        v.error(f"{a.check}: give the manifest entries to run (python -m lumen.compare list), or --all for every one")
    a.references = [*a.references, *package_references(a.package)]
    return validate(a)

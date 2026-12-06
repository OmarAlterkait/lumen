"""The reference manifest: which reference each check compares against, and where it lives.

    spec = references.spec("charge", "sk")          # the check's entry: its detector, reference id and settings
    ref = references.product(spec["reference"])     # the reference's directory: built from its recipe, or user-made

lumen's own manifest is ``lumen/compare/references.json``; any other is given by its path (``extra``: a detector
outside lumen is validated by the same commands with its own manifest of the same form, which may name its own store,
``"store"``). Nothing is downloaded: a reference is a recipe its user builds in the lumen-sim image
(``lumen.compare.recipes``: ``python -m lumen.compare reference build``), or a product marked ``"user_supplied"`` (its
value says how to make it), which its user makes with a tool lumen-sim does not hold into ``<store>/<id>/`` (the files
the entry names). The store is the manifest's, else ``LUMEN_DATA`` (else ``data`` under lumen's cache root,
``LUMEN_CACHE``). A manifest whose product is not user-supplied (one naming a ``url``, a release asset) is refused at
load. A reference not there yet (a recipe not built, a user-supplied product not made) raises
``ReferenceUnavailableError``, naming how to make it, and ``validate`` reports its check as skipped. A check never
writes its records into a store: ``inside_store`` tells the record writer where not to write.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from lumen import _env
from lumen.format.io import check_format

SCHEMA = "lumen-references/1"


class ReferenceStoreError(LookupError):
    """A check or reference the manifests do not list, or a manifest lumen cannot use."""


class ReferenceUnavailableError(ReferenceStoreError):
    """A reference its user makes, not made yet (a recipe not built, a user-supplied product missing): the check
    that reads it is skipped."""


def _read(path) -> dict:
    m = json.loads(Path(path).read_text())
    check_format(m.get("schema"), SCHEMA, path, "write the manifest again for this lumen")
    for pid, e in m.get("products", {}).items():
        if "url" in e or "user_supplied" not in e:
            raise ReferenceStoreError(
                f'{path}: product {pid!r} names a url or is not marked "user_supplied": '
                "references are built from recipes in the lumen-sim image (python -m "
                "lumen.compare reference build) or made by their user, never downloaded"
            )
    return m


def manifests(extra=()) -> list:
    """Return every manifest: lumen's, then the ``extra`` paths given."""
    return [_read(resources.files("lumen.compare") / "references.json")] + [_read(p) | {"_path": str(p)}
                                                                               for p in extra]  # fmt: skip


def spec(check: str, name: str, extra=()) -> dict:
    """Return the entry of ``check`` named ``name`` (a detector, or a reference such as "wcte_g4")."""
    found = [dict(e, _store=m.get("store"), _package=Path(m.get("_path", "lumen/references.json")).parent.name)
             for m in manifests(extra) for e in m["checks"].get(check, ()) if e["name"] == name]  # fmt: skip
    if not found:
        known = sorted({e["name"] for m in manifests(extra) for e in m["checks"].get(check, ())})
        raise ReferenceStoreError(f"no {check} check named {name!r}; the manifests list {known}")
    if len(found) > 1:  # a name is one entry across the manifests: none shadows another
        raise ReferenceStoreError(f"{len(found)} manifests name a {check} check {name!r}: rename one")
    return found[0]


REFERENCE_ENGINE = "g4ref"  # the producer of the references lumen follows: Geant4 10.7.4 on the same GDML, with
# g4ref's corrections (docs/howto/references.md, "What g4ref changes from Geant4 10.7.4")


def _entry(pid: str, extra=()) -> dict:
    """Return a product's manifest entry, or a recipe's as a product's (its producer: the tool, and the recipe of the
    same sources on the original GDML when it runs the export; ``lumen.compare.recipes``)."""
    from lumen.compare import recipes

    table = recipes.recipes(extra)
    if pid in table:
        r = table[pid]
        producer = {"binary": r["tool"], "recipe": pid}
        if r.get("geometry", "export") == "export" and "detector" in r:  # the overlap-free export of its detector
            producer["export"] = {"original": r["original"]} if r.get("original") else {}
        return {"producer": producer}
    return next((m["products"][pid] for m in manifests(extra) if pid in m.get("products", {})), {})


def followed(pid: str, extra=()) -> bool:
    """Return whether product ``pid`` comes from the reference engine lumen follows (``REFERENCE_ENGINE``)."""
    producer = _entry(pid, extra).get("producer")
    return isinstance(producer, dict) and producer.get("binary") == REFERENCE_ENGINE


def export(pid: str, extra=()) -> dict | None:
    """Return the export record of product ``pid`` when it is the reference engine on the overlap-free export of the
    detector's geometry (its producer's ``export``: ``lumen.compare.ownership``'s record, the export's sha256), else
    None."""
    rec = (_entry(pid, extra).get("producer") or {}).get("export") if followed(pid, extra) else None
    return rec if isinstance(rec, dict) else None


def original(pid: str, extra=()) -> str | None:
    """Return the product on the original GDML that export product ``pid`` pairs with (its export record's
    ``original``: the engine's run of the same sources on the GDML the detector file was converted from), or None: not
    an export, or an export written as the detector file is (nothing rewritten, no original run needed)."""
    rec = export(pid, extra)
    return rec.get("original") if rec else None


def gated(check: str, spec_: dict, extra=()) -> bool:
    """Return whether an entry's rows gate (pass or fail) or are reported only.

    One rule for every detector: the reference engine (``followed``) on the overlap-free export of the detector's
    geometry (``export``) gates, with or without a run on the original GDML (an export that rewrote nothing needs none).
    lumen resolves overlapping volumes statically (a volume proved inside a sibling
    owns the shared region, else the one placed first), and the export writes that resolution out, so Geant4
    navigates the geometry lumen simulates; on a GDML whose volumes really overlap Geant4's answer depends on the
    path a photon takes, so the engine on the original GDML is reported, never gated (the charge check shows
    G4(export) / G4(original), the overlap effect). Another simulation of the detector (an experiment's own software
    on another Geant4 build) gates where the detector has no reference from the engine on its export, and is
    otherwise a reported cross-check: where the two references differ, lumen follows the engine (ANNIE's WCSim on
    Geant4 10.1.3 loses 7 to 8 % of the light at its inner-structure frame against Geant4 10.7.4,
    docs/explanation/validation.md).
    """
    if followed(spec_["reference"], extra):
        return export(spec_["reference"], extra) is not None
    same = [e for m in manifests(extra) for e in m["checks"].get(check, ()) if e["detector"] == spec_["detector"]]
    return not any(export(e["reference"], extra) is not None for e in same)


def names(check: str, extra=()) -> list:
    """Return the names the manifests list for a check."""
    return [e["name"] for m in manifests(extra) for e in m["checks"].get(check, ())]


def store(spec_: dict | None = None) -> Path:
    """Return the store a spec's products live in: its manifest's, else ``LUMEN_DATA`` (``data`` under lumen's cache
    root when unset)."""
    return Path((spec_ or {}).get("_store") or _env.data_dir())


def build_commands(recipes, package: str, chunks: str) -> str:
    """Return the shell commands that build chunks ``chunks`` (e.g. "0-9") of a package's reference ``recipes`` in
    lumen's lumen-sim image, on CPUs, into this process's store (docs/howto/references.md; a later build without
    ``--chunks`` completes them): the image, both repositories at their releases, the build."""
    import importlib

    import lumen

    repo, version = package.replace("_", "-"), importlib.import_module(package).__version__
    return "\n".join([
        f"apptainer pull lumen-sim.sif docker://ghcr.io/omaralterkait/lumen-sim:{lumen.__version__}",
        f"git clone -q --branch v{lumen.__version__} https://github.com/OmarAlterkait/lumen.git",
        f"git clone -q --branch v{version} https://github.com/OmarAlterkait/{repo}.git",
        f"apptainer exec lumen-sim.sif env PYTHONPATH=lumen/src:{repo}/src LUMEN_DATA={store()} \\",
        f"    python -m lumen.compare reference build {' '.join(recipes)} --package {package} --chunks {chunks} \\",
        "    --jobs $(nproc)",
    ])  # fmt: skip


def product(pid: str, spec_: dict | None = None, extra=()) -> Path:
    """Return the directory of reference ``pid``: a recipe's build, or a user-supplied product's ``<store>/<id>/``."""
    from lumen.compare import recipes

    if pid in recipes.recipes(extra):  # a reference its user builds (python -m lumen.compare reference build)
        try:
            return recipes.built(pid, extra)
        except recipes.RecipeError as e:
            raise ReferenceStoreError(str(e)) from e
    entry = next((m["products"][pid] for m in manifests(extra) if pid in m.get("products", {})), None)
    if entry is None:
        raise ReferenceStoreError(f"no reference product or recipe {pid!r} in the manifests")
    d = store(spec_) / pid
    missing = [name for name in entry["files"] if not (d / name).is_file()]
    if missing:
        raise ReferenceUnavailableError(f"{pid}: a user-supplied reference, not in {d} (missing {missing}); "
                                        f"{entry['user_supplied']}")  # fmt: skip
    return d


def provenance(pid: str, extra=()) -> dict:
    """Return the manifest entry of a product (its producer, inputs and files), or a built recipe's MANIFEST.json."""
    from lumen.compare import recipes

    if pid in recipes.recipes(extra):
        return recipes.provenance(pid, extra)
    for m in manifests(extra):
        if pid in m.get("products", {}):
            return m["products"][pid]
    raise ReferenceStoreError(f"no reference product {pid!r} in the manifests")


def inside_store(path, extra=()) -> bool:
    """Return whether ``path`` lies inside a reference store (where a check never writes): ``store()``, or the store
    of lumen's manifest or of an ``extra`` one."""
    roots = {Path(m["store"]) for m in manifests(extra) if m.get("store")} | {store()}
    p = Path(path).resolve()
    return any(p == r.resolve() or r.resolve() in p.parents for r in roots)


__all__ = ["ReferenceStoreError", "ReferenceUnavailableError", "build_commands", "inside_store", "manifests", "names",
           "product", "spec", "store"]  # fmt: skip

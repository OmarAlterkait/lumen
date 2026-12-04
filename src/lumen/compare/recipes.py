"""Reference recipes: how each Geant4 (g4ref) and WCSim reference is made, so that whoever runs a check builds it.

    python -m lumen.compare reference list  [--package PKG]
    python -m lumen.compare reference build NAME [NAME ...] [--package PKG] [--jobs N] [--chunks A-B]

A manifest's ``recipes`` name each reference by what makes it: its ``tool`` (``g4ref``, lumen's Geant4 application,
compiled here on first use; or a tool a detector package provides, its ``REFERENCE_TOOLS``), its ``detector`` (the
package's ``DETECTORS`` entry), its ``geometry`` (``original``: the GDML that detector is converted from; ``export``:
the overlap-free GDML ``lumen.compare.ownership`` writes from the converted detector) and its ``sources`` (a source
config beside the manifest: ``x y z N E_eV`` per line, mm), or its ``events`` (a table beside the manifest,
``{"rows": [{name, particle, mev, vertex_m, direction, seed}, ...]}``, as ``tools/g4ref/events.py table`` writes it:
one particle-gun Geant4 event per row, with the tool's ``flags``, e.g. ``--cherenkov --scintillation``). The
manifest's ``recipe_defaults`` hold what its recipes share (the ``seed``; per tool its ``sensors`` rule and
``flags``); a recipe states only what differs.

A built reference lives in the store (``LUMEN_DATA``, else ``data`` under lumen's cache root) at
``references/<name>-<key>/``. The key is the sha256 (12 digits) of the recipe, the seed, the sha256 of every input file
(the GDML and the source config as run), the tool's own source (g4ref.cc; for a package's tool what it states) and
the parts of the tool chain the image records (``LUMEN_SIM_TOOLCHAIN``: lumen-sim's ``/opt/lumen-sim/toolchain.json``)
that the tool declares it uses (its ``uses``: g4ref Geant4 and the compiler; WCSim those, ROOT and its own source and
patches), never the image's digest, which moves with every lumen dependency. A changed input makes a new key; an
unchanged one finds the reference already built, and a change to one tool's build leaves the other's keys as they are.

A run is cut into chunks of ``CHUNK_EVENTS`` Geant4 events of ``EVENT`` photons; chunk k of N runs events k, k + N, ...
of every source, so any set of chunks is an unbiased sample of each source with its photons launched counted.
``--chunks`` runs a range of them (one task of a batch array each); a build that finds every chunk reduces them into
the reference, made read-only. A reference reduced from some of its chunks is usable (its MANIFEST.json lists them,
``complete`` false), with the statistics it has; the next build completes it.

An events recipe's chunk k is row k of its table: the tool's ``run_event`` (g4ref ``--gun`` with the row's particle,
energy, vertex, direction and seed, ``--events 1``) and ``lumen.compare.event.extract`` of that event, with the row in
its meta. Its reference holds ``events.json`` (the table) and ``<row name>.npz`` for every row run (the events the
``events`` check reads); a partial one is usable as a photon reference is.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import json
import multiprocessing
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path

import numpy as np

from lumen import _env
from lumen.compare import references
from lumen.units import MM_PER_M

EVENT = 1000  # photons per Geant4 event (g4ref --batch, WCSim's /gps/number)
CHUNK_EVENTS = 100  # Geant4 events per chunk
KEY_DIGITS = 12  # hexadecimal digits of a reference's key in its directory's name
CHUNK = re.compile(r"^chunk(\d+)_(?:hits\.npy|event\.npz)$")  # a chunk's last file: it is done


class RecipeError(LookupError):
    """A recipe the manifests do not list, or a build outside lumen-sim's tool chain (a reference not built yet is a
    ``references.ReferenceUnavailableError``)."""  # noqa: D205, D209


def sha256(path) -> str:
    """Return a file's sha256 (hex)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def recipes(extra=()) -> dict:
    """Return {name: recipe} of every manifest (``lumen.compare.references.manifests``), each with its defaults applied
    and ``_dir`` (the manifest's directory: its sources) and ``_package`` (the package whose detectors it names)."""  # noqa: D205, D209
    from lumen.compare import references

    out = {}
    for m in references.manifests(extra):
        d = Path(m.get("_path") or resources.files("lumen.compare") / "references.json").parent
        defaults = m.get("recipe_defaults", {})
        for name, r in m.get("recipes", {}).items():
            if name in out:
                raise RecipeError(f"two manifests name a recipe {name!r}: rename one")
            tool = defaults.get(r["tool"], {})
            where = {"_dir": str(d), "_package": d.name if m.get("_path") else "lumen", "_store": m.get("store")}
            out[name] = dict(seed=defaults.get("seed", 1), **tool) | r | where
    return out


def recipe(name: str, extra=()) -> dict:
    """Return the recipe named ``name``."""
    table = recipes(extra)
    if name not in table:
        raise RecipeError(f"no recipe {name!r}; the manifests list {sorted(table)}")
    return table[name]


def toolchain(uses=None) -> dict:
    """Return the tool chain lumen-sim records (``LUMEN_SIM_TOOLCHAIN``), or its parts ``uses`` names; refuse a build
    without one."""  # noqa: D205, D209
    path = _env.sim_toolchain()
    if path is None or not Path(path).is_file():
        raise RecipeError("a reference is built in the lumen-sim image (Geant4 10.7.4, ROOT, WCSim; docs/howto/"
                          "images.md): LUMEN_SIM_TOOLCHAIN names its toolchain.json")  # fmt: skip
    chain = json.loads(Path(path).read_text())
    if uses is None:
        return chain
    missing = [k for k in uses if k not in chain]
    if missing:
        raise RecipeError(f"{path}: no {missing} in the tool chain (it has {sorted(chain)})")
    return {k: chain[k] for k in uses}


# -- tools ---------------------------------------------------------------------------------------------------------


class G4ref:
    """lumen's Geant4 application (``g4ref.cc``, package data), compiled on first use against lumen-sim's Geant4."""

    source = resources.files("lumen.compare") / "g4ref.cc"
    uses = ("geant4", "compiler")  # the parts of lumen-sim's tool chain a g4ref run depends on

    @classmethod
    def identity(cls, r) -> dict:
        """Return what makes the tool's runs beside the tool chain: g4ref.cc's sha256."""
        return {"g4ref.cc": sha256(cls.source)}

    @classmethod
    def binary(cls) -> Path:
        """Return the g4ref binary for this lumen's g4ref.cc and the image's tool chain, compiling it once."""
        key = hashlib.sha256((sha256(cls.source) + _canon(toolchain(cls.uses))).encode()).hexdigest()[:KEY_DIGITS]
        exe = _env.cache_dir() / "g4ref" / key / "g4ref"
        if not exe.exists():
            exe.parent.mkdir(parents=True, exist_ok=True)
            tmp = exe.with_name(f".g4ref.{os.getpid()}")
            cflags = subprocess.run(["geant4-config", "--cflags"], capture_output=True, text=True, check=True).stdout
            libs = subprocess.run(["geant4-config", "--libs"], capture_output=True, text=True, check=True).stdout
            cflags = re.sub(r"-std=c\+\+\d+", "", cflags)
            subprocess.run(["g++", "-O2", "-std=c++17", *cflags.split(), "-Wno-shadow", "-o", str(tmp), str(cls.source),
                            *libs.split(), "-lxerces-c"], check=True)  # fmt: skip
            tmp.rename(exe)
        return exe

    @classmethod
    def run_chunk(cls, r, inputs, k, n, out) -> None:
        """Run chunk ``k`` of ``n`` of recipe ``r`` (``inputs``: {file name: path}) into ``out``."""
        pencil = {"G4REF_PENCIL": ",".join(str(v) for v in r["pencil"])} if r.get("pencil") else {}
        env = _env.tool_environment(**pencil)
        cmd = [str(cls.binary()), "--gdml", str(inputs["geometry.gdml"]), "--config", str(inputs["sources.cfg"]),
               "--sens-regex", r["sensors"], "--seed", str(r["seed"]), "--batch", str(EVENT), "--chunk", str(k),
               "--nchunks", str(n), "--out", str(out / f"chunk{k}"), *r.get("flags", [])]  # fmt: skip
        with open(out / f"chunk{k}.log", "w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)

    @classmethod
    def run_event(cls, r, inputs, row, out) -> None:
        """Run one row of recipe ``r``'s events table (``row``) as one particle-gun event into g4ref's files
        ``<out>_*`` (``out``: a path prefix), its output in ``<out>.log``."""  # noqa: D205, D209
        cmd = [str(cls.binary()), "--gdml", str(inputs["geometry.gdml"]), "--sens-regex", r["sensors"],
               "--gun", row["particle"], "--gun-mev", repr(float(row["mev"])), "--gun-pos", _mm(row["vertex_m"]),
               "--gun-dir", ",".join(repr(float(v)) for v in row["direction"]), "--events", "1",
               "--seed", str(row["seed"]), "--out", str(out), *r.get("flags", [])]  # fmt: skip
        with open(f"{out}.log", "w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=_env.tool_environment(), check=True)


def _mm(xyz_m) -> str:
    return ",".join(repr(float(v) * MM_PER_M) for v in xyz_m)


def tool(r):
    """Return a recipe's tool: lumen's g4ref, or the one its package lists in ``REFERENCE_TOOLS``. A tool declares the
    parts of lumen-sim's tool chain its runs depend on (``uses``), which alone go into its references' keys."""  # noqa: D205, D209
    if r["tool"] == "g4ref":
        return G4ref
    tools = getattr(importlib.import_module(r["_package"]), "REFERENCE_TOOLS", {})
    if r["tool"] not in tools:
        raise RecipeError(f"{r['_package']} provides no reference tool {r['tool']!r} (its REFERENCE_TOOLS: "
                          f"{sorted(tools)})")  # fmt: skip
    t = tools[r["tool"]]
    if not getattr(t, "uses", None):
        raise RecipeError(f"{r['_package']}'s reference tool {r['tool']!r} declares no ``uses`` (the tool chain parts "
                          "its runs depend on)")  # fmt: skip
    return t


# -- inputs, key, location ----------------------------------------------------------------------------------------


def store(r) -> Path:
    """Return the directory a recipe's references live in: ``<store>/references``."""
    return Path(r.get("_store") or _env.data_dir()) / "references"


def _stamp(r) -> str:
    """Return what a recipe's prepared inputs were written from: the recipe, lumen's version and the sha256 of the
    files beside the manifest it names (an edited source config or events table writes the inputs again)."""  # noqa: D205, D209
    import lumen

    files = {k: sha256(Path(r["_dir"]) / r[k]) for k in ("sources", "events", "gdml") if k in r}
    return _canon({k: v for k, v in r.items() if not k.startswith("_")} | {"lumen": lumen.__version__, "files": files})


def _geometry(name: str, r: dict, t: Path) -> None:
    """Write the GDML recipe ``r`` runs at ``t / "geometry.gdml"`` (and the export's record, ``export.json``)."""
    import lumen
    from lumen import api

    geometry = r.get("geometry", "export")
    if "gdml" in r and geometry == "original":  # a GDML of the manifest's own, run as it is
        shutil.copyfile(Path(r["_dir"]) / r["gdml"], t / "geometry.gdml")
    elif geometry == "original":
        with api.package_detector(f"{r['_package']}:{r['detector']}") as entry:
            if r.get("prepare"):  # a module function (src, out) writing the GDML Geant4 runs from the original
                mod, fn = r["prepare"].split(":")
                getattr(importlib.import_module(mod), fn)(entry.gdml, t / "geometry.gdml")
            else:
                shutil.copyfile(entry.gdml, t / "geometry.gdml")
    elif geometry == "export":
        from lumen.compare import ownership

        if "gdml" in r:  # a GDML of the manifest's own, converted by its recipe's ``convert`` (gdml, recipe)
            mod, fn = r["convert"].split(":")
            det = getattr(importlib.import_module(mod), fn)(Path(r["_dir"]) / r["gdml"], r)
        else:
            det = str(lumen.convert(f"{r['_package']}:{r['detector']}", t / "detector.lumen"))
        report, notes = ownership.export(det, t / "geometry.gdml")
        record = {"tool": "lumen.compare.ownership", "lumen": lumen.__version__, "notes": notes,
                  "lossless": bool(report.lossless)}  # fmt: skip
        (t / "export.json").write_text(json.dumps(record, indent=1))
        shutil.rmtree(t / "detector.lumen", ignore_errors=True)
    else:
        raise RecipeError(f"recipe {name!r}: geometry {geometry!r} (original or export)")


def prepare(name: str, extra=()) -> Path:
    """Write a recipe's inputs (the GDML it runs, its source config, the tool's own) into its inputs directory, once
    for this lumen; return the directory (``<store>/references/.inputs/<name>``)."""  # noqa: D205, D209
    r = recipe(name, extra)
    d = store(r) / ".inputs" / name
    if (d / "stamp.json").exists() and (d / "stamp.json").read_text() == _stamp(r):
        return d
    import tempfile

    d.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d.parent, prefix=f".{name}.") as tmp:
        t = Path(tmp)
        if "events" in r:
            shutil.copyfile(Path(r["_dir"]) / r["events"], t / "events.json")
        else:
            shutil.copyfile(Path(r["_dir"]) / r["sources"], t / "sources.cfg")
        _geometry(name, r, t)
        for k, p in (getattr(tool(r), "inputs", lambda r: {})(r) or {}).items():
            shutil.copyfile(p, t / k)
        (t / "stamp.json").write_text(_stamp(r))
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        try:
            t.rename(d)
        except OSError:  # another process placed it first (tasks of one array): theirs is used
            if not ((d / "stamp.json").exists() and (d / "stamp.json").read_text() == _stamp(r)):
                raise
        os.makedirs(tmp, exist_ok=True)  # TemporaryDirectory removes its own directory on exit
    return d


def _body(name: str, extra, inputs: Path) -> dict:
    """Return what a reference is made of but the tool chain: the recipe, its input files' sha256, the tool's source."""
    r = recipe(name, extra)
    files = {p.name: sha256(p) for p in sorted(inputs.iterdir()) if p.name not in ("stamp.json", "export.json")}
    return {"recipe": {k: v for k, v in r.items() if not k.startswith("_")}, "inputs": files,
            "tool": tool(r).identity(r)}  # fmt: skip


def _digest(body: dict, n: int | None = None) -> str:
    return hashlib.sha256(_canon(body).encode()).hexdigest()[:n]


def key(name: str, extra=(), inputs: Path | None = None) -> str:
    """Return a recipe's key (see the module docstring)."""
    used = toolchain(tool(recipe(name, extra)).uses)  # only the parts the tool uses
    return _digest(_body(name, extra, inputs or prepare(name, extra)) | {"toolchain": used}, KEY_DIGITS)


def nchunks(cfg: Path) -> int:
    """Return the chunks of a source config: ``CHUNK_EVENTS`` events of ``EVENT`` photons each."""
    n = np.loadtxt(cfg, comments="#", ndmin=2)[:, 3]
    events = int(np.sum(np.ceil(n / EVENT)))
    return max(1, -(-events // CHUNK_EVENTS))


def table(inputs: Path) -> list:
    """Return the rows of an events recipe's table (its inputs' ``events.json``)."""
    return json.loads((inputs / "events.json").read_text())["rows"]


def chunks_of(inputs: Path) -> int:
    """Return the chunks of a recipe's inputs: one per row of an events table, else ``nchunks`` of its sources."""
    return len(table(inputs)) if (inputs / "events.json").exists() else nchunks(inputs / "sources.cfg")


def location(name: str, extra=()) -> Path:
    """Return the directory of a recipe's reference (``<store>/references/<name>-<key>``), built or not."""
    return store(recipe(name, extra)) / f"{name}-{key(name, extra)}"


def _found(name: str, extra=()) -> list:
    """Return the references of a recipe in the store made from its present recipe, inputs and tool, whatever tool
    chain built them (a check outside lumen-sim finds them so), complete ones first, then by chunks done."""  # noqa: D205, D209
    r = recipe(name, extra)
    match = _digest(_body(name, extra, prepare(name, extra)))
    out = []
    for m in store(r).glob(f"{name}-*/MANIFEST.json"):
        d = json.loads(m.read_text())
        if d.get("match") == match:
            out.append((not d["complete"], -d["chunks"]["done"], m.parent))
    return [p for *_, p in sorted(out)]


def built(name: str, extra=()) -> Path:
    """Return a recipe's reference directory; refuse one not built (with the command that builds it).

    In lumen-sim, the one its key names; elsewhere (a check on a GPU, in the lumen image), the one made from the
    recipe's present inputs and tool, refusing a choice between complete ones of two tool chains.
    """
    if _env.sim_toolchain() is not None:
        d = location(name, extra)
        found = [d] if (d / "MANIFEST.json").exists() else []
    else:
        found = _found(name, extra)
        done = [p for p in found if json.loads((p / "MANIFEST.json").read_text())["complete"]]
        if len(done) > 1:
            raise RecipeError(f"reference {name}: {len(done)} built by different tool chains ({[p.name for p in done]})"
                              ": run where LUMEN_SIM_TOOLCHAIN names the one to use, or remove the others")  # fmt: skip
    if not found:
        r = recipe(name, extra)
        pkg = f" --package {r['_package']}" if r["_package"] != "lumen" else ""
        raise references.ReferenceUnavailableError(f"reference {name} is not built in {store(r)}: python -m "
                                                   f"lumen.compare reference build {name}{pkg} (in the lumen-sim "
                                                   "image; docs/howto/references.md)")  # fmt: skip
    return found[0]


def provenance(name: str, extra=()) -> dict:
    """Return a built reference's MANIFEST.json (its recipe, key, inputs, tool chain and files)."""
    return json.loads((built(name, extra) / "MANIFEST.json").read_text())


# -- build ---------------------------------------------------------------------------------------------------------


def _host() -> dict:
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else []
    cpu = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("model name")), platform.processor())
    return {"host": platform.node(), "cpu": cpu}


def _run_event(r, files, k, tmp) -> list:
    """Run row ``k`` of an events recipe's table with its tool's ``run_event`` and extract the event; return the files
    the reduction reads (the event, ``chunk<k>_event.npz``, and the tool's log, ``chunk<k>.log``, if it writes one)."""  # noqa: D205, D209
    from lumen.compare import event

    t = tool(r)
    if not hasattr(t, "run_event"):
        raise RecipeError(f"{r['tool']} runs no events (no run_event): an events recipe needs a tool that does")
    row = table(files["events.json"].parent)[k]
    t.run_event(r, files, row, tmp / f"chunk{k}")
    meta = dict(case=row["name"], particle=row["particle"], kinetic_energy_mev=row["mev"],
                position_mm=_mm(row["vertex_m"]), direction=",".join(map(str, row["direction"])),
                flags=r.get("flags", []))  # fmt: skip
    event.extract(tmp, tmp / f"chunk{k}_event.npz", chunk=k, meta=meta)
    return [p for p in (tmp / f"chunk{k}_event.npz", tmp / f"chunk{k}.log") if p.exists()]


def _run_one(name, extra, inputs, k, n, work) -> int:
    """Run chunk ``k`` in a scratch directory on the local disk (``TMPDIR``: a tool's own files, WCSim's ROOT files,
    never reach the store), then place what the reduction reads in ``work``, the hits (an event) last."""  # noqa: D205, D209
    import tempfile

    r = recipe(name, extra)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"lumen-{name}-chunk{k}-") as d:
        tmp, files = Path(d), {p.name: p for p in inputs.iterdir()}  # {input file name: path}
        if "events" in r:
            keep = _run_event(r, files, k, tmp)
        else:
            tool(r).run_chunk(r, files, k, n, tmp)
            _compact(tmp, k)
            keep = [p for p in tmp.iterdir() if re.match(rf"chunk{k}[._]", p.name)]
        (tmp / f"chunk{k}.json").write_text(json.dumps(_host() | {"seconds": round(time.time() - t0, 1)}))
        done = lambda p: bool(CHUNK.match(p.name))  # noqa: E731 -- the done file last: a chunk is done
        for p in sorted([*keep, tmp / f"chunk{k}.json"], key=done):
            if p.name.endswith("_sensors.csv"):  # a sensor table equal to an earlier chunk's: a hard link to it
                pool = work / ".sensors" / f"{sha256(p)}.csv"
                pool.parent.mkdir(exist_ok=True)
                if not pool.exists():
                    shutil.copyfile(p, pool.with_name(pool.name + f".{os.getpid()}"))
                    os.replace(pool.with_name(pool.name + f".{os.getpid()}"), pool)
                (work / p.name).unlink(missing_ok=True)
                try:
                    os.link(pool, work / p.name)
                except FileNotFoundError:  # another chunk replacing the same table at that moment: a copy then
                    shutil.copyfile(p, work / p.name)
            else:
                part = work / f".{p.name}.{os.getpid()}"
                shutil.copyfile(p, part)
                os.replace(part, work / p.name)
    return k


def _say(s: str) -> None:
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


def _compact(tmp: Path, k: int) -> None:
    """Keep what the reduction reads of a chunk: the hits' columns src, sensor, t, E (and wls), the sensor table, the
    summary."""  # noqa: D205, D209
    h = np.load(tmp / f"chunk{k}_hits.npy")
    cols = [c for c in ("src", "sensor", "t", "E", "wls") if c in h.dtype.names]
    out = np.zeros(len(h), [(c, h.dtype[c]) for c in cols])
    for c in cols:
        out[c] = h[c]
    np.save(tmp / f"chunk{k}_hits.npy", out)
    for p in tmp.glob(f"chunk{k}_totals.csv"):
        p.unlink()


def build(name: str, extra=(), chunks: range | None = None, jobs: int = 1, log=_say) -> Path:
    """Run a recipe's missing chunks (``chunks``: those of a range only) on ``jobs`` processes, then reduce what is
    there into its reference; return the reference's directory."""  # noqa: D205, D209
    inputs = prepare(name, extra)
    k_ = key(name, extra, inputs)
    out = store(recipe(name, extra)) / f"{name}-{k_}"
    if (out / "MANIFEST.json").exists() and json.loads((out / "MANIFEST.json").read_text()).get("complete"):
        log(f"{name}: built ({out})")
        return out
    n = chunks_of(inputs)
    work = out.with_name(out.name + ".chunks")
    work.mkdir(parents=True, exist_ok=True)
    todo = chunks if chunks is not None else range(n)
    want = [k for k in todo if k < n and not (work / f"chunk{k}_hits.npy").exists()]
    log(f"{name}: key {k_}, {n} chunks, running {len(want)} on {jobs} processes")
    ctx = multiprocessing.get_context("spawn")  # a fork of a process that imported JAX may deadlock
    with concurrent.futures.ProcessPoolExecutor(max(1, jobs), mp_context=ctx) as pool:
        runs = {pool.submit(_run_one, name, extra, inputs, k, n, work): k for k in want}
        failed = []
        for f in concurrent.futures.as_completed(runs):
            if f.exception() is None:
                log(f"{name}: chunk {f.result()} done")
            else:  # the others go on; a later build runs it again
                failed.append(runs[f])
                log(f"{name}: chunk {runs[f]} failed: {f.exception()}")
    out = reduce(name, extra, inputs, work, out)
    if failed:
        raise RecipeError(f"{name}: chunks {_ranges(sorted(failed))} failed (the others are reduced into {out})")
    return out


def _sensors(path: Path) -> dict:
    rows = [r.split(",") for r in path.read_text().splitlines()[1:]]
    return {int(r[0]): (r[1], r[2], tuple(float(v) for v in r[3:6])) for r in rows}


def _launched(summary: Path, out: dict) -> None:
    for ln in summary.read_text().splitlines():
        w = ln.split()
        if len(w) > 2 and w[0] == "source" and "launched" in w:  # "source s ... launched n"
            out[int(w[1])] = out.get(int(w[1]), 0) + int(float(w[w.index("launched") + 1]))


def reduce(name, extra, inputs: Path, work: Path, out: Path) -> Path:
    """Reduce a recipe's chunks into its reference: every chunk's hits on one sensor table (the chunks' tables joined
    by placement path), the photons launched per source, the source config, the GDML run; MANIFEST.json. An events
    recipe's: its events (``_reduce_events``)."""  # noqa: D205, D209
    files = sorted((p for p in work.iterdir() if CHUNK.match(p.name)), key=lambda p: int(CHUNK.match(p.name).group(1)))
    if not files:
        raise RecipeError(f"{name}: no chunk run yet ({work})")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    reduced = _reduce_events if (inputs / "events.json").exists() else _reduce_hits
    hits = reduced(files, inputs, tmp)
    hosts = {}
    for f in files:
        meta = work / f"chunk{CHUNK.match(f.name).group(1)}.json"
        hosts[int(CHUNK.match(f.name).group(1))] = json.loads(meta.read_text()) if meta.exists() else {}
    r = recipe(name, extra)
    done, n = sorted(hosts), chunks_of(inputs)
    manifest = {
        "recipe": name, "key": out.name.rsplit("-", 1)[1], "match": _digest(_body(name, extra, inputs)),
        "spec": {k: v for k, v in r.items() if not k.startswith("_")},
        "inputs": {p.name: sha256(p) for p in sorted(inputs.iterdir()) if p.name != "stamp.json"},
        "export": json.loads((inputs / "export.json").read_text()) if (inputs / "export.json").exists() else None,
        "tool": tool(r).identity(r), "toolchain": toolchain(), "image": _env.container(),
        "chunks": {"total": n, "done": len(done), "list": _ranges(done)}, "complete": len(done) == n,
        "hosts": sorted({h.get("cpu", "") for h in hosts.values()}),
        "cpu_seconds": round(sum(h.get("seconds", 0.0) for h in hosts.values()), 1),
        **hits, "files": {p.name: sha256(p) for p in sorted(tmp.iterdir())}, "reduced": time.strftime("%Y-%m-%d %H:%M"),
    }  # fmt: skip
    (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    if out.exists():  # an incomplete reference, replaced by one with more chunks
        shutil.rmtree(out)
    tmp.rename(out)
    if manifest["complete"]:
        for p in out.iterdir():
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        out.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        shutil.rmtree(work)
    return out


def _reduce_events(files, inputs: Path, tmp: Path) -> dict:
    """Place each event run (``chunk<k>_event.npz``) in ``tmp`` as ``<row name>.npz`` (a hard link where the store
    allows), with the table and the GDML run; return the hits in all."""  # noqa: D205, D209
    rows, hits = table(inputs), 0
    for f in files:
        dst = tmp / f"{rows[int(CHUNK.match(f.name).group(1))]['name']}.npz"
        try:
            os.link(f, dst)
        except OSError:
            shutil.copyfile(f, dst)
        with np.load(dst) as z:
            hits += len(z["hit_t"])
    for f in ("events.json", "geometry.gdml"):
        shutil.copyfile(inputs / f, tmp / f)
    return {"hits": hits, "events": len(files)}


def _reduce_hits(files, inputs: Path, tmp: Path) -> dict:
    """Join photon chunks' hits on one sensor table into ``tmp`` (``hits.npz``, ``sensors.csv``, ``launched.json``,
    the source config and the GDML run); return the hits and sensors in all."""  # noqa: D205, D209
    placed, rows, launched, cols, parsed = {}, [], {}, None, {}
    for f in files:
        base = str(f)[: -len("_hits.npy")]
        h = np.load(f)
        st = Path(base + "_sensors.csv").stat()
        sens = parsed.get((st.st_ino, st.st_size)) or parsed.setdefault(
            (st.st_ino, st.st_size), _sensors(Path(base + "_sensors.csv"))
        )
        lut = np.full(max(sens, default=0) + 1, -1, np.int64)
        for sid, (path, lv, centre) in sens.items():
            lut[sid] = placed.setdefault(path, (len(placed), lv, centre))[0]
        if len(h) and (np.any(h["sensor"] >= len(lut)) or np.any(lut[h["sensor"]] < 0)):
            raise RecipeError(f"{f}: a hit on a sensor its table does not list")
        cols = cols or [c for c in ("src", "t", "E", "wls") if c in h.dtype.names]
        rows.append({c: h[c] for c in cols} | {"sensor": lut[h["sensor"]] if len(h) else np.zeros(0, np.int64)})
        _launched(Path(base + "_summary.txt"), launched)
    cat = {c: np.concatenate([r[c] for r in rows]) for c in rows[0]}
    np.savez(tmp / "hits.npz", src=cat["src"].astype(np.int32), sensor=cat["sensor"].astype(np.int32),
             t=cat["t"].astype(np.float32), E=cat["E"].astype(np.float32),
             **({"wls": cat["wls"].astype(np.int8)} if "wls" in cat else {}))  # fmt: skip
    with open(tmp / "sensors.csv", "w") as f:
        f.write("sensor,path,lv,cx_mm,cy_mm,cz_mm\n")
        for path, (i, lv, c) in sorted(placed.items(), key=lambda kv: kv[1][0]):
            f.write(f"{i},{path},{lv},{c[0]!r},{c[1]!r},{c[2]!r}\n")
    nsrc = len(np.loadtxt(inputs / "sources.cfg", comments="#", ndmin=2))
    (tmp / "launched.json").write_text(json.dumps([launched.get(s, 0) for s in range(nsrc)]))
    for f in ("sources.cfg", "geometry.gdml"):
        shutil.copyfile(inputs / f, tmp / f)
    return {"hits": int(len(cat["t"])), "sensors": len(placed)}


def _ranges(ks) -> str:
    out, ks = [], list(ks)
    while ks:
        a = b = ks.pop(0)
        while ks and ks[0] == b + 1:
            b = ks.pop(0)
        out.append(f"{a}" if a == b else f"{a}-{b}")
    return ",".join(out)


def status(name: str, extra=()) -> str:
    """Return a recipe's state: built, k/N chunks, or missing (its inputs not prepared yet: unknown key)."""
    r = recipe(name, extra)
    d = store(r) / ".inputs" / name
    if not ((d / "stamp.json").exists() and (d / "stamp.json").read_text() == _stamp(r)):
        return "not prepared"
    try:
        m = json.loads((built(name, extra) / "MANIFEST.json").read_text())
        return "built" if m["complete"] else f"{m['chunks']['done']}/{m['chunks']['total']} chunks"
    except LookupError:  # not built, or built by two tool chains
        pass
    if _env.sim_toolchain() is None:
        return "missing"
    work = location(name, extra).with_name(f"{name}-{key(name, extra, d)}.chunks")
    k = len([p for p in work.iterdir() if CHUNK.match(p.name)]) if work.exists() else 0
    return f"{k}/{chunks_of(d)} chunks run" if k else "missing"


def _parse_chunks(s: str) -> range:
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def main(argv=None) -> int:
    """Run ``python -m lumen.compare reference list|build`` (see the module docstring)."""
    import argparse

    from lumen.compare.cli import package_references

    ap = argparse.ArgumentParser(prog="python -m lumen.compare reference", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("list", "build"):
        p = sub.add_parser(c)
        p.add_argument("names", nargs="*" if c == "list" else "+")
        p.add_argument("--package", action="append", default=[], help="a detector package whose manifest to read")
        p.add_argument("--references", action="append", default=[], help="another reference manifest (JSON)")
        if c == "build":
            p.add_argument("--jobs", type=int, default=1, help="chunks run at once (processes)")
            p.add_argument("--chunks", help="A-B: run these chunks only (one batch task each)")
    a = ap.parse_args(argv)
    extra = [*a.references, *package_references(a.package)]
    if a.cmd == "list":
        for name, r in recipes(extra).items():
            if not a.names or name in a.names:
                _say(f"{name:32s} {r['tool']:6s} {r.get('detector', '-'):12s} {status(name, extra)}")
        return 0
    for name in a.names:
        out = build(name, extra, _parse_chunks(a.chunks) if a.chunks else None, a.jobs)
        m = json.loads((out / "MANIFEST.json").read_text())
        sha = f", hits.npz sha256 {m['files']['hits.npz'][:16]}" if "hits.npz" in m["files"] else ""
        _say(f"{name}: {m['chunks']['done']}/{m['chunks']['total']} chunks, {m['hits']} hits{sha} -> {out}")
    return 0

"""The Monte Carlo gate: the working tree against a base ref, bit for bit, on the same GPU, photons and seeds.

A change that should not move results moves none of them.

    python -m lumen.compare gate --package PKG [NAME ...] [--base REF] [--out DIR] [--envs DIR]
    python -m lumen.compare mc run DET.lumen PHOTONS.npz OUT.npz --keys-from REF.npz [--seed0 0 --k 16 --n 65536]
        [--roulette EPS] [--speed exact|fast]
    python -m lumen.compare mc compare REF.npz OUT.npz          # exit 0 when every array is bitwise identical
    python -m lumen.compare mc agree REF.npz OUT.npz            # exit 0 when the arrays agree statistically

``gate`` runs every ``mc`` entry of a detector package's manifest (its ``REFERENCES``; the entries ``NAME``, else all)
twice, in one process tree on one device: under the base ref of lumen (``--base``, default the latest release tag of
the git checkout lumen runs from) and under the working tree. The base is installed from that commit with its own
pinned dependencies (its own tallymap and jax) into an isolated environment under ``--envs`` (default
``LUMEN_GATE_ENVS``, else lumen's cache root; kept per commit and reused; a few GB: point it at scratch space), with
its own caches. The package is the one installed here, on both sides. The photons are written once, by the working
tree (``gate_side.py photons``: the entry's gradients sources, 65,536 isotropic rows): both sides trace the same rows
on the same seeds. Each side converts the package's detector with its own lumen and writes its record
(``gate_side.py record``: per seed the arrivals and, for each of the entry's ``keys``, the forward derivative of the
arrivals along p -> p (1 - th) at th = 0) into OUT/base and OUT/work; then ``compare``: exit 0 when every record is
bitwise identical. A change meant to alter outputs fails the gate by design; it is validated by the Geant4 charge
check and the gradient check instead (``python -m lumen.compare charge|gradients``, docs/dev/validation.md).

The record holds ``keys``, ``primal`` (K, S), ``tangent`` (keys, K, S), ``names`` (the sensors in arrival order),
``n``, ``seed0`` and ``environment`` (JSON). ``mc run`` writes the same record from a detector file and a photon file
(``FromArrays``: fixed emission rows ``x, d, t, lam, w, er, ei``) with ``roulette`` (the step's ε: ``lumen.Controls``'
default unless the caller passes its own), for studies of one tree (fast against exact, other seeds).
``compare`` prints, per array, whether it is bitwise identical, how many cells differ and the totals' relative change
with its paired standard error. ``agree`` (two runs that should agree in expectation, not in bits: fast against exact,
or the same code on other seeds) tests every array with ``lumen.tools.stats.mean_test``, the comparisons' one test, on
``GROUPS`` groups of consecutive sensors and the total (paired on the same seeds, else independent), at ALPHA over the
record's arrays; paired, a difference within the runs' float32 rounding is no failure (the checks' one resolution,
``stats.FD_ROUNDING`` of each output, the floor of ``mean_test``: two builds on the same seeds may differ by
deterministic float32 offsets of a few ulp per vertex); an array without power is reported as such, never as agreement,
and the records agree when some array agrees and none differs (``stats.gate``).
A chi2 / ndf band over the groups would fail heavy tails:
MicroBooNE's LAr RAYLEIGH derivative, exact against exact on 512 + 512 seeds, gave a groups' mean z^2 of 1.55.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import lumen
from lumen.format.calibrations import Table
from lumen.sources.arrays import FromArrays
from lumen.tools import stats
from lumen.transport.step import Controls

SEEDS = 1 << 4  # the gate's record: 16 seeds (independent runs) ...
PHOTONS = 1 << 16  # ... of 65,536 photons each, the arrivals and a derivative per key on every one
GROUPS = 20  # sensor groups of ``agree`` (consecutive sensors in arrival order), as the gradient check's


def record(det, photons, keys, *, seed0: int = 0, k: int = SEEDS, n: int = PHOTONS, controls=None, jump=True,  # noqa: PLR0913 -- the gate's settings
           log=None) -> dict:  # fmt: skip
    """Return the gate's record of a loaded detector on a photon file (see the module docstring)."""
    import jax
    import jax.numpy as jnp

    ctl = controls if controls is not None else Controls()
    p = det.params()
    ph = np.load(photons)
    src = FromArrays(ph["x"], ph["d"], ph["t"], ph["lam"], ph["w"], polarisation=np.stack([ph["er"], ph["ei"]], 1))
    missing = [key for key in keys if key not in p]
    if missing:
        raise KeyError(f"the reference's keys are not this detector's: {missing}")
    prim, tan = [], [[] for _ in keys]
    t0 = time.time()
    for seed in range(seed0, seed0 + k):
        prim.append(np.asarray(lumen.simulate(det, src, p, samples=n, seed=seed, controls=ctl, _jump=jump).arrivals))
        for j, key in enumerate(keys):
            v0 = p[key]

            def f(th, key=key, v0=v0, seed=seed):
                if isinstance(v0, Table):
                    q = p.set(key, Table(jnp.asarray(v0.energy), jnp.asarray(v0.value) * (1.0 - th)))
                else:
                    q = p.set(key, jnp.asarray(v0, jnp.float32) * (1.0 - th))
                return lumen.simulate(det, src, q, samples=n, seed=seed, controls=ctl, _jump=jump).arrivals

            tan[j].append(np.asarray(jax.jvp(f, (jnp.float32(0.0),), (jnp.float32(1.0),))[1]))
        if log:
            log(f"seed {seed} done {time.time() - t0:.0f} s")
    return dict(keys=np.array(keys), primal=np.array(prim), tangent=np.array(tan).reshape(len(keys), k, -1), n=n,
                seed0=seed0, roulette=float(ctl.roulette), names=np.array(det.parts.optics.sensor_pvs))  # fmt: skip


def compare(ref: dict, new: dict) -> tuple[bool, list]:
    """Return (whether every array is bitwise identical, one line per array) of two records on the same seeds."""
    if list(ref["names"]) != list(new["names"]) or list(ref["keys"]) != list(new["keys"]):
        return False, ["the sensors or the keys differ"]
    lines, same = [], True
    pairs = [("arrivals", ref["primal"], new["primal"])]
    pairs += [(f"d/d({key})", ref["tangent"][i], new["tangent"][i]) for i, key in enumerate(ref["keys"])]
    for tag, x, y in pairs:
        eq = x.shape == y.shape and bool(np.array_equal(x, y))
        same &= eq
        tx, ty = x.sum(-1), y.sum(-1)  # per-seed totals
        rel = (ty.mean() - tx.mean()) / abs(tx.mean()) if tx.mean() else 0.0
        se = np.std(ty - tx, ddof=1) / np.sqrt(len(tx)) / abs(tx.mean()) if tx.mean() else 0.0
        nd = int(np.sum(x != y)) if x.shape == y.shape else x.size
        lines.append(f"{tag:60s} {'bitwise identical' if eq else 'DIFFERS'} ({nd} of {x.size} cells); total "
                     f"{tx.mean():.6g} -> {ty.mean():.6g}, rel {rel:+.3e} (paired sem {se:.1e})")  # fmt: skip
    return same, lines


def environment_changes(ref: dict, new: dict) -> list:
    """Return one line per environment entry (``records.environment``'s versions and device) that differs between two
    records (a record without one: none)."""  # noqa: D205, D209
    if "environment" not in ref or "environment" not in new:
        return []
    flat = lambda e: {**e.get("commits", {}), "gpu": e.get("gpu")} if "commits" in e else e  # noqa: E731
    a, b = flat(json.loads(str(ref["environment"]))), flat(json.loads(str(new["environment"])))
    return [f"environment {k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b))
            if k != "date" and a.get(k) != b.get(k)]  # fmt: skip


BY_DESIGN = (
    "the outputs differ between the base and the working tree. If the change is meant to alter outputs, this "
    "failure is by design: validate it with the Geant4 charge check and the gradient check (python -m "
    "lumen.compare charge|gradients NAME --package PKG; docs/dev/validation.md), not with this gate"
)


def _git(repo, *a) -> str:
    import subprocess

    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"gate: git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout.strip()


def base_commit(base: str | None):
    """Return (lumen's git checkout, the base ref's name, its commit): ``base``, else the latest release tag."""
    repo = Path(lumen.__file__).resolve().parents[2]
    if not (repo / ".git").exists():
        raise RuntimeError(f"gate: lumen runs from {Path(lumen.__file__).parent}, not from a git clone: the gate "
                           "compares a clone's working tree with a base ref; run it from a clone of lumen (pip install "
                           "-e, or PYTHONPATH at its src)")  # fmt: skip
    name = base or _git(repo, "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*")
    return repo, name, _git(repo, "rev-parse", "--verify", f"{name}^{{commit}}")


def _gpu_extra() -> bool:
    from importlib import metadata

    return any((d.metadata["Name"] or "").startswith("jax-cuda") for d in metadata.distributions())


def base_env(repo, commit: str, envs, log=print):
    """Return the python of an isolated environment holding lumen at ``commit`` with its own pinned dependencies.

    ``envs``/<commit 12>/: ``src`` (a ``git clone`` of the checkout at the commit: its version from git, as a user's
    install from git), ``venv`` (``pip install src[cuda]``; without ``[cuda]`` where this environment does not run JAX
    on CUDA) and ``cache`` (the base's own caches); made once, marked complete by ``READY``, reused after.
    """
    import shutil
    import subprocess

    d = Path(envs) / commit[:12]
    py = d / "venv" / "bin" / "python"
    if (d / "READY").exists():
        return py, d
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    t0 = time.time()
    log(f"gate: installing lumen {commit[:12]} with its pinned dependencies into {d}")
    src = d / "src"
    subprocess.run(["git", "clone", "-q", "--no-checkout", str(repo), str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "checkout", "-q", "--detach", commit], check=True)
    subprocess.run([sys.executable, "-m", "venv", str(d / "venv")], check=True, env=_isolated())
    spec = f"{src}[cuda]" if _gpu_extra() else str(src)
    pip = [str(py), "-m", "pip", "install", "-q", "--no-input", "--no-cache-dir", spec]
    r = subprocess.run(pip, env=_isolated(cache=d / "cache"), capture_output=True, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"gate: installing {commit[:12]} failed:\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    (d / "READY").write_text(f"{commit}\n")
    log(f"gate: installed in {time.time() - t0:.0f} s")
    return py, d
    if d.exists():
        shutil.rmtree(d)
    (d / "src").mkdir(parents=True)
    t0 = time.time()
    log(f"gate: installing lumen {commit[:12]} with its pinned dependencies into {d}")
    archive = subprocess.run(["git", "-C", str(repo), "archive", commit], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(d / "src")], input=archive, check=True)
    subprocess.run([sys.executable, "-m", "venv", str(d / "venv")], check=True, env=_isolated())
    spec = f"{d / 'src'}[cuda]" if _gpu_extra() else str(d / "src")
    pip = [str(py), "-m", "pip", "install", "-q", "--no-input", "--no-cache-dir", spec]
    # its version: the archive's .git_archival.txt (git describe at the commit), as installed from git
    r = subprocess.run(pip, env=_isolated(cache=d / "cache"), capture_output=True, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"gate: installing {commit[:12]} failed:\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    (d / "READY").write_text(f"{commit}\n")
    log(f"gate: installed in {time.time() - t0:.0f} s")
    return py, d


CACHES = ("LUMEN_CACHE", "TALLYMAP_CACHE", "TALLYMAP_CUDA_CACHE", "JAX_COMPILATION_CACHE_DIR", "CUDA_CACHE_PATH",
          "XDG_CACHE_HOME", "PIP_CACHE_DIR")  # fmt: skip


def _isolated(path=(), cache=None) -> dict:
    from lumen import _env

    return _env.child_environment(list(path), CACHES, cache)


def _run(cmd, env=None):
    import subprocess

    r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    return r.returncode, "\n".join((r.stdout + r.stderr).strip().splitlines()[-25:])


def _records(package, e, ph, out, sides, data, log, failed) -> dict:  # noqa: PLR0913 -- one entry's runs
    """Return {side: record} of one entry run on each side (a side that fails is named in ``failed``)."""
    name, keys, recs = e["name"], [str(x) for x in e["keys"]], {}
    for tag, cmd, env in sides:
        o = out / tag / f"{name}.npz"
        rc, msg = _run([*cmd, "record", package, e["detector"], str(ph), str(o), json.dumps(keys), str(SEEDS),
                        str(PHOTONS), str(out / tag / f"{name}.lumen"), *([data] if data else [])], env)  # fmt: skip
        log(msg.splitlines()[-1] if rc == 0 and msg else f"== {name} ({tag}) failed:\n{msg}")
        if rc:
            failed.append(f"{name} ({tag})")
            return recs
        recs[tag] = dict(np.load(o))
    return recs


def gate(package: str, names=(), *, base=None, out="validation/mc", envs=None, data=None, log=print) -> int:  # noqa: PLR0913
    """Run the gate of a detector package's ``mc`` entries (see the module docstring); return the exit status."""
    import importlib
    import shutil

    from lumen import _env
    from lumen.compare import references

    pkg = importlib.import_module(package)
    extra = [str(pkg.REFERENCES)]
    entries = [references.spec("mc", e, extra) for e in (names or references.names("mc", extra))]
    repo, base_name, commit = base_commit(base)
    work = _git(repo, "rev-parse", "HEAD") + ("+dirty" if _git(repo, "status", "--porcelain", "-uno") else "")
    envs = Path(envs) if envs else _env.gate_envs()
    out = Path(out).resolve()
    for side in ("base", "work"):
        (out / side).mkdir(parents=True, exist_ok=True)
    log(f"gate: {package}, base {base_name} ({commit[:12]}) against the working tree ({work[:12]}{work[40:]}), "
        f"{len(entries)} entries, {SEEDS} seeds x {PHOTONS} photons each; outputs in {out}")  # fmt: skip
    base_py, base_dir = base_env(repo, commit, envs, log)
    side = out / "gate_side.py"  # run by path from a directory of its own: nothing beside it to import
    shutil.copyfile(Path(__file__).with_name("gate_side.py"), side)
    pkg_path = Path(pkg.__file__).resolve().parents[1]  # the package's import root, given to the base as is
    here = [sys.executable, str(side)]
    there = [str(base_py), str(side)]
    base_envv = _isolated([pkg_path], cache=base_dir / "cache")

    same_all, failed = True, []
    for e in entries:
        name = e["name"]
        ph = out / f"{name}_photons.npz"
        rc, msg = _run([*here, "photons", package, e.get("sources", name), str(ph), str(PHOTONS), "0"],
                       _env.child_environment())  # fmt: skip
        if rc:
            raise RuntimeError(f"gate: the photons of {name} (working tree): {msg}")
        sides = (("base", there, base_envv), ("work", here, _env.child_environment()))
        recs = _records(package, e, ph, out, sides, data, log, failed)
        if len(recs) < 2:
            same_all = False
            continue
        same, lines = compare(recs["base"], recs["work"])
        same_all &= same
        log("\n".join([f"== {name}: {'bitwise identical' if same else 'DIFFERS'}", *environment_changes(recs["base"],
                                                                                                    recs["work"]),
                       *lines]))  # fmt: skip
    if failed:
        log(
            f"gate: FAILED to run {', '.join(failed)}: the base cannot run the package's detector as it is now "
            f"(an API or format the base does not have), or the run broke; see above. Choose another --base."
        )
    elif not same_all:
        log(f"gate: FAILED: {BY_DESIGN}")
    else:
        log(f"gate: passed: {len(entries)} entries bitwise identical to {base_name} ({commit[:12]})")
    return 0 if same_all and not failed else 1


def _groups(x, ng=GROUPS):
    idx = np.array_split(np.arange(x.shape[-1]), min(ng, x.shape[-1]))
    return np.concatenate([np.stack([x[..., i].sum(-1) for i in idx], -1), x.sum(-1, keepdims=True)], -1)


def agree(ref: dict, new: dict) -> tuple[bool, list]:
    """Return (whether every array agrees, one line per array) of two records (``mean_test``; see the docstring)."""
    if list(ref["names"]) != list(new["names"]) or list(ref["keys"]) != list(new["keys"]):
        return False, ["the sensors or the keys differ"]
    paired = int(ref["seed0"]) == int(new["seed0"]) and ref["primal"].shape == new["primal"].shape
    pairs = [("arrivals", ref["primal"], new["primal"])]
    pairs += [(f"d/d({key})", ref["tangent"][i], new["tangent"][i]) for i, key in enumerate(ref["keys"])]
    results, lines = [], []
    for tag, x, y in pairs:
        gx, gy = _groups(np.asarray(x, np.float64)), _groups(np.asarray(y, np.float64))
        floor = stats.FD_ROUNDING * np.maximum(abs(gx.mean(0)), abs(gy.mean(0))) if paired else None
        t = stats.mean_test(gx, gy, paired=paired, tests=len(pairs), floor=floor)
        results.append(t["passed"])
        verdict = "no power" if t["passed"] is None else "agrees" if t["passed"] else "DIFFERS"
        lines.append(f"{tag:60s} {verdict} (largest score {t['stat']:.2f} over {t['n']} outputs, p {t['p']:.3g} "
                     f"against {t['level']:.2g}; {'paired' if paired else 'independent'})")  # fmt: skip
    return stats.gate(results), lines


def main(argv=None) -> int:
    """Run ``python -m lumen.compare mc`` (see the module docstring); return the exit status."""
    ap = argparse.ArgumentParser(prog="python -m lumen.compare mc", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="write a detector's record")
    r.add_argument("det")
    r.add_argument("photons")
    r.add_argument("out")
    r.add_argument("--keys-from", required=True, help="the reference record whose keys to differentiate")
    r.add_argument("--seed0", type=int, default=0)
    r.add_argument("--k", type=int, default=SEEDS)
    r.add_argument("--n", type=int, default=PHOTONS)
    r.add_argument("--roulette", type=float, help="the step's roulette ε (default: lumen.Controls' own)")
    r.add_argument("--speed", default="fast", choices=("fast", "exact"),
                   help="exact: the plain Rayleigh walk instead of the diffusion jump (validation)")  # fmt: skip
    for name, what in (("compare", "compare a record with its reference, bit for bit"),
                       ("agree", "test two records' agreement in expectation (fast or other seeds)")):  # fmt: skip
        c = sub.add_parser(name, help=what)
        c.add_argument("ref")
        c.add_argument("new")
    a = ap.parse_args(argv)
    if a.command == "run":
        from lumen.compare import records

        keys = [str(x) for x in np.load(a.keys_from)["keys"]]
        ctl = None if a.roulette is None else lumen.Controls(roulette=a.roulette)
        out = record(lumen.load(a.det), a.photons, keys, seed0=a.seed0, k=a.k, n=a.n, controls=ctl,
                     jump=a.speed == "fast", log=lambda s: sys.stdout.write(s + "\n"))  # fmt: skip
        np.savez(a.out, **out, environment=json.dumps(records.environment()))
        sys.stdout.write(f"wrote {a.out}\n")
        return 0
    ref, new = dict(np.load(a.ref)), dict(np.load(a.new))
    ok, lines = (agree if a.command == "agree" else compare)(ref, new)
    sys.stdout.write("\n".join([*environment_changes(ref, new), *lines]) + "\n")
    return 0 if ok else 1

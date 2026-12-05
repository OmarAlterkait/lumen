"""One side of the MC gate: run by path, in the base ref's environment and in the working tree's, never imported there.

    python -I gate_side.py SIDE photons PACKAGE NAME OUT.npz N SEED            # the working tree only: the photons
    python -I gate_side.py SIDE record PACKAGE DETECTOR PHOTONS.npz OUT.npz KEYS_JSON K N DET_OUT [DATA]

SIDE (JSON) is the side's import path, put first on ``sys.path``, and ``expect``: {module: the directory it must be
imported from} (lumen's and the package's trees, ``lumen.compare.mc.sides``). A module imported from anywhere else
(another installation shadowing the side's tree) is refused before anything runs: a side runs its own trees or nothing.

``photons`` writes fixed emission rows of the package's gradients entry NAME (its ``sources``, about its ``volume``'s
box centre when named, at its ``wavelength``): N isotropic, unpolarised photons at t = 0, each row's point drawn
uniformly among them, from ``jax.random.key(SEED)`` (``lumen.compare.photons``). Both sides then read the same rows.

``record`` converts the package's DETECTOR with the lumen it runs under (``lumen.convert("PACKAGE:DETECTOR")``, into
DET_OUT), and writes the gate's record: per seed 0 .. K - 1 the arrivals of ``lumen.simulate`` on the photon file
(``FromArrays``; N photons, the default controls and loop, as production runs) and, for each key, the forward
derivative of the arrivals along p -> p (1 - th) at th = 0; with the sensor names, the keys and the run's environment.
It uses only lumen's public API (``convert``, ``load``, ``simulate``, ``Params.set``, ``FromArrays``, ``Table``), so
the same file runs under the base release and the working tree: whatever differs between the two records is lumen's.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np


def imports(side: dict) -> None:
    """Put the side's import path first and refuse a module of ``expect`` imported from outside its directory."""
    import importlib
    from pathlib import Path

    sys.path[:0] = side["path"]
    for name, where in side["expect"].items():
        f = Path(importlib.import_module(name).__file__).resolve()
        if not f.is_relative_to(Path(where).resolve()):
            raise SystemExit(f"gate_side: {name} is imported from {f.parent}, not from this side's {where}: refused "
                             "(another installation shadows the side's tree)")  # fmt: skip


def environment(package=None) -> dict:
    """Return what the record depends on beyond its inputs: lumen, the package, tallymap (versions and paths), jax, the
    device."""
    import importlib

    import jax

    import lumen

    try:
        import tallymap

        tm = (getattr(tallymap, "__version__", "?"), str(getattr(tallymap, "__file__", "?")))
    except ImportError:
        tm = ("none", "")
    dev = jax.devices()[0]
    pkg = importlib.import_module(package) if package else None
    named = {package: getattr(pkg, "__version__", "?"), f"{package}_file": pkg.__file__} if pkg else {}
    return dict(lumen=lumen.__version__, lumen_file=lumen.__file__, **named, tallymap=tm[0], tallymap_file=tm[1],
                jax=jax.__version__, device=getattr(dev, "device_kind", dev.platform), python=sys.version.split()[0],
                date=time.strftime("%Y-%m-%d %H:%M"))  # fmt: skip


def photons(package, name, out, n, seed) -> None:
    """Write the gate's photon file of the package's gradients entry ``name`` (see the module docstring)."""
    import importlib

    import jax

    import lumen
    from lumen.compare import photons as ph
    from lumen.compare import references

    extra = [str(importlib.import_module(package).REFERENCES)]
    spec = references.spec("gradients", name, extra)
    with_det = "volume" in spec
    det = (
        lumen.load(lumen.convert(f"{package}:{spec['detector']}", out=f"{out}.lumen", overwrite=True))
        if with_det
        else None
    )
    pts = ph.source_points(ph.setup(det), spec) if with_det else np.asarray(spec["sources"], np.float64).reshape(-1, 3)
    k_pick, k_emit = jax.random.split(jax.random.key(int(seed)))
    pick = np.asarray(jax.random.randint(k_pick, (int(n),), 0, len(pts)))
    rows = ph.isotropic(np.asarray(pts, np.float32)[pick], float(spec["wavelength"]), k_emit)
    pol = np.asarray(rows.pol, np.float32)
    np.savez(out, x=np.asarray(rows.x, np.float32), d=np.asarray(rows.d, np.float32), t=np.asarray(rows.t, np.float32),
             lam=np.asarray(rows.lam, np.float32), w=np.asarray(rows.w, np.float32), er=pol[:, 0], ei=pol[:, 1],
             seed=int(seed), entry=name)  # fmt: skip


def record(package, detector, photon_file, out, keys, k, n, det_out, data=None) -> None:  # noqa: PLR0913 -- the gate's inputs
    """Write the gate's record of the package's detector (see the module docstring)."""
    import jax
    import jax.numpy as jnp

    import lumen
    from lumen.format.calibrations import Table
    from lumen.sources.arrays import FromArrays

    t0 = time.time()
    det = lumen.load(lumen.convert(f"{package}:{detector}", out=det_out, data=data, overwrite=True))
    p = det.params()
    missing = [key for key in keys if key not in p]
    if missing:
        raise KeyError(f"gate: {detector} has no parameters {missing} under lumen {lumen.__version__}")
    z = np.load(photon_file)
    src = FromArrays(z["x"], z["d"], z["t"], z["lam"], z["w"], polarisation=np.stack([z["er"], z["ei"]], 1))
    prim, tan = [], [[] for _ in keys]
    for seed in range(k):
        prim.append(np.asarray(lumen.simulate(det, src, p, samples=n, seed=seed).arrivals))
        for j, key in enumerate(keys):
            v0 = p[key]

            def f(th, key=key, v0=v0, seed=seed):
                if isinstance(v0, Table):
                    q = p.set(key, Table(jnp.asarray(v0.energy), jnp.asarray(v0.value) * (1.0 - th)))
                else:
                    q = p.set(key, jnp.asarray(v0, jnp.float32) * (1.0 - th))
                return lumen.simulate(det, src, q, samples=n, seed=seed).arrivals

            tan[j].append(np.asarray(jax.jvp(f, (jnp.float32(0.0),), (jnp.float32(1.0),))[1]))
    np.savez(out, keys=np.array(keys), primal=np.array(prim), tangent=np.array(tan).reshape(len(keys), k, -1), n=n,
             seed0=0, names=np.array(det.parts.optics.sensor_pvs),
             environment=json.dumps(environment(package)))  # fmt: skip
    sys.stdout.write(f"{detector}: {k} seeds x {n} photons, {len(keys)} keys in {time.time() - t0:.0f} s -> {out}\n")


def main(argv) -> int:
    """Run one side (see the module docstring)."""
    side, mode, *a = argv
    imports(json.loads(side))
    if mode == "photons":
        photons(a[0], a[1], a[2], *(int(x) for x in a[3:5]))
    elif mode == "record":
        record(a[0], a[1], a[2], a[3], json.loads(a[4]), int(a[5]), int(a[6]), a[7], a[8] if len(a) > 8 else None)
    else:
        raise SystemExit(f"gate_side: unknown mode {mode!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

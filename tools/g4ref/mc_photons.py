"""Write an MC-gate photon file and its keys: fixed emission rows of a detector's gradient sources.

    python tools/g4ref/mc_photons.py PACKAGE NAME DET.lumen OUT_DIR --keys KEY [KEY ...] [--n 65536 --seed 0]

The rows are isotropic, unpolarised photons at t = 0 (``lumen.compare.photons.isotropic``) from the points of the
package's gradients entry NAME (its ``sources``, about its ``volume``'s box centre when named, at its ``wavelength``),
each row's point drawn uniformly among them, from ``jax.random.key(seed)``. Writes OUT_DIR/NAME_photons.npz (``x, d,
t, lam, w, er, ei``, the fields ``lumen.compare.mc`` reads, with the ``key``, ``first_id`` and ``detector``) and
OUT_DIR/NAME_keys.npz (``keys``: the family keys a first record differentiates, ``mc run --keys-from``).
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import jax
import numpy as np

import lumen
from lumen.compare import photons, references


def main(argv=None) -> int:
    """Write the photon file and the keys file (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package")
    ap.add_argument("name")
    ap.add_argument("det")
    ap.add_argument("out")
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    extra = [str(importlib.import_module(a.package).REFERENCES)]
    spec = references.spec("gradients", a.name, extra)
    det = lumen.load(a.det)
    missing = [k for k in a.keys if k not in det.params()]
    if missing:
        raise SystemExit(f"{a.det}: no parameters {missing}")
    pts = photons.source_points(photons.setup(det), spec)
    key = jax.random.key(a.seed)
    k_pick, k_emit = jax.random.split(key)
    pick = np.asarray(jax.random.randint(k_pick, (a.n,), 0, len(pts)))
    x = np.asarray(pts, np.float32)[pick]
    ph = photons.isotropic(x, float(spec["wavelength"]), k_emit)
    pol = np.asarray(ph.pol, np.float32)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{a.name}_photons.npz", key=np.asarray(jax.random.key_data(key)), first_id=np.int64(0),
             detector=np.str_(a.name), x=np.asarray(ph.x, np.float32), d=np.asarray(ph.d, np.float32),
             t=np.asarray(ph.t, np.float32), lam=np.asarray(ph.lam, np.float32), w=np.asarray(ph.w, np.float32),
             er=pol[:, 0], ei=pol[:, 1])  # fmt: skip
    np.savez(out / f"{a.name}_keys.npz", keys=np.array(a.keys))
    print(f"{a.name}: {a.n} rows from {len(pts)} points at {spec['wavelength']} nm -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

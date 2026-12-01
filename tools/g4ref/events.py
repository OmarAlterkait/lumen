"""The events table of an events recipe (``lumen.compare.recipes``): particle-gun events at vertices and directions
drawn uniformly in a fiducial region.

    python tools/g4ref/events.py table OUT --name sk --particle mu- --mev 600 --n 100 --seed 1 \
        --region cylinder:z,14.9,-16.1,16.1          # or box:x0,x1,y0,y1,z0,z1 (m)

``table`` writes OUT/events.json (adding to the rows there): one row per event (its name, particle, energy, vertex m,
unit direction, seed), reproducible from ``--seed``. An events recipe names the table (its ``events``); ``python -m
lumen.compare reference build`` runs each row as one g4ref ``--gun`` event with the recipe's flags and extracts it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _region(spec: str, n: int, rng) -> np.ndarray:
    kind, _, args = spec.partition(":")
    v = args.split(",")
    if kind == "box":
        lo, hi = np.array(v[0::2], float), np.array(v[1::2], float)
        return lo + (hi - lo) * rng.uniform(size=(n, 3))
    if kind == "cylinder":  # axis, radius, low, high (m)
        k, (r, a, b) = "xyz".index(v[0]), map(float, v[1:])
        rr, f = r * np.sqrt(rng.uniform(size=n)), rng.uniform(0, 2 * np.pi, n)
        out = np.empty((n, 3))
        out[:, k] = rng.uniform(a, b, n)
        out[:, (k + 1) % 3], out[:, (k + 2) % 3] = rr * np.cos(f), rr * np.sin(f)
        return out
    raise SystemExit(f"region {spec!r}: box:x0,x1,y0,y1,z0,z1 or cylinder:axis,radius,low,high (m)")


def table(a):
    rng = np.random.default_rng(a.seed)
    pos = _region(a.region, a.n, rng)
    d = rng.normal(size=(a.n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rows = [dict(name=f"{a.name}_{a.particle.strip('+-')}{a.mev:g}_{i:03d}", particle=a.particle, mev=a.mev,
                 vertex_m=[round(float(x), 6) for x in p], direction=[round(float(x), 9) for x in u],
                 seed=int(a.seed) * 100000 + i) for i, (p, u) in enumerate(zip(pos, d, strict=True))]  # fmt: skip
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "events.json"
    old = json.loads(f.read_text()) if f.exists() else {"rows": []}
    names = {r["name"] for r in old["rows"]}
    old["rows"] += [r for r in rows if r["name"] not in names]
    old.setdefault("regions", {})[f"{a.name} {a.particle} {a.mev:g}"] = a.region
    f.write_text(json.dumps(old, indent=1))
    print(f"{f}: {len(old['rows'])} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("out")
    t.add_argument("--name", required=True)
    t.add_argument("--particle", required=True)
    t.add_argument("--mev", type=float, required=True)
    t.add_argument("--n", type=int, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--region", required=True)
    table(ap.parse_args())


if __name__ == "__main__":
    main()

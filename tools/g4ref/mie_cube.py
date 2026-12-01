"""Maintainer script: the Geant4 reference of the detector-scale Mie cubes (tests/physics/test_mie_cube.py).

    singularity exec -B <binds> <Geant4 10.7.4 image> python3 tools/g4ref/mie_cube.py G4REF WORKDIR [PHOTONS]

For each case's GDML in tests/data/g4ref_mie_cube (a 10 m cube of a Mie-scattering, absorbing liquid closed by six
sensor slabs ``volS_*``): g4ref (build.sh) runs a pencil beam along +x (G4REF_PENCIL) from SOURCE_MM at E_EV in
CHUNKS parallel chunks (``--no-rayleigh --no-wls``; the cases have neither), then the hits are reduced per sensor
placement to (hits, sum t, sum t^2) and written with the run's provenance to tests/data/g4ref_mie_cube/cube.json
(the chunks' hit files are deleted).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "g4ref_mie_cube"
CASES = ("mieA", "mieW")
SOURCE_MM, E_EV, PENCIL = (-3000.0, 500.0, 0.0), 2.95, "1,0,0"
SEED, CHUNKS, BATCH = 21, 4, 10000
FLAGS = ["--no-rayleigh", "--no-wls"]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_case(g4ref: Path, work: Path, case: str, photons: int) -> dict:
    d = work / case
    d.mkdir(parents=True, exist_ok=True)
    cfg = d / "src.cfg"
    cfg.write_text(" ".join(f"{v:g}" for v in SOURCE_MM) + f" {photons} {E_EV}\n")
    gdml = DATA / f"{case}.gdml"
    procs = [subprocess.Popen([str(g4ref), "--gdml", str(gdml), "--config", str(cfg), "--sens-regex", "^volS",
                               "--seed", str(SEED), "--batch", str(BATCH), "--chunk", str(k), "--nchunks", str(CHUNKS),
                               *FLAGS, "--out", str(d / f"chunk{k}")], stdout=open(d / f"chunk{k}.log", "w"),
                              stderr=subprocess.STDOUT, env=os.environ | {"G4REF_PENCIL": PENCIL})
             for k in range(CHUNKS)]  # fmt: skip
    if any(p.wait() for p in procs):
        raise SystemExit(f"{case}: a g4ref chunk failed (see {d}/chunk*.log)")
    launched, geant4, sensors = 0, None, {}
    for k in range(CHUNKS):
        for ln in (d / f"chunk{k}_summary.txt").read_text().splitlines():
            w = ln.split()
            if w and w[0] == "geant4":
                geant4 = ln.split("$Name:")[-1].strip(" $")
            if len(w) > 2 and w[0] == "source" and "launched" in w:
                launched += int(w[w.index("launched") + 1])
        rows = [r.split(",") for r in (d / f"chunk{k}_sensors.csv").read_text().splitlines()[1:]]
        pv = {int(r[0]): r[1].rstrip("/").rsplit("/", 1)[-1].split(":")[0] for r in rows}
        h = np.load(d / f"chunk{k}_hits.npy")
        for i, name in pv.items():
            t = h["t"][h["sensor"] == i].astype(np.float64)
            s = sensors.setdefault(name, {"hits": 0, "t_sum": 0.0, "t2_sum": 0.0})
            s["hits"] += int(len(t))
            s["t_sum"] += float(t.sum())
            s["t2_sum"] += float((t * t).sum())
        (d / f"chunk{k}_hits.npy").unlink()
    return dict(gdml_sha256=sha(gdml), geant4=geant4, launched=launched, sensors=dict(sorted(sensors.items())))


def main():
    g4ref, work = Path(sys.argv[1]), Path(sys.argv[2])
    photons = int(float(sys.argv[3])) if len(sys.argv) > 3 else 16_000_000
    out = dict(producer="tools/g4ref/mie_cube.py", g4ref_sha256=sha(g4ref), g4ref_source="tools/g4ref/g4ref.cc",
               source_mm=list(SOURCE_MM), energy_ev=E_EV, pencil=PENCIL, seed=SEED, chunks=CHUNKS, batch=BATCH,
               sens_regex="^volS", flags=FLAGS, photons=photons,
               cases={c: run_case(g4ref, work, c, photons) for c in CASES})  # fmt: skip
    (DATA / "cube.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({c: {k: v for k, v in r.items() if k != "sensors"} for c, r in out["cases"].items()}, indent=1))


if __name__ == "__main__":
    main()

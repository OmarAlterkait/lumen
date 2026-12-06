"""The lists tools/validation/reports.sh runs, from both families' manifests (lumen.compare.references).

    python tasks.py OUT [DETECTOR ...]

OUT/tasks.txt: IMAGE CHECK PACKAGE FAMILY NAME DETECTOR ROLE, every check entry (only the DETECTORs' when given).
ROLE is "reported" for an entry whose reference is reported only, never gated (references.gated), else "gated".
OUT/detectors.txt: PACKAGE DETECTOR, each detector the tasks read (converted once). OUT/recipes.txt: PACKAGE
RECIPE, each recipe of a reference the tasks read and of the run on the original geometry it pairs with
(references.original); a reference that is no recipe (a user-supplied product) is not built.
"""

import importlib
import sys
from pathlib import Path

from lumen.compare import recipes, references

out, only = Path(sys.argv[1]), set(sys.argv[2:])
tasks, dets, recs = [], [], []
for fam in ("wc", "tpc"):
    pkg = f"lumen_{fam}"
    extra = (str(importlib.import_module(pkg).REFERENCES),)
    table = recipes.recipes(extra)
    for check in ("charge", "events", "gradients", "geometry"):
        for name in references.names(check, extra):
            spec = references.spec(check, name, extra)
            det = spec["detector"]
            if only and det not in only:
                continue
            ref = spec.get("reference")
            role = "reported" if ref and not references.gated(check, spec, extra) else "gated"
            tasks.append(f"{'lumen-sim' if check == 'geometry' else 'lumen'} {check} {pkg} {fam} {name} {det} {role}")
            if (pkg, det) not in dets:
                dets.append((pkg, det))
            for r in (ref, ref and references.original(ref, extra)):
                if r in table and (pkg, r) not in recs:
                    recs.append((pkg, r))
missing = only - {d for _, d in dets}
if missing:
    sys.exit(f"tasks.py: no check reads {sorted(missing)}")
(out / "tasks.txt").write_text("\n".join(tasks) + "\n")
(out / "detectors.txt").write_text("\n".join(f"{p} {d}" for p, d in dets) + "\n")
(out / "recipes.txt").write_text("\n".join(f"{p} {r}" for p, r in recs) + "\n")
print(f"tasks: {len(tasks)}, detectors: {len(dets)}, recipes: {len(recs)}")

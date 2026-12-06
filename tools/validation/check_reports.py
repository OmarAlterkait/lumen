"""Check the two validation reports tools/validation/reports.sh wrote: every task of OUT/tasks.txt ran and wrote its
record (a task whose log says it was skipped, a user-supplied reference not made, counts as present; exit codes:
``tasks``), no dev or dirty lumen, a clean family commit, no failing row, and totals that add up (each summary row
against its section's table, each section's header against its rows).  python3 check_reports.py OUT"""

import json
import re
import sys
from collections import Counter
from pathlib import Path


def check(path: Path, fam: str) -> list:
    text = path.read_text()
    bad = []
    rec = next((x for x in text.splitlines() if x.startswith("Records from:")), "")
    if re.search(r"lumen \S*(dev|dirty)", rec) or "lumen 0.0.0" in rec:
        bad.append(f"dev or dirty lumen in the records: {rec[:300]}")
    fl = re.search(r"^Family: lumen-(wc|tpc) ([0-9a-f]{40})( \(dirty\))?$", text, re.M)
    if not fl or fl[1] != fam or fl[3]:
        bad.append(f"no clean family commit line: {fl and fl.group(0)}")
    if "**FAIL**" in text:
        bad.append(f"{text.count('**FAIL**')} failing rows")
    summary = {}
    for c, d, a, b in re.findall(r"^\| (\w+) \| (\w+) \| (\d+) of (\d+) \|$", text, re.M):
        summary[(c, d)] = (int(a), int(b))
    sections = re.split(r"^## ", text, flags=re.M)[1:]
    titles = {
        "Charge": "charge",
        "Geant4 events": "events",
        "Gradients": "gradients",
        "Geometry import": "geometry",
        "Overlaps through the step": "overlaps",
    }
    seen = Counter()
    for s in sections:
        title = s.splitlines()[0].strip()
        if title not in titles:
            continue
        c = titles[title]
        m = re.search(r"^(\d+) of (\d+) gated rows pass\.$", s, re.M)
        rows = [r.split(" | ") for r in s.splitlines() if r.startswith("| ") and not r.startswith("| detector")]
        gated = [r for r in rows if r[4].startswith(("pass", "**FAIL**"))]
        npass = sum(r[4].startswith("pass") for r in gated)
        if not m or (int(m[1]), int(m[2])) != (npass, len(gated)):
            bad.append(f"{title}: header {m and m.group(0)} but the table has {npass} of {len(gated)}")
        per = Counter(r[0].lstrip("| ") for r in gated)
        ok = Counter(r[0].lstrip("| ") for r in gated if r[4].startswith("pass"))
        for d in per:
            if summary.get((c, d)) != (ok[d], per[d]):
                bad.append(f"summary {c} {d} {summary.get((c, d))} but the table has {ok[d]} of {per[d]}")
            seen[(c, d)] += 1
        sa = sum(v[0] for (cc, _), v in summary.items() if cc == c)
        sb = sum(v[1] for (cc, _), v in summary.items() if cc == c)
        if m and (sa, sb) != (int(m[1]), int(m[2])):
            bad.append(f"{title}: summary totals {sa} of {sb}, header {m[1]} of {m[2]}")
    for k in summary:
        if k not in seen and summary[k][1]:
            bad.append(f"summary row {k} has no table rows")
    total = [sum(v[0] for v in summary.values()), sum(v[1] for v in summary.values())]
    print(
        f"{path.name}: {len(summary)} summary rows, {total[0]} of {total[1]} gated rows pass; "
        f"checks {sorted({c for c, _ in summary})}"
    )
    return bad


def tasks(out: Path) -> list:
    """Every task of OUT/tasks.txt (line i + 1: its log OUT/logs/check-*_i.out, ROLE its last column): its
    record, else a skip in its newest log (a user-supplied reference not made); the newest log's rc. A "gated" task
    exits 0. A "reported" task (its reference reported only, by design) has no failing row and exits 0 when any of
    its rows gates (lumen's own health rows can); with no gated row python -m lumen.compare exits 1 by design
    (stats.gate: nothing gated never passes), the only non-zero rc accepted."""
    bad = []
    logs = list((out / "logs").glob("check-*.out"))
    for i, line in enumerate((out / "tasks.txt").read_text().splitlines()):
        _, chk, _, fam, name, _, role = line.split()
        mine = sorted((p for p in logs if p.name.endswith(f"_{i}.out")), key=lambda p: p.stat().st_mtime)
        text = mine[-1].read_text(errors="replace") if mine else ""
        rc = re.findall(r"^rc (\d+) ", text, re.M)
        rc = rc[-1] if rc else None
        rec = out / "rec" / fam / f"{chk}_{name}.json"
        skipped = re.search(rf"^{chk} {re.escape(name)}: skipped: ", text, re.M)
        if not mine:
            bad.append(f"task {i} {chk} {name}: no log")
            continue
        if not rec.exists():
            if not skipped:
                bad.append(f"task {i} {chk} {name}: no record rec/{fam}/{chk}_{name}.json and no skip in its log")
            elif rc != "0":
                bad.append(f"task {i} {chk} {name}: skipped with rc {rc}")
            continue
        rows = json.loads(rec.read_text())
        gated = [r for r in rows if r["pass"] is not None]
        if role == "gated" or gated:
            if rc != "0":
                bad.append(f"task {i} {chk} {name} ({role}, {len(gated)} gated rows): rc {rc} ({mine[-1].name})")
        elif rc not in ("0", "1"):
            bad.append(f"task {i} {chk} {name} (reported, no gated row): rc {rc} ({mine[-1].name})")
        if role == "reported" and any(r["pass"] is False for r in rows):
            bad.append(f"task {i} {chk} {name} (reported): a failing row")
    return bad


out = Path(sys.argv[1])
problems = tasks(out)
for fam in ("wc", "tpc"):
    problems += [f"{fam}: {b}" for b in check(out / f"{fam}-validation-report.md", fam)]
print("\n".join(problems) if problems else "check_reports: OK")
sys.exit(1 if problems else 0)

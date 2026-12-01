"""Write one bash script per job of a GitHub Actions workflow, matrix expanded: tools/ci/local.sh's cells.

    python tools/ci/local_matrix.py WORKFLOW REPO REV OUTDIR

Each job (each matrix combination) becomes OUTDIR/<job>[-<values>].sh, which runs the job as the workflow writes it:
a fresh clone of REPO at REV (actions/checkout: the whole history and the tags, which hatch-vcs reads), a fresh
virtual environment of the job's Python (actions/setup-python, from uv), the job's env, and each ``run`` step in
order in ``bash --noprofile --norc -eo pipefail`` (GitHub's default shell) under the runner's locale (C.UTF-8: ``ls``
orders the shards' files by it), stopping at the first that fails. It writes OUTDIR/<cell>.result:
``<cell> PASS|FAIL <seconds> s <the last step's last line>``. OUTDIR/cells.txt lists the cells with their
timeout-minutes. Anything the script cannot reproduce as written (another action, an ``if:``, a
``${{ }}`` other than matrix values and github.workspace) is an error, so a workflow change cannot silently drop a
check. Runs on Python 3.6 and later with PyYAML.
"""

import itertools
import re
import shlex
import sys
from pathlib import Path

import yaml

KNOWN_STEP_KEYS = {"name", "run", "uses", "with", "env"}
EXPR = re.compile(r"\$\{\{\s*([^}]*?)\s*\}\}")


WS = "\x00WS\x00"  # github.workspace: the cell's clone, a run-time path ("$WS" in the script)


def word(text):
    """Return ``text`` as one shell word, its workspace marks as "$WS"."""
    return '"$WS"'.join(shlex.quote(part) if part else "" for part in text.split(WS)) or "''"


def expand(text, values):
    """Replace ${{ matrix.X }} and ${{ github.workspace }} (with WS); any other expression is an error."""

    def one(m):
        key = m.group(1)
        if key == "github.workspace":
            return WS
        if key.startswith("matrix.") and key[7:] in values:
            return str(values[key[7:]])
        raise SystemExit(f"local_matrix: cannot reproduce the expression ${{{{ {key} }}}}")

    return EXPR.sub(one, str(text))


def cells(workflow):
    """Yield (cell name, job, matrix values) for every job and matrix combination."""
    for name, job in workflow["jobs"].items():
        matrix = (job.get("strategy") or {}).get("matrix") or {}
        unsupported = set(matrix) - {k for k, v in matrix.items() if isinstance(v, list)}
        if unsupported:
            raise SystemExit(
                f"local_matrix: job {name}: matrix keys {sorted(unsupported)} (include/exclude) unsupported"
            )
        keys = sorted(matrix)
        for combo in itertools.product(*(matrix[k] for k in keys)) if keys else [()]:
            values = {k: combo[j] for j, k in enumerate(keys)}  # (Python 3.6: no zip strict=)
            suffix = "-".join(str(values[k]) for k in keys)
            yield (f"{name}-{suffix}" if suffix else name), job, values


def script(cell, job, values, repo, rev, outdir):
    """Return the bash script of one cell."""
    for k in set(job) - {"runs-on", "timeout-minutes", "strategy", "env", "steps"}:
        raise SystemExit(f"local_matrix: {cell}: job key {k!r} unsupported")
    logs = f"{outdir}/{cell}"
    out = [
        "#!/bin/bash",
        f"# {cell}: a job of the workflow, as written (tools/ci/local_matrix.py). Its clone, virtual environment and",
        "# caches under LUMEN_CI_WORK (default the job's TMPDIR: node-local), removed at the end; its logs in LOGS.",
        "set -uo pipefail",
        f"CELL={shlex.quote(cell)}; LOGS={shlex.quote(logs)}; T0=$(date +%s)",
        "ROOT=${LUMEN_CI_WORK:-${TMPDIR:-/tmp}}/lumen-ci-$CELL-$$; export WS=$ROOT/ws",
        "trap 'rm -rf \"${ROOT:?}\"' EXIT",
        "export UV_PYTHON_INSTALL_DIR=$ROOT/python UV_CACHE_DIR=$ROOT/uv-cache PIP_CACHE_DIR=$ROOT/pip-cache",
        f"RES={shlex.quote(f'{outdir}/{cell}.result')}; rm -f \"$RES\"",
        'finish() { echo "$CELL $1 $(( $(date +%s) - T0 )) s $2" > "$RES"; echo "== $CELL $1 ($2)"; exit 0; }',
        'rm -rf "${LOGS:?}"; mkdir -p "$ROOT" "$LOGS" || finish FAIL "no room for the cell in $ROOT"',
        'echo "== $CELL on $(hostname) $(date) cpus $(nproc) in $ROOT"; df -h "$ROOT" | tail -1',
        'echo "== cgroup $(head -1 /proc/self/cgroup)"',
        # GitHub's runner's locale: ls (the shard split) and sort order files by it
        "export LANG=C.UTF-8 LC_ALL=C.UTF-8",
    ]
    for k, v in (job.get("env") or {}).items():
        out.append(f"export {k}={word(expand(v, values))}")
    for i, step in enumerate(job["steps"]):
        bad = set(step) - KNOWN_STEP_KEYS
        if bad:
            raise SystemExit(f"local_matrix: {cell} step {i}: keys {sorted(bad)} unsupported")
        label = step.get("name") or step.get("uses") or step.get("run", "").splitlines()[0]
        label = expand(label, values).replace(WS, "<workspace>")
        out.append(f"echo {shlex.quote(f'== step: {label}')}")
        uses, given = step.get("uses"), step.get("with") or {}
        if uses and uses.startswith("actions/checkout@"):
            out += [
                f'git clone -q {shlex.quote(repo)} "$WS" && git -C "$WS" checkout -q {rev} '
                f"|| finish FAIL {shlex.quote('checkout')}",
                'cd "$WS"',
            ]
        elif uses and uses.startswith("actions/setup-python@"):
            py = expand(given["python-version"], values)
            out += [
                f'uv venv -q --seed --python {shlex.quote(py)} "$ROOT/venv" '
                f"|| finish FAIL {shlex.quote('setup-python ' + py)}",
                'export PATH="$ROOT/venv/bin:$PATH" VIRTUAL_ENV="$ROOT/venv"',
                "python --version",
            ]
        elif uses:
            raise SystemExit(f"local_matrix: {cell}: action {uses} unsupported")
        else:
            env = " ".join(f"{k}={word(expand(v, values))}" for k, v in (step.get("env") or {}).items())
            body = expand(step["run"], values).replace(WS, '"$WS"')
            out += [
                f"L={shlex.quote(label)}",
                f"( {('export ' + env + '; ') if env else ''}bash --noprofile --norc -eo pipefail -c "
                f'{shlex.quote(body)} ) 2>&1 | tee "$LOGS/step{i}.log"',
                f'[ "${{PIPESTATUS[0]}}" -eq 0 ] || finish FAIL "$L: $(grep -v "^\\s*$" "$LOGS/step{i}.log" '
                f'| tail -1 | cut -c1-200)"',
            ]
    out.append('finish PASS "$(grep -hv "^\\s*$" "$LOGS"/step*.log 2>/dev/null | tail -1 | cut -c1-200)"')
    return "\n".join(out) + "\n"


def main():
    wf, repo, rev, outdir = sys.argv[1:5]
    workflow = yaml.safe_load(Path(wf).read_text())
    Path(outdir).mkdir(parents=True, exist_ok=True)
    listing = []
    for cell, job, values in cells(workflow):
        p = Path(outdir) / f"{cell}.sh"
        p.write_text(script(cell, job, values, repo, rev, outdir))
        p.chmod(0o755)
        listing.append(f"{cell} {job.get('timeout-minutes', 360)}")
    (Path(outdir) / "cells.txt").write_text("\n".join(listing) + "\n")
    print("\n".join(listing))


if __name__ == "__main__":
    main()

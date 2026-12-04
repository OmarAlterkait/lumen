#!/bin/bash
# tools/ci/local.sh [REV]: GitHub's CPU checks (.github/workflows/ci.yml) as the workflow writes them, on a committed
# revision (default HEAD), before it is pushed (docs/dev/README.md: nothing goes to GitHub unless this passes on that
# exact commit). It gates the repository it is run from, lumen or a family: cd ../lumen-wc && ../lumen/tools/ci/local.sh
#
# Every job of the workflow and every matrix combination is a cell (tools/ci/local_matrix.py reads the matrix, the
# pins, the shard split, the pytest flags and -n from the workflow file): a fresh clone of the commit, a fresh
# virtual environment of the job's Python (from uv), the job's env and its run steps in GitHub's shell. A cell runs
# on a machine sized like a GitHub runner, 4 CPUs and 16 GB (LUMEN_CI_CPUS, LUMEN_CI_MEM), with that limit visible to
# lumen (it reads the memory cgroup, lumen._env), outside any container:
#   - with LUMEN_CI_SBATCH set (the site's sbatch options, e.g. its partition and account): one Slurm job per cell,
#     --cpus-per-task LUMEN_CI_CPUS --mem LUMEN_CI_MEM --time <the job's timeout-minutes>, all at once;
#   - else here, one cell after another (on a machine of that size).
# Prints one line per cell (PASS / FAIL, seconds, the last line of its last step) and exits non-zero when any cell
# fails. The cells' scripts, logs and results go under LUMEN_CI_DIR (default ${TMPDIR:-/tmp}/lumen-ci; it must be
# visible to the cells' machines: a shared filesystem with Slurm); each cell's clone, virtual environment, Python and
# caches (about 2 GB) under LUMEN_CI_WORK on its own machine (default its TMPDIR), removed when the cell ends.
# Needs git, uv and a python3 with PyYAML (else uv supplies one).
set -uo pipefail
REPO=$(git rev-parse --show-toplevel) || exit 2
REV=$(git -C "$REPO" rev-parse --verify "${1:-HEAD}^{commit}") || exit 2
CPUS=${LUMEN_CI_CPUS:-4}; MEM=${LUMEN_CI_MEM:-16G}; NAME=${LUMEN_CI_NAME:-lumen-ci}
BASE=${LUMEN_CI_DIR:-${TMPDIR:-/tmp}/lumen-ci}; D=$BASE/${REV:0:12}-$(date +%Y%m%d-%H%M%S)
mkdir -p "$D" || exit 2
command -v uv >/dev/null || { echo "local.sh: uv is needed (it supplies each job's Python)"; exit 2; }
WF=$D/ci.yml; git -C "$REPO" show "$REV:.github/workflows/ci.yml" > "$WF" || exit 2
PARSER=$(dirname "$(readlink -f "$0")")/local_matrix.py  # (a family's: this script's)
git -C "$REPO" show "$REV:tools/ci/local_matrix.py" > "$D/local_matrix.py" 2>/dev/null \
  && PARSER=$D/local_matrix.py  # (the commit's own parser when it has one)
if python3 -c "import yaml" 2>/dev/null; then PY=(python3); else PY=(uv run -q --no-project --with pyyaml python); fi
"${PY[@]}" "$PARSER" "$WF" "$REPO" "$REV" "$D" > /dev/null || exit 2
echo "local.sh: $(git -C "$REPO" log --oneline -1 "$REV" | cut -c1-90) -> $D ($CPUS CPUs, $MEM per cell)"
mapfile -t CELLS < <(awk '{print $1}' "$D/cells.txt")
if [ -n "${LUMEN_CI_SBATCH:-}" ]; then
  ids=()
  while read -r c minutes; do
    # shellcheck disable=SC2086  # (LUMEN_CI_SBATCH: several options)
    id=$(sbatch --parsable $LUMEN_CI_SBATCH --nodes 1 --ntasks 1 --cpus-per-task "$CPUS" --mem "$MEM" \
      --time "$minutes" --job-name "$NAME-$c" --output "$D/$c.log" "$D/$c.sh") || { echo "local.sh: sbatch $c failed"; exit 2; }
    ids+=("${id%%;*}"); echo "$c ${id%%;*}" >> "$D/jobs.txt"
  done < "$D/cells.txt"
  echo "local.sh: ${#ids[@]} Slurm jobs: ${ids[*]}"
  list=$(IFS=,; echo "${ids[*]}")
  while [ -n "$(squeue -h -j "$list" -o %i 2>/dev/null)" ]; do sleep 60; done
else
  for c in "${CELLS[@]}"; do bash "$D/$c.sh" > "$D/$c.log" 2>&1; done
fi
fail=0
for c in "${CELLS[@]}"; do
  if [ -s "$D/$c.result" ]; then line=$(cat "$D/$c.result"); else line="$c FAIL no result (the cell died or could not write: see $D/$c.log)"; fi
  [[ "$line" == "$c PASS"* ]] || fail=1
  echo "$line"
done
echo "local.sh: $([ $fail = 0 ] && echo PASS || echo FAIL) ${REV:0:12} (logs in $D)"
exit $fail

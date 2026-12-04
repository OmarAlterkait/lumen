#!/bin/bash
# Both families' validation reports, from clean trees, in one command (docs/explanation/validation.md, "How to
# regenerate the reports"):
#
#   tools/validation/reports.sh LUMEN_DIR WC_DIR TPC_DIR STORE OUT [--allow-dev] [--detectors "NAME ..."]
#
# LUMEN_DIR, WC_DIR, TPC_DIR: the three source trees, clean; lumen on a release tag unless --allow-dev; each family
# at the commit its report is committed onto (the report records it). STORE: LUMEN_DATA, where the references are
# built, or found built (a reference keeps its key). OUT: the task lists, records (OUT/rec/<family>/), logs
# (OUT/logs/) and the two reports (OUT/<family>-validation-report.md). --detectors: only the checks of these
# detectors, at least one of each family (a partial run; its reports cover only them).
#
# Every reference the checks read is built (or found built) in the lumen-sim image, each detector they read is
# converted once (OUT/det/), then every check entry of each family's manifest runs as one task: charge, events and
# gradients on a GPU in the lumen image, geometry in lumen-sim (Geant4, CPU). Last, the reports are written and
# checked (check_reports.py: a record and an accepted exit code for every task, no dev or dirty lumen, a clean family
# commit, no failing row, totals that add up). The checks read the references of the lumen-sim image's tool chain
# (OUT/toolchain.json, LUMEN_SIM_TOOLCHAIN).
#
# Environment:
#   LUMEN_IMAGE, LUMEN_SIM_IMAGE  the two images' SIF files (apptainer pull lumen.sif docker://ghcr.io/...)
#   APPTAINER_BIND                the directories the containers must see (the trees, STORE, OUT, TMPDIR), when
#                                 apptainer does not mount them by default
#   GPU_SBATCH                    with Slurm: the sbatch options of a GPU task (its partition, account, --gpus,
#                                 memory, time); unset, every step runs here, one after another (this host needs a GPU)
#   CPU_SBATCH, BUILD_SBATCH      with Slurm: the options of a CPU task (geometry, conversion, the report) and of a
#                                 reference build (default CPU_SBATCH; --cpus-per-task sets the build's --jobs)
#   REPORTS_NAME                  the Slurm jobs' name prefix (default lumen-reports)
#   TALLYMAP_DIR                  a tallymap source tree put first on PYTHONPATH, when the release pins another
#                                 than the image's
set -euo pipefail
[ $# -ge 5 ] || { sed -n 4,11p "$0"; exit 2; }
L=$(realpath "$1"); WC=$(realpath "$2"); TPC=$(realpath "$3"); STORE=$(realpath "$4"); OUT=$(realpath -m "$5")
shift 5
ALLOW_DEV=; DETECTORS=
while [ $# -gt 0 ]; do
  case $1 in
    --allow-dev) ALLOW_DEV=1; shift;;
    --detectors) DETECTORS=$2; shift 2;;
    *) echo "reports.sh: unknown option $1"; exit 2;;
  esac
done
: "${LUMEN_IMAGE:?set LUMEN_IMAGE to the lumen image (a SIF file)}"
: "${LUMEN_SIM_IMAGE:?set LUMEN_SIM_IMAGE to the lumen-sim image (a SIF file)}"
HERE=$(cd "$(dirname "$0")" && pwd)
PYP=$L/src:$WC/src:$TPC/src; [ -n "${TALLYMAP_DIR:-}" ] && PYP=$TALLYMAP_DIR:$PYP
NAME=${REPORTS_NAME:-lumen-reports}

for t in "$L" "$WC" "$TPC"; do
  [ -z "$(git -C "$t" status --porcelain -uno)" ] || { echo "reports.sh: $t has uncommitted changes"; exit 2; }
  d=$(git -C "$t" describe --tags --exact-match 2>/dev/null || true)
  if [ "$t" = "$L" ] && [ -z "$d" ] && [ -z "$ALLOW_DEV" ]; then echo "reports.sh: lumen $t is not on a tag"; exit 2; fi
  echo "tree $t: $(git -C "$t" rev-parse --short HEAD) ${d:-(no tag)}"
done
mkdir -p "$OUT/rec/wc" "$OUT/rec/tpc" "$OUT/logs" "$OUT/det"
# the tool chain of the lumen-sim image the references are built in: the checks in the lumen image read the
# references its keys name (with several tool chains in the store, a check outside lumen-sim refuses to choose)
apptainer exec --cleanenv "$LUMEN_SIM_IMAGE" sh -c 'cat "$LUMEN_SIM_TOOLCHAIN"' > "$OUT/toolchain.json"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$OUT/toolchain.json" \
  || { echo "reports.sh: no tool chain from $LUMEN_SIM_IMAGE"; exit 2; }
export LUMEN_SIM_TOOLCHAIN=$OUT/toolchain.json

# the tasks, the detectors they read and the recipes of the references they read
# shellcheck disable=SC2086  # (DETECTORS: several names)
apptainer exec "$LUMEN_SIM_IMAGE" env PYTHONPATH="$PYP" LUMEN_DATA="$STORE" JAX_PLATFORMS=cpu \
  python "$HERE/tasks.py" "$OUT" $DETECTORS
export L WC TPC STORE OUT PYP HERE LUMEN_IMAGE LUMEN_SIM_IMAGE LUMEN_SIM_TOOLCHAIN
n() { grep -c . "$OUT/$1"; }
ids() { grep -n "^$1 " "$OUT/tasks.txt" | cut -d: -f1 | awk '{print $1 - 1}' | paste -sd,; }

if [ -z "${GPU_SBATCH:-}" ]; then  # here, one step after another
  for i in $(seq 0 $(($(n recipes.txt) - 1))); do
    bash "$HERE/step.sh" build "$i" > "$OUT/logs/build-local_$i.out" 2>&1 || { echo "reports.sh: build $i failed"; exit 1; }
  done
  for i in $(seq 0 $(($(n detectors.txt) - 1))); do
    bash "$HERE/step.sh" convert "$i" > "$OUT/logs/convert-local_$i.out" 2>&1 || { echo "reports.sh: convert $i failed"; exit 1; }
  done
  for i in $(seq 0 $(($(n tasks.txt) - 1))); do
    bash "$HERE/step.sh" check "$i" > "$OUT/logs/check-local_$i.out" 2>&1 || true  # (check_reports.py judges)
  done
  bash "$HERE/step.sh" report 2>&1 | tee "$OUT/logs/report-local.out"
  exit "${PIPESTATUS[0]}"
fi
: "${CPU_SBATCH:?with GPU_SBATCH set, set CPU_SBATCH too}"
BUILD_SBATCH=${BUILD_SBATCH:-$CPU_SBATCH}
sb() { sbatch --parsable --export ALL "$@"; }
# shellcheck disable=SC2086  # (the *_SBATCH: several options)
{
  b=$(sb $BUILD_SBATCH --job-name "$NAME-build" --array "0-$(($(n recipes.txt) - 1))" \
    --output "$OUT/logs/build-%A_%a.out" "$HERE/step.sh" build)
  v=$(sb $CPU_SBATCH --job-name "$NAME-convert" --array "0-$(($(n detectors.txt) - 1))" \
    --output "$OUT/logs/convert-%A_%a.out" "$HERE/step.sh" convert)
  after=() jobs=()
  for img in lumen lumen-sim; do
    a=$(ids "$img"); [ -n "$a" ] || continue
    opts=$CPU_SBATCH; [ $img = lumen ] && opts=$GPU_SBATCH
    j=$(sb $opts --job-name "$NAME-check" --array "$a" --dependency "afterok:$b:$v" \
      --output "$OUT/logs/check-%A_%a.out" "$HERE/step.sh" check)
    after+=("$j"); jobs+=("$img $j")
  done
  r=$(sb $CPU_SBATCH --job-name "$NAME-report" --dependency "afterany:$(IFS=:; echo "${after[*]}")" \
    --output "$OUT/logs/report-%j.out" "$HERE/step.sh" report)
}
echo "jobs: references $b, detectors $v, checks ${jobs[*]}, report $r: $OUT/<family>-validation-report.md"

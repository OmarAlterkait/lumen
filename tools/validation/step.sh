#!/bin/bash
# One step of tools/validation/reports.sh, in the environment it exports:
#
#   step.sh build|convert|check [I]    line I (from 0; default SLURM_ARRAY_TASK_ID) of the step's list
#   step.sh report
#
# build: OUT/recipes.txt (PACKAGE RECIPE) -> the reference built in STORE, or found built (lumen-sim; a build that
# was stopped builds only its missing chunks); convert: OUT/detectors.txt (PACKAGE DETECTOR) ->
# OUT/det/DETECTOR.lumen; check: OUT/tasks.txt (IMAGE CHECK PACKAGE FAMILY NAME DETECTOR ROLE) -> its record in
# OUT/rec/FAMILY; report: each family's report from its records, the family's commit after "Records from:", then
# check_reports.py on both. Prints "rc N" last and exits N. Scratch under TMPDIR, removed at the end.
set -uo pipefail
step=$1; i=${2:-${SLURM_ARRAY_TASK_ID:-}}
C=$(mktemp -d "${TMPDIR:-/tmp}/lumen-reports-XXXXXX") || exit 2
trap 'rm -rf "$C"' EXIT
mkdir -p "$C"/{lumen,tm,nv,xdg,jax,tmp}
run() {  # IMAGE COMMAND...: in that image (NV=--nv: with the GPU), the trees on PYTHONPATH, scratch in C
  local img=$LUMEN_SIM_IMAGE; [ "$1" = lumen ] && img=$LUMEN_IMAGE; shift
  # shellcheck disable=SC2086  # (NV: empty or one option)
  apptainer exec ${NV:-} "$img" env \
    PYTHONPATH="$PYP" LUMEN_DATA="$STORE" LUMEN_CACHE="$C/lumen" TALLYMAP_CACHE="$C/tm" XDG_CACHE_HOME="$C/xdg" \
    JAX_COMPILATION_CACHE_DIR="$C/jax" CUDA_CACHE_PATH="$C/nv" TMPDIR="$C/tmp" "$@"
}
line() { sed -n "$((i + 1))p" "$OUT/$1"; }
echo "$(hostname) $(date) $step $i; lumen $(git -C "$L" rev-parse --short HEAD)"
case $step in
  build)
    read -r pkg name < <(line recipes.txt)
    echo "reference build $name ($pkg)"
    run lumen-sim JAX_PLATFORMS=cpu LUMEN_CACHE="$STORE/.cache" python -m lumen.compare reference build "$name" \
      --package "$pkg" --jobs "${SLURM_CPUS_PER_TASK:-$(nproc)}";;
  convert)
    read -r pkg det < <(line detectors.txt)
    echo "convert $pkg:$det"
    run lumen JAX_PLATFORMS=cpu python -c 'import sys, lumen; print(lumen.convert(*sys.argv[1:], overwrite=True))' \
      "$pkg:$det" "$OUT/det/$det.lumen";;
  check)
    read -r img chk pkg fam name det role < <(line tasks.txt)
    echo "$chk $name ($pkg, $role) in $img"
    if [ "$img" = lumen ]; then
      NV=--nv run lumen LUMEN_SIM_TOOLCHAIN="$LUMEN_SIM_TOOLCHAIN" python -m lumen.compare "$chk" "$name" --package "$pkg" \
        --detector-file "$OUT/det/$det.lumen" --out "$OUT/rec/$fam"
    else
      run lumen-sim JAX_PLATFORMS=cpu python -m lumen.compare "$chk" "$name" --package "$pkg" \
        --detector-file "$OUT/det/$det.lumen" --out "$OUT/rec/$fam"
    fi;;
  report)
    for fam in wc tpc; do
      run lumen JAX_PLATFORMS=cpu python -m lumen.compare report "$OUT/rec/$fam" --out "$OUT/$fam-validation-report.md" \
        | tail -1
      T=$WC; [ $fam = tpc ] && T=$TPC
      l="Family: lumen-$fam $(git -C "$T" rev-parse HEAD)$([ -n "$(git -C "$T" status --porcelain -uno)" ] && echo ' (dirty)')"
      python3 -c 'import sys; p, l = sys.argv[1:]; t = open(p).read().splitlines(True)
i = next(k for k, x in enumerate(t) if x.startswith("Records from:")); t.insert(i + 1, "\n" + l + "\n"); open(p, "w").writelines(t)' \
        "$OUT/$fam-validation-report.md" "$l"
    done
    python3 "$HERE/check_reports.py" "$OUT";;
  *) echo "step.sh: unknown step $step"; exit 2;;
esac
rc=$?; echo "rc $rc $(date)"; exit $rc

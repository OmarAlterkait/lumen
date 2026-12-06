# The command line

Every command lumen, lumen-wc and lumen-tpc ship, with one example each. All are `python -m` modules of the installed
packages or scripts in a clone; `--help` on any of them lists its options. The examples run with lumen-wc and lumen-tpc
installed (their READMEs), from a directory holding clones of the three repositories side by side and the detector
files `sk.lumen`, `wcte.lumen` and `icarus.lumen` converted as the READMEs do. Commands marked *lumen-sim* run in lumen's `lumen-sim` image (Geant4, g4ref and
WCSim: [images](../howto/images.md)); those marked *GPU* are practical only on a GPU.

## For users

### `python -m lumen.compare`: the checks against Geant4, WCSim and LArSoft

A check's name is an entry of a reference manifest: lumen's own, or a detector package's with `--package lumen_wc` or
`--package lumen_tpc`. Each check writes its JSON record to `--out` (default `./validation`), prints a table and exits
0 when some row passes and none fails. How the checks decide: [validation](../explanation/validation.md).

| Command | What it does | Example |
|---|---|---|
| `list` | every check of the manifests and its entries | `python -m lumen.compare list --package lumen_tpc` |
| `reference list` | each reference recipe and its state (`not prepared`, `missing`, `k/N chunks run`, `k/N chunks`, `built`) | `python -m lumen.compare reference list --package lumen_wc` |
| `reference build` | build a Geant4 or WCSim reference from its recipe, into `LUMEN_DATA` (*lumen-sim*; [references](../howto/references.md)) | `python -m lumen.compare reference build wcte-g4ref-export --package lumen_wc --chunks 0-13 --jobs 32` |
| `charge` | light per sensor against a reference run (*GPU*) | `python -m lumen.compare charge wcte_g4 --package lumen_wc --detector-file wcte.lumen --photons-factor 0.1` |
| `events` | Geant4 events' light against lumen's from the same steps (*GPU*; reads the events reference you build, one event per chunk: `reference build sk-g4ref-events-export --package lumen_wc --chunks 0-9`) | `python -m lumen.compare events sk_events --package lumen_wc --detector-file sk.lumen` |
| `gradients` | the derivatives of a run against finite differences (*GPU*) | `python -m lumen.compare gradients wcte --package lumen_wc --detector-file wcte.lumen --seeds 4 --no-reverse` |
| `geometry` | lumen's point location against Geant4's navigator on the entry's GDML (*lumen-sim*, *GPU*) | `python -m lumen.compare geometry wcte --package lumen_wc --detector-file wcte.lumen` |
| `geometry-file` | the same for any detector file and its GDML | `python -m lumen.compare geometry-file wcte.lumen --gdml wcte-export.gdml --out geometry-wcte` (*lumen-sim*; the GDML from `export` below) |
| `overlaps` | lumen's own overlap toys against their Geant4 references (*GPU*; its 18 toy references built first in lumen-sim, `reference build toy-coinT_AB ...`: `reference list` names them) | `python -m lumen.compare overlaps coinc_sib` |
| `report` | the Markdown report of the records in one or more directories | `python -m lumen.compare report validation --package lumen_wc --out report.md` |
| `export` | a detector file's overlap-free GDML (what the `*-export` references run) | `python -m lumen.compare export wcte.lumen wcte-export.gdml` |
| `gate` | the MC gate: this lumen against a release, bit for bit, on one GPU (*GPU*; for development, lumen installed editable from its clone: [dev/validation.md](../dev/validation.md)) | `cd lumen && python -m lumen.compare gate --package lumen_wc wcte` |
| `mc run\|compare\|agree` | the MC gate's records, one step at a time (`gate` runs them) | `python -m lumen.compare mc --help` |

### Other commands

| Command | What it does | Example |
|---|---|---|
| `python -m lumen.viewer` | a GDML file in your browser, as lumen reads it (the `view` extra; [viewer](../howto/viewer.md)) | `python -m lumen.viewer lumen/examples/data/example_tank.gdml --out tank.view.json` |
| `python -m lumen.gdml.repair` | a repaired copy of a GDML file that stock Geant4 refuses or misreads ([your own detector](../howto/your-own-detector.md)) | `python -m lumen.gdml.repair lumen/examples/data/example_tank.gdml tank-repaired.gdml` |

## For maintainers

Scripts in the clones, for rebuilding inputs, value sets, references and pages. The ones that read upstream sources
(WCSim, sbndcode, LArSoft, ...) need those sources checked out; their docstrings name each.

| Script | What it does | Example |
|---|---|---|
| lumen `tools/ci/local.sh [REV]` | GitHub's CPU CI on a commit, locally ([dev](../dev/README.md)) | `cd lumen && tools/ci/local.sh` |
| lumen `tools/ci/gpu.sh [FAMILY ...]` | the GPU checks: physics tier, examples, the families' tests and MC gate (*GPU*) | `cd lumen && tools/ci/gpu.sh ../lumen-wc ../lumen-tpc` |
| lumen `tools/docs/api_reference.py`, `errors_reference.py`, `format_reference.py` | regenerate `api.md`, the errors page's last section, `format.md` (`--check`: only compare) | `cd lumen && python tools/docs/errors_reference.py --check` |
| lumen `tools/validation/reports.sh` | both families' validation reports from clean trees | `lumen/tools/validation/reports.sh LUMEN WC TPC STORE OUT` |
| lumen `tools/release_assets.py` | pack a manifest's products into release assets | `python lumen/tools/release_assets.py --help` |
| lumen `tools/g4ref/events.py table` | the events table of an events recipe | `python lumen/tools/g4ref/events.py table events --name sk --particle mu- --mev 600 --n 4 --seed 1 --region cylinder:z,14.9,-16.1,16.1` |
| lumen-wc `tools/transcribe.py` | lumen-wc's PMT value sets from WCSim's source | `python lumen-wc/tools/transcribe.py --help` |
| lumen-tpc `tools/transcribe.py` | lumen-tpc's value sets and LArSoft optics tables from sbndcode, larsim, LArSoft, uboone | `python lumen-tpc/tools/transcribe.py --help` |
| lumen-tpc `tools/dune_values.py` | DUNE's value sets from duneopdet's `opticaldetectorservices_dune.fcl` (written into `src/lumen_tpc/sensor_values/`) | `cd lumen-tpc && python tools/dune_values.py opticaldetectorservices_dune.fcl` |
| lumen-tpc `tools/icarus_inputs.py` | ICARUS's three inputs from icarusalg and icaruscode | `python lumen-tpc/tools/icarus_inputs.py --help` |
| `python -m lumen_tpc.microboone_optics` | the MicroBooNE GDML with LArSoft's optics, which its g4ref references read | `xz -dc lumen-tpc/src/lumen_tpc/gdml/microboonev12.gdml.xz > microboonev12.gdml && python -m lumen_tpc.microboone_optics microboonev12.gdml microboone_optics.gdml` |

`lumen.compare.gate_side` (run by `gate` in each environment) and lumen-wc's `refs/wcsim/annie_v2_merge.py` (how
ANNIE's GDML was made, `refs/README.md`) are not meant to be run by hand.

# Build the references the checks compare against

lumen's Geant4 and WCSim references are not downloaded: you build them, in the lumen-sim image
([images.md](images.md)), from the recipes in the reference manifests. Building them is how you check that lumen
agrees with Geant4 on your machine; it takes CPU time (below), not a GPU. From a directory holding clones of lumen
and the detector packages, with `$LUMEN_CACHE` bound into the container ([images.md](images.md#use-them)):

```bash
P=lumen/src:lumen-wc/src:lumen-tpc/src
apptainer exec -B $LUMEN_CACHE lumen-sim.sif env PYTHONPATH=$P python -m lumen.compare reference list --package lumen_wc
apptainer exec -B $LUMEN_CACHE lumen-sim.sif env PYTHONPATH=$P python -m lumen.compare reference build sk-g4ref-export \
    --package lumen_wc --jobs 32
```

`reference list` prints each recipe, its tool and detector, and its state: `not prepared` (its inputs are not written
yet, so its key is unknown), `missing`, `k/N chunks`, `built`. `reference build NAME` writes the recipe's inputs once
(the GDML it runs: the detector's own, or the overlap-free export of the converted detector, `python -m lumen.compare
export`; its source config), compiles g4ref on first use, runs every missing chunk on `--jobs` processes and reduces
them into the reference. Then the checks find it (`sk.lumen` converted as in lumen-wc's README):

```bash
apptainer exec --nv -B $LUMEN_CACHE lumen.sif env PYTHONPATH=$P \
    python -m lumen.compare charge sk_g4 --package lumen_wc --detector-file sk.lumen
```

A check whose reference is not built says so, with the command that builds it.

## Where they go, and the key

A reference lives in the store (`LUMEN_DATA`, else `data` under lumen's cache root) at
`references/<name>-<key>/`: `hits.npz`, `sensors.csv`, `launched.json`, `sources.cfg`, `geometry.gdml` (the GDML
Geant4 ran) and `MANIFEST.json` (the recipe, its inputs' sha256, the tool chain, the image, the CPU models and CPU
time of its chunks, every file's sha256). The key hashes the recipe, the seed, the sha256 of each input file, the
tool's own source (g4ref.cc; WCSim's macro and reader) and the parts of the image's tool chain file the tool
declares it uses (g4ref: Geant4 and the compiler; WCSim: those, ROOT and WCSim's source and patches). Change any of
them and the key changes; a new lumen whose export writes the same GDML keeps the key and finds the reference built,
and a new WCSim patch leaves every g4ref key as it was.

## What g4ref changes from Geant4 10.7.4

g4ref (`src/lumen/compare/g4ref.cc`) runs Geant4 10.7.4's optical physics, with five changes on by default. Every
recipe in the manifests runs with them; lumen follows the same physics.

| default | what Geant4 10.7.4 does | what g4ref does | Geant4's own |
|---|---|---|---|
| `--cerenkov-count exact` | G4Cerenkov's mean photon number assumes RINDEX rises with energy (argon's does not) | the Frank-Tamm integral, exact on every segment of the RINDEX table | `--cerenkov-count stock` |
| `--scint-split binomial` | a step's fast photons are `int(YIELDRATIO N)` | the fast share is drawn Binomial(N, YIELDRATIO) | `--scint-split stock` |
| `--nrefl-count before_hit` | (bookkeeping only) the reflection that ends a photon's first step in the sensor is counted | a hit's reflection count stops before the step that enters the sensor | `--nrefl-count stock` |
| the speed reset | after a reflection off a volume without RINDEX the photon keeps speed c, and after a boundary step OpBoundary may leave it the speed of a medium it is not in | after every boundary step the photon's speed is the GROUPVEL of the medium it continues in: the post-step one after a refraction or transmission; after a reflection the pre-step one, or the post-step one when the photon ends inside the post-step volume (a relocation into an overlapping sibling) or leaves its surface into it (a glisur ground facet loop that refracted, swapped the media and then reflected) | `--no-fix-velocity` |
| the revive | a step of under 1 um out of a volume without RINDEX into one with it is killed as NoRINDEX: an intersection-precision artefact after a reflection off a curved metal surface (1.4 % of WCTE's photons) | the photon continues in the volume it re-enters | `--no-revive` |

`--geant4-stock` sets the first three to stock; `--geant4-stock --no-fix-velocity --no-revive` is Geant4 10.7.4's own.
The rest are opt-in and change nothing unless given: `--birks`, `--scint-yield`, `--iscalc` (LArSoft's
ISCalcCorrelated: `--iscalc-prescale`, `--iscalc-qproton`, `--iscalc-temperature` and `--iscalc-recombination`
must all be given), `--wcsim-hits` (WCSim's hit definition in place of entry into a sensor volume) and
`--wls-profile`. `g4ref --help` lists every option.

## Chunks: batch systems and partial references

A run is cut into chunks of 100 Geant4 events of 1000 photons; chunk k of N runs the events k, k + N, ... of every
source. On a cluster, run the chunks as an array, then once more without `--chunks` to reduce:

```bash
sbatch --array 0-99 --wrap "apptainer exec -B $LUMEN_CACHE lumen-sim.sif env PYTHONPATH=$P \
    python -m lumen.compare reference build sk-g4ref-export --package lumen_wc --chunks \$SLURM_ARRAY_TASK_ID"
apptainer exec -B $LUMEN_CACHE lumen-sim.sif env PYTHONPATH=$P python -m lumen.compare reference build sk-g4ref-export --package lumen_wc
```

Any set of chunks is an unbiased sample of every source, with its photons launched counted, so a reference reduced
from some of them is usable: its `MANIFEST.json` says `complete: false` and lists the chunks, and the checks run on the
statistics it has. A later build adds the missing chunks; a complete reference is read-only. Until then the chunks
stay in `references/<name>-<key>.chunks/` beside it (about the reference's size), which a complete build removes.
The families' notebooks compare against the first tenth of a reference's chunks (`--chunks 0-9` of 100, SBND's `0-59`
of 600); their cells print
the command when the references are not built.

## Events recipes

A recipe that names an `events` table (rows `{name, particle, mev, vertex_m, direction, seed}`, as
`python tools/g4ref/events.py table` writes them) instead of `sources` builds Geant4 events for the events check:
chunk k runs row k as one g4ref `--gun` event with the recipe's flags (`--cherenkov --scintillation`, ...) and
extracts it (`lumen.compare.event.extract`). Its reference holds the table, `<row name>.npz` per event run and
`MANIFEST.json`; a partial one gives the check the events it has.

## How long

Measured on AMD EPYC 7713 cores, 32 per reference, for 0.2.3: all 45 references (lumen's 18 overlap toys, lumen-wc's
16, lumen-tpc's 11) took 110 CPU-hours. SBND's events reference alone is 51.5 CPU-hours (1.9 hours of wall time); every
other reference takes 1 to 16 minutes of wall time. The next largest: WCSim's Hyper-K OD (7.7 CPU-hours), Hyper-K ID
(6.9), DUNE FD1 1x2x6 (5.8), ICARUS (5.5), Hyper-K (5.3) and ANNIE's export (4.8); the 18 toys take 0.05 CPU-hours
together. The whole store (references and their inputs) is 2.5 GB.

## Determinism

g4ref reseeds every event from the seed and the event's index, and runs Geant4 sequentially, so measured:

- a chunk rerun on the same node gives the same hits, bit for bit (WCTE 4 chunks, Super-K 2);
- the same chunks on another CPU model give the same hits bit for bit (AMD EPYC 7713 and 7542; the two g4ref
  binaries compiled there are the same bytes too);
- a run cut into 1, 2 or 7 chunks gives the same set of hits bit for bit (an overlap toy, 1e6 photons; IWCD's
  whole run, 2.5e7 photons).

So a reference built twice from the same recipe in the same image is the same reference; its `hits.npz` sha256 in
`MANIFEST.json` shows it. WCSim seeds each chunk's run from the seed, the source and the chunk, so its references
depend on the chunk count (fixed by the source config); rebuilt on other nodes, all six were the same bit for bit. Another tool chain (another Geant4 build) agrees only
statistically, and gets another key.

## References that are not built here

- ANNIE's WCSim reference (`wcsim-annie-e88314b`) ran ANNIEsoft's WCSim on Geant4 10.1.3 (the public image
  `docker.io/anniesoft/wcsim`, digest in its manifest entry), which lumen-sim does not hold; it is a fixed product (a
  release asset, every file's sha256 in the manifest), a reported cross-check. So is ANNIE's GDML (`gdml-repaired`),
  whose source states no licence.
- lumen-tpc's LArSoft cross-check (`larsoft-sbnd-v10_26_00`) is optional and user-supplied: it needs LArSoft, which
  lumen-sim does not hold. Nothing of it ships; its manifest entry is marked `"user_supplied"` (no release asset, no
  sha256). You make it with your own LArSoft install into `$LUMEN_DATA/larsoft-sbnd-v10_26_00/` (lumen-tpc's
  `refs/README.md` says how); without it `python -m lumen.compare charge` reports the entry as skipped.
- The MC gate's records (the `mc` checks) are lumen's own outputs, not Geant4's: `docs/dev/validation.md`.

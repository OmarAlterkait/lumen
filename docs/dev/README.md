# Working on lumen

The entry page for developers. Read this first, then the page you need:

| Page | What it answers |
|---|---|
| [architecture.md](architecture.md) | how lumen is built: layout, data flow, the detector file, the Geant4 rules, gradients, surfaces, readout |
| [decisions.md](decisions.md) | why a choice was made, and what would change it |
| [style.md](style.md) | the numbered coding rules the hooks and `pyproject.toml` cite |
| [validation.md](validation.md) | how the gradient check decides, and the measurements behind the known limits |
| [vocabulary.md](vocabulary.md) | the code's words against the user's words |
| [roadmap.md](roadmap.md) | what is not built yet |
| [../../CHANGELOG.md](../../CHANGELOG.md) | what changed for users, per release |

## Repository map

| Path | What | Shipped (wheel) |
|---|---|---|
| `src/lumen/` | the package; the module map is in architecture.md, "Package layout" | yes |
| `src/lumen/compare/references.json` | lumen's own reference manifest: the overlap toys' recipes (`src/lumen/compare/toys/`), built by `python -m lumen.compare reference build` | yes |
| `tests/unit/` | the unit tier (CPU) | no |
| `tests/physics/` | the physics tier (a GPU): toys with closed forms, GPU against CPU, no-recompile, the persistent cache | no |
| `tests/data/` | fixtures the tests read | no |
| `docs/` | user documentation (Diátaxis: tutorial, howto, reference, explanation), the generated validation report, and this directory | no |
| `examples/` | the scripts the tutorial and how-to guides follow | no |
| `tools/ci/gpu.sh` | the GPU part of the checks (GitHub has no GPU) | no |
| `tools/ci/local.sh` | GitHub's CPU checks (`.github/workflows/ci.yml`, as written) on a commit, before it is pushed | no |
| `tools/validation/` | the families' validation reports from clean trees, in one command (`reports.sh`; docs/explanation/validation.md, "How to regenerate the reports") | no |
| `tools/images/` | the image Dockerfiles: `lumen` (JAX, CUDA, tallymap) and `lumen-sim` (with Geant4, ROOT, WCSim, compiled in `lumen-sim-toolchain`), published by `.github/workflows/images.yml` (docs/howto/images.md) | no |
| `tools/g4ref/` | g4ref's stand-alone build (its source is `src/lumen/compare/g4ref.cc`, compiled by `python -m lumen.compare reference` in lumen-sim), the MC-gate store script; boundary, the one-interface program of the facet-path references (`tests/data/g4_boundary`) | no |
| `tools/docs/`, `tools/hooks/` | the generated pages' writers; the pre-commit hooks | no |

Where new things go:

| New thing | Where |
|---|---|
| a Geant4 rule (navigation, boundary, optics) | `src/lumen/rules/`, with a test against the Geant4 source line it follows |
| a general import rewrite | `src/lumen/build/import_rules.py` (never a recipe flag: decisions.md, 1) |
| an experiment's detector | its package (lumen-wc, lumen-tpc, or your own): the recipe, value sets, reference manifest and tests; converted with `lumen.convert` (no registry) |
| a medium model | a value passed to the build (`models.py`, `build/library.py`'s model table); `docs/howto/extending.md` |
| a user-visible change | an entry under the next version's heading in `CHANGELOG.md` |
| a decision and its reason | a new entry in `decisions.md`; the code points to it |
| a user error message | the code (the generated section of `docs/reference/errors.md` lists it); a hand-written row there when a user needs the remedy |
| a measured limit | `docs/explanation/known-limits.md` (user words); the measurement in `validation.md` |
| a site path, job script or private input | nowhere in the repository (style rules 9 and 13) |

## Development setup

```bash
git clone https://github.com/OmarAlterkait/lumen.git && cd lumen
git clone https://github.com/OmarAlterkait/lumen-wc.git ../lumen-wc        # the families, for tools/ci/gpu.sh
git clone https://github.com/OmarAlterkait/lumen-tpc.git ../lumen-tpc
python -m venv /path/to/envs/lumen-dev && source /path/to/envs/lumen-dev/bin/activate
pip install -e ".[cuda,dev,plot]" jupyter nbclient nbformat ipykernel   # lumen, and what the families' notebooks and tests need
pip install --no-deps -e ../lumen-wc -e ../lumen-tpc                    # the families, on this lumen
pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
```

Install the families with `--no-deps`. Each depends on lumen at its release tag (`lumen @
git+https://github.com/OmarAlterkait/lumen.git@vX.Y.Z`), its only dependency, and pip meets that pin by replacing your
editable lumen with the tag's, or, in the same call as `-e .`, refuses the two lumens (`ResolutionImpossible`).
`python -c "import lumen; print(lumen.__file__)"` shows which lumen you have: it must be your clone's `src/lumen`.

Keep caches off a small HOME: set `LUMEN_CACHE` (see `docs/howto/install.md`) and `PRE_COMMIT_HOME`.

## Tests

| Tier | Command | Needs | Time |
|---|---|---|---|
| unit | `pytest -n 4` (`tests/unit`, the default; `-m "not slow"` as GitHub runs it) | a CPU (`JAX_PLATFORMS=cpu`) | 1.5-5 min per shard of 4 on a 4-core node, without `slow` (measured on an AMD EPYC cluster node; on GitHub not yet) |
| physics | `pytest tests/physics` (or one file at a time); every test is marked `gpu` and skipped without one, except `test_cpu_target.py` and `test_position_matrix.py` (the photon loop's CPU target) | one GPU | 5-10 min per file |
| examples | `python examples/<script>.py` from the repository root | one GPU; `examples/compare_with_geant4.py` also needs a g4ref build (`G4REF`, `tools/g4ref`) | a few minutes each |
| MC gate | `python -m lumen.compare gate --package PKG [NAME ...] [--base REF]` on each family's detectors: the base ref (default the latest release tag, installed with its own pinned dependencies in an isolated environment) and the working tree, each converting the detectors and running the same photons and seeds, compared bit for bit (validation.md, "The MC gate") | one GPU; network access for the base's first install | minutes per detector, plus the base's install once per commit |
| comparisons | `python -m lumen.compare overlaps coinc_sib`; the families' `python -m lumen.compare charge|gradients|geometry <names> --package lumen_wc` (and lumen_tpc) | the references, built in lumen-sim into `LUMEN_DATA` (docs/howto/references.md), a GPU | per check |

What runs where:

| Where | Runs |
|---|---|
| before every push, on the commit to be pushed: `tools/ci/local.sh [REV]` | every job of `.github/workflows/ci.yml` as the workflow writes it (its matrix, pins, shards, pytest flags and `-n` read from the file), each in a fresh clone and virtual environment on a machine sized like GitHub's runner (4 CPUs, 16 GB, the limit visible to lumen); one Slurm job per cell with `LUMEN_CI_SBATCH` set to the site's sbatch options. Run from a family checkout (`cd ../lumen-wc && ../lumen/tools/ci/local.sh`), the same for that family's workflow |
| GitHub, every push and pull request (`.github/workflows/ci.yml`) | lint (ruff, mypy, the site-path check); the unit tier without the tests marked `slow`, in 4 shards on Python 3.10 and 3.13; the photon loop's CPU target and, on it, the position derivatives of points and segments in a black sphere against a closed form |
| GitHub, every push and pull request to a family (its `.github/workflows/ci.yml`) | lint (its pre-commit hooks); its tests without those marked `slow`, against the lumen it pins, on Python 3.10 and 3.13 (the notebooks skip themselves without a GPU) |
| a GPU host, before a merge to main and before a tag: `tools/ci/gpu.sh ../lumen-wc ../lumen-tpc` | the physics tier, the `slow` unit tests, the examples, each family's tests and notebooks and its MC gate (bitwise) |
| the families, before a release | the gradient gates on 64 seeds; the comparisons with Geant4, WCSim and LArSoft |

Results are bitwise reproducible on one GPU model only (architecture.md, "Engineering"); a change meant to keep outputs
identical is checked bitwise by the MC gate, which runs the base and the change on the same GPU.

**Nothing goes to GitHub, in lumen or a family, unless `tools/ci/local.sh` passes on that exact commit.** GitHub's CI is the record, not
the test: run the gate on the commit you will push (a branch, a pull request's head or a tag alike), and push
only when it prints PASS for every cell. A change after the run is a new commit and needs a new run.

## Hooks

`.pre-commit-config.yaml` runs, all locally: ruff format and ruff check, mypy on the host-side modules (`--no-site-packages`:
the environment's numpy stubs target its own Python, which `python_version = "3.10"` in `pyproject.toml` refuses; GitHub's
lint job checks against numpy's stubs on Python 3.10), the site-path
check (style rule 9: no absolute path outside the repository, no Slurm account) and the privacy guard on staged
content, commit messages and every pushed commit. The guard reads its patterns from the file named by
`LUMEN_PRIVATE_PATTERNS`, kept outside the repository; unset, it does nothing and says so.

## Generated pages

- `docs/validation/report.md`: `python -m lumen.compare report <record dirs> --out docs/validation/report.md`, from the JSON
  records the checks write. Never edit it by hand.
- `docs/reference/api.md`: `python tools/docs/api_reference.py`, from the docstrings (a unit test fails when it is
  out of date).
- The last section of `docs/reference/errors.md`, every message: `python tools/docs/errors_reference.py`, from the raise
  sites (a unit test fails when it is out of date). The sections above it are written by hand.
- The outputs printed in the tutorial and the how-to guides: rerun the example scripts and paste their outputs.

## Release checklist

1. `tools/ci/local.sh` passes on the release commit before it is pushed, GitHub's CI passes on it, and `tools/ci/gpu.sh ../lumen-wc ../lumen-tpc` passes on a GPU host;
   record both runs (the commit, the job) in the release's notes.
2. Bitwise checks on the five public detectors (the MC gate, driven from lumen-wc and lumen-tpc) where a change is
   meant to keep outputs identical.
3. `CHANGELOG.md`: the new version's heading, with the date; `CITATION.cff`: version and `date-released`; the README's
   status and install.md's pin (`tests/unit/test_release.py` checks that they agree).
4. Re-baseline in this order, when results move: the tallymap tag first, then the families' MC-gate records and
   validation reports (`tools/validation/reports.sh`), then the tutorial's outputs. A release ships no reference data:
   the references are built from the recipes.
5. The printed outputs in the tutorial and the how-to guides match a run of the examples on this version.
6. The validation report regenerated on the released software stack, if the physics changed.
7. `docs/reference/errors.md`: its generated section is current (the unit test), and its hand-written rows still name
   messages the code raises.
8. The privacy guard passes on every commit to be pushed.
9. Push only the squashed `main` and the tag: `git log --format='%ae %ce' origin/main..main` shows only the noreply
   address.

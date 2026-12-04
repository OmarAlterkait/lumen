# AGENTS.md: lumen for a coding agent

lumen is a differentiable optical-photon simulation for neutrino detectors, in JAX: it reads a detector from GDML,
traces optical photons with Geant4's optical physics (through tallymap, a compiled photon loop) and gives the light at
each sensor and its derivatives. The experiments' recipes live in two other repositories that depend on lumen:
lumen-wc (water Cherenkov) and lumen-tpc (liquid argon). Users start at `README.md`; developers at
`docs/dev/README.md`, which this file only summarises.

## Layout

| Path | What |
|---|---|
| `src/lumen/` | the package (module map: `docs/dev/architecture.md`, "Package layout") |
| `src/lumen/compare/` | the validation checks and `python -m lumen.compare` (every command: `docs/reference/cli.md`) |
| `tests/unit/` | CPU tests (the default `pytest` target) |
| `tests/physics/` | GPU tests (skipped without a GPU) |
| `examples/` | the scripts the tutorial and how-to guides follow; `examples/data/` the toy detector |
| `docs/` | user docs (`docs/index.md`); `docs/dev/` for developers |
| `tools/ci/` | `local.sh` (GitHub's CPU checks, locally), `gpu.sh` (the GPU checks) |
| `tools/hooks/`, `.pre-commit-config.yaml` | the hooks |
| `tools/docs/` | writers of the generated pages (`api.md`, `errors.md`, `format.md`) |

## Set up and test

```bash
pip install -e ".[cuda,dev,plot]"        # drop cuda on a machine without a GPU
pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
JAX_PLATFORMS=cpu pytest -n 4 -m "not slow"   # the unit tier, as GitHub runs it
tools/ci/local.sh                        # GitHub's CI on HEAD: fresh clone and venv per cell (needs uv)
tools/ci/gpu.sh ../lumen-wc ../lumen-tpc # on a GPU host: physics tier, slow tests, examples, families' tests and MC gate
```

`docs/dev/README.md` has the family set-up (`--no-deps`), the test tiers and their times, and running `local.sh`
under a batch system (`LUMEN_CI_SBATCH`).

## Rules

- **No site paths, accounts or private data in the repository.** The `no-site-paths` hook refuses absolute paths and
  Slurm accounts in `src/`, `tests/`, `tools/`, `examples/` (style rule 9); the privacy guard (`LUMEN_PRIVATE_PATTERNS`,
  kept outside the repository) checks staged content, commit messages and pushes (rule 13).
- **Hooks pass before a commit**: ruff format, ruff check, mypy, the two above (`pre-commit run --all-files`).
- **`tools/ci/local.sh` passes on the exact commit before it is pushed.** A change after the run is a new commit.
- **Results are bitwise.** A change meant to keep outputs identical must keep them bit for bit: the MC gate
  (`python -m lumen.compare gate --package lumen_wc|lumen_tpc`, run by `gpu.sh`) compares it with the last release on
  the same GPU. A change meant to move results fails the gate by design; it is validated by the charge and gradient
  checks and noted in `CHANGELOG.md`.
- **Generated pages are regenerated, never edited**: `python tools/docs/api_reference.py`,
  `tools/docs/errors_reference.py`, `tools/docs/format_reference.py` (unit tests fail when stale).
- Style: `docs/dev/style.md` (numbered rules the hooks cite). Only `lumen._env` reads the environment (rule 8).
- A user-visible change gets a `CHANGELOG.md` entry; a renamed or removed public name is updated in lumen-wc,
  lumen-tpc, the docs and the notebooks in the same release, with no alias left behind.

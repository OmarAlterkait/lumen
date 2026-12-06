# Installing lumen

## Requirements

- Linux and Python 3.10 to 3.13 (`python3 --version`; where the system's Python is older, `uv python install 3.12` or a
  conda environment gives one).
- For full speed, an NVIDIA GPU with a CUDA 12 driver. Without one, lumen runs on the CPU, which needs a C++ compiler
  with OpenMP on the PATH (g++; set `CXX` for another).

## Install

lumen pins exact versions of JAX and tallymap (its photon-loop engine): other versions change results bit for bit or
break derivatives. One line installs all three, in a fresh environment:

```bash
python -m venv lumen-env && source lumen-env/bin/activate
pip install "lumen[cuda,plot] @ git+https://github.com/OmarAlterkait/lumen.git@v0.2.4"
python -c "import jax, lumen; print(lumen.__version__, jax.devices())"
```

- `cuda` installs JAX's CUDA 12 plugin. On a machine without a GPU, leave it out:
  `pip install "lumen[plot] @ git+https://github.com/OmarAlterkait/lumen.git@v0.2.4"`.
- `plot` (matplotlib) adds `lumen.tools.plot` and the tutorial's figures.
- lumen and tallymap are not on PyPI; pip fetches them from GitHub (`pip install lumen` installs an unrelated package).
- The detector packages install the same way and bring lumen with them: see
  [lumen-wc](https://github.com/OmarAlterkait/lumen-wc) and [lumen-tpc](https://github.com/OmarAlterkait/lumen-tpc).

The last line prints `0.2.4` and, on a GPU machine, a `CudaDevice`. Only `CpuDevice` means JAX did not find the CUDA
driver; lumen then runs on the CPU, except in a job that expects a GPU (a Slurm GPU allocation, or
`JAX_PLATFORMS=cuda,cpu`), where it raises `DeviceError` instead ([errors](../reference/errors.md)). With
`JAX_PLATFORMS=cuda` alone JAX has no backend to fall back to and fails at its first operation, with an
`AssertionError` after its plugin's `cuInit` error, which lumen then keeps in the log.

To work on lumen itself, see [`docs/dev/README.md`](../dev/README.md) (an editable install with the families).

### When it fails

| What you see | Cause and fix |
|---|---|
| `OSError: [Errno 28] No space left on device` during `pip install` | pip builds in `TMPDIR`, which needs about 6 GB free: `export TMPDIR=/a/disk/with/space` |
| your HOME quota fills | pip's cache, `~/.cache/pip`, holds about 3 GB after the `[cuda]` install: set `PIP_CACHE_DIR` or add `--no-cache-dir` |
| `Jax plugin configuration error ... cuInit` traceback on a machine without a GPU | `[cuda]` is installed there. Harmless where no GPU is expected; lumen drops it once imported (import lumen before your first `jax.devices()`); `JAX_LOGGING_LEVEL=CRITICAL` silences it with every other JAX message. Or install without `[cuda]` |
| `UnsupportedError` from tallymap on the CPU | no C++ compiler with OpenMP: install g++ (or set `CXX`) |
| a traced run fails under `JAX_PLATFORMS=cuda` | keep the CPU too: `JAX_PLATFORMS=cuda,cpu` (lumen's overflow check is a host callback, which JAX 0.6.2 places on a CPU device) |

The environment is about 6 GB with `[cuda]`, 1 GB without.

## CPU or GPU

`lumen.simulate(..., backend=)` picks where the photon loop runs: `"auto"` (the default) uses the GPU when there is
one, else the CPU; `"cpu"` compiles it into C++ with OpenMP (on a GPU machine too); `"xla"` runs it in plain JAX, with
no compiler, slowly (tests and small photon counts only). How fast a full detector runs on the CPU:
[known limits](../explanation/known-limits.md#a-full-detector-on-the-cpu).

## Caches and directories

lumen keeps compiled kernels and converted detectors in a cache, by default in the system's temporary directory, which
is gone after a reboot and, on a cluster, is often a node's local disk emptied after each job. Point it at a disk with
space, and name a directory for your calibrations:

```bash
export LUMEN_CACHE=/path/with/space/lumen-cache
export LUMEN_DETECTORS=/path/to/your/calibrations
```

| Variable | What | Default |
|---|---|---|
| `LUMEN_CACHE` | lumen's cache root | `lumen-<user>` in the system's temporary directory (never under HOME) |
| `LUMEN_DETECTORS` | where calibrations are saved and found (a search path) | none |
| `LUMEN_DATA` | the reference data of the checks and the families' notebooks: Geant4 events fetched from the release assets (each checked by its sha256) and the references you build ([references](references.md)) | `$LUMEN_CACHE/data` |
| `LUMEN_ASSETS` | a mirror of the release assets (a base URL, `file://` too), fetched from instead of GitHub | none (GitHub) |
| `TALLYMAP_CACHE` | tallymap's compiled kernels | `$LUMEN_CACHE/tallymap` |
| `JAX_COMPILATION_CACHE_DIR` | JAX's own persistent compilation cache: set it, with `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0`, to reuse compiled programs in new processes | none |
| `CUDA_CACHE_PATH` | the NVIDIA driver's cache | `~/.nv/ComputeCache` (set it if HOME is small) |

## Compile time and photon counts

The first run of a detector compiles its photon loop: the tutorial's whole first hour takes 83 s with an empty cache
and 46 s with a full one, on an A100-40GB. Converting a detector with tens of thousands of sensors takes minutes, once.
How many photons you need: [choosing the photon count](../tutorial/first-hour.md#2-simulate-and-what-the-numbers-mean),
and check `Light.arrivals_error`.

## Memory

- **GPU.** JAX takes a fixed share of the GPU's memory at its first use (`XLA_PYTHON_CLIENT_MEM_FRACTION`, 0.75 by
  default). lumen checks a run's memory before the launch, splits a run that does not fit into smaller launches, and
  raises `MemoryError` when even one does not fit, naming what does not: free what other arrays hold on the device
  (an earlier run's outputs count against it), raise the fraction (for example to 0.9), or do what the message lists.
  Derivatives take the most: each tangent keeps its own copy of the photon state.
- **CPU.** lumen plans for the machine's available memory, or a batch job's or container's limit (read from the cgroup,
  else from Slurm's `SLURM_MEM_PER_*` variables). Inside `apptainer exec --cleanenv` under Slurm it sees neither:
  bind the host's cgroup (`-B /sys/fs/cgroup`) so it does not plan beyond the job's limit.

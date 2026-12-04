# Installing lumen

## Requirements

- Linux with an **NVIDIA GPU** and a **CUDA 12** driver, for full speed. lumen runs its photon loop through
  [tallymap](https://github.com/OmarAlterkait/tallymap), which compiles it into a CUDA kernel on a GPU and into
  C++ with OpenMP on the CPU.
- Python 3.10 to 3.13.
- Without a GPU, lumen compiles the photon loop for the CPU (`backend="auto"`, the default, or `backend="cpu"`).
  That needs a C++ compiler with OpenMP on the PATH (install g++; set `CXX` to use another); without one, `simulate`
  raises tallymap's `UnsupportedError` saying so. `backend="xla"` runs tallymap's plain-JAX backend instead, which
  needs no compiler but compiles and runs slowly (tests and small photon counts only); it sums exactly too. On a GPU machine,
  `backend="cpu"` still runs on the CPU, and its results come back to the GPU. How fast a full detector runs on the CPU:
  [known limits](../explanation/known-limits.md#a-full-detector-on-the-cpu).

## Install

lumen pins exact versions of JAX and tallymap. Other versions change the photon loop's results bit for bit, or break
its reverse-mode derivatives. One line installs lumen with both, in a fresh environment:

```bash
python -m venv /path/to/envs/lumen && source /path/to/envs/lumen/bin/activate
pip install "lumen[cuda] @ git+https://github.com/OmarAlterkait/lumen.git"
python -c "import jax, lumen; print(lumen.__version__, jax.devices())"
```

That is the latest release: the repository's `main` moves only at releases. For a fixed version, name its tag:
`pip install "lumen[cuda,plot] @ git+https://github.com/OmarAlterkait/lumen.git@v0.2.4"`. The `plot` extra
(matplotlib) adds `lumen.tools.plot` and the tutorial's figures. lumen is not on PyPI: `pip install lumen` installs an
unrelated package.

`jax[cuda12]` (the `cuda` extra) provides everything tallymap needs on a GPU. tallymap is not on PyPI; lumen's
dependency names its tag on GitHub: `tallymap @ git+https://github.com/OmarAlterkait/tallymap.git@v0.9.3`. The first GPU run also builds a
small C++ launch shim, so a C++17 compiler must be on the PATH once.
Without `[cuda]` (plain `jax`), lumen runs on the CPU only.

The last line should list a `CudaDevice`. If it lists only `CpuDevice`, JAX did not find the CUDA driver. lumen still
runs in that case, on the CPU. A job that expects a GPU and does not get one raises `DeviceError` instead
([errors](../reference/errors.md)). To limit JAX to the GPU, keep the CPU with it, `JAX_PLATFORMS=cuda,cpu`: under
`JAX_PLATFORMS=cuda` alone, a traced run's overflow check (`lumen.run.guard`, a host callback) fails inside `jax.jit` or
`jax.vmap`, since JAX 0.6.2 places a host callback's inputs on a CPU device.

On a machine without a GPU, install without `[cuda]`. With `[cuda]` there, JAX's CUDA plugin fails (`cuInit`) at
JAX's first use of a device and logs a "Jax plugin configuration error" traceback; it is harmless, and lumen drops it
once imported (import lumen before your first `jax.devices()`). `JAX_LOGGING_LEVEL=CRITICAL` silences it in any
case, with every other JAX message.

To work on lumen itself, install a clone editable (see `docs/dev/README.md`):

```bash
git clone https://github.com/OmarAlterkait/lumen.git
pip install -e "lumen[cuda,dev]"
```

## Caches and directories

lumen keeps compiled kernels and converted detectors in a cache, by default in the system's temporary directory (gone
after a reboot). Point the cache at a disk with some space to keep it, and name a directory for your calibrations:

```bash
export LUMEN_CACHE=/path/with/space/lumen-cache
export LUMEN_DETECTORS=/path/to/your/calibrations
```

| Variable | What | Default |
|---|---|---|
| `LUMEN_CACHE` | lumen's cache root | `lumen-<user>` in the system's temporary directory (never under HOME) |
| `TALLYMAP_CACHE` | tallymap's compiled kernels, CUDA and CPU | `$LUMEN_CACHE/tallymap` (lumen sets it before it compiles a kernel; tallymap's own default is `~/.cache/tallymap`) |
| `JAX_COMPILATION_CACHE_DIR` | JAX's persistent compilation cache (JAX's own setting; lumen sets nothing). Set it, with `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0` (lumen's programs each compile in under JAX's 1 s threshold), to reuse compiled programs in new processes | none (JAX's: no persistent cache) |
| `CUDA_CACHE_PATH` | the NVIDIA driver's own cache | `~/.nv/ComputeCache` (set it if HOME is small) |
| `LUMEN_DETECTORS` | where calibrations are saved and found (a search path; a detector file is loaded by its path) | none |
| `LUMEN_DATA` | reference data of the validation checks and the families' notebooks: fetched there on first use from the release assets, each file checked by its sha256 | `$LUMEN_CACHE/data` |
| `LUMEN_ASSETS` | a mirror of the release assets (a base URL, `file://` too, holding the archives under their own names): reference data is fetched from it instead of GitHub, still checked by its sha256 | none (GitHub) |

On a cluster, the temporary directory is often a node's local disk, emptied after the job: set `LUMEN_CACHE` (or
`LUMEN_DATA`) to a shared disk, or every job converts and compiles again and does not find the references an earlier
job built. pip, not lumen, writes to HOME: its cache, `~/.cache/pip`, holds about 3 GB after the `[cuda]` install
(set `PIP_CACHE_DIR`, or install with `--no-cache-dir`). It builds in `TMPDIR`, which needs about 6 GB free (its "No
space left on device" names no disk). The environment itself is about 6 GB with `[cuda]`, 1 GB without.

## Compile time and photon counts

The first run of a detector compiles its photon loop: the tutorial's whole first hour takes 79 s with an empty cache
and 40 s with a full one, on an A100-40GB. Later runs reuse the cache, in new
processes too when JAX's persistent cache is set (`JAX_COMPILATION_CACHE_DIR`, above). Converting a detector with
tens of thousands of sensors takes minutes, once. How many photons you need depends on the light per sensor; see [choosing the photon count](../tutorial/first-hour.md) in the tutorial, and check
`Light.arrivals_error`.

## GPU memory

JAX takes a fixed share of the GPU's memory at its first use (`XLA_PYTHON_CLIENT_MEM_FRACTION`, 0.75 by default), and
lumen's runs must fit in it. Derivatives take the most: several tangents batched with `jax.vmap` over one `jax.jvp`
keep the photon state once per tangent. lumen checks a run's memory before the launch and raises `MemoryError` when it
does not fit; on a small card, raise `XLA_PYTHON_CLIENT_MEM_FRACTION` (for example to 0.8) or use fewer samples per
run.

## Host memory

On the CPU (and for the xla backend where JAX runs on the CPU) a run's memory is the machine's available memory
(`MemAvailable`), and under a memory limit no more than the limit less what is held against it. The limit is read from
the process's cgroup (a batch job's, or a container's); where no cgroup with a limit is visible, from the batch
system: Slurm's `SLURM_MEM_PER_NODE`, or `SLURM_MEM_PER_CPU` or `SLURM_MEM_PER_GPU` times the CPUs or GPUs on the
node, less this process's resident memory. A container such as `apptainer exec` mounts its own `/sys` without the
cgroup filesystem, so inside one under Slurm the job's limit comes from those variables; `--cleanenv` removes them,
and then lumen sees no limit and plans for the whole machine (bind the host's `/sys/fs/cgroup` into the container,
`-B /sys/fs/cgroup`, to give it the cgroup's own numbers). A run that does not fit the memory it sees is planned in
smaller launches, or raises `MemoryError`; one planned beyond a limit lumen cannot see is killed by the system.

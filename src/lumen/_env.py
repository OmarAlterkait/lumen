"""The only place lumen reads the environment (style rule 8).

What it reads, and the function that reads it:

- ``LUMEN_DATA`` (``data_dir``): where shared reference data lives; unset, ``data`` under the cache root.
- ``LUMEN_ASSETS`` (``assets_url``): a mirror of the reference products' release assets, a base URL (``file://``
  too) holding the archives under their own file names; unset, each product is fetched from its manifest's URL.
- ``LUMEN_DETECTORS`` (``detector_path``): a search path (``os.pathsep``-separated) of calibrations: where
  ``save_calibration`` writes and a calibration's parents are found (a detector file is loaded by its path).
- ``LUMEN_CACHE`` (``cache_dir``): the per-user cache root; unset, ``lumen-<user>`` in the system's temporary
  directory. One rule for every cache: lumen's defaults are under this root, never under HOME (a small, shared quota
  on clusters); a directory you name yourself is used as named.
- ``JAX_PLATFORMS``, else Slurm's ``SLURM_JOB_GPUS``, ``SLURM_STEP_GPUS``, ``SLURM_GPUS_ON_NODE`` (``gpu_expected``):
  whether a GPU is expected, so a run that expects one never falls back to the CPU silently (``DeviceError``).
- the process's memory limit (``_limit``): the nearest cgroup limit, its own or an ancestor's; where no limited
  cgroup is visible (a container that mounts its own /sys without the cgroup filesystem), Slurm's
  ``SLURM_MEM_PER_NODE``, ``SLURM_MEM_PER_CPU`` x ``SLURM_CPUS_ON_NODE`` or ``SLURM_MEM_PER_GPU`` x
  ``SLURM_GPUS_ON_NODE``; else the RAM. What it leaves now (``host_available``): a CPU run's memory.
- ``LUMEN_GATE_ENVS`` (``gate_envs``): where the MC gate installs a base ref's environment; unset, ``gate`` under the
  cache root. The gate's coordinating process runs JAX on the CPU (``gate_parent``, ``gate_parent_environment``: it
  re-executes itself with ``JAX_PLATFORMS=cpu``, keeping the caller's value in ``LUMEN_GATE_PLATFORMS``), so the device
  is the sides' alone; ``child_environment`` gives a side the caller's platforms back, and, for the base side, this
  environment less what would leak packages or caches into it.
- ``LUMEN_SIM_TOOLCHAIN`` (``sim_toolchain``): the tool chain file of the lumen-sim image (Geant4, ROOT, WCSim;
  set by the image), which a reference recipe's key hashes (``lumen.compare.recipes``); and the image a process runs
  in (``container``: Apptainer's ``APPTAINER_CONTAINER``, else ``SINGULARITY_CONTAINER``), recorded with a reference.
- ``TALLYMAP_CACHE`` (``tallymap_cache``): tallymap's kernel cache (CUDA and CPU kernels); unset,
  ``<cache root>/tallymap`` (set here for tallymap).

lumen sets nothing in JAX's configuration: JAX's persistent compilation cache is JAX's own setting
(``JAX_COMPILATION_CACHE_DIR``, ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS``, read by JAX; docs/howto/install.md).
The one exception is asked for: a detector package's test process (``lumen.testing.pytest_configure``) defaults
``XLA_PYTHON_CLIENT_PREALLOCATE`` to false (``no_preallocation``), as it shares the GPU with its notebooks' kernels.
"""

from __future__ import annotations

import getpass
import os
import tempfile
from pathlib import Path

TALLYMAP_CACHE = "TALLYMAP_CACHE"  # read by tallymap itself; set here when unset


def data_dir() -> Path:
    """Return the shared reference-data directory: ``LUMEN_DATA``, else ``data`` under the cache root."""
    value = os.environ.get("LUMEN_DATA")
    return Path(value) if value else cache_dir() / "data"


def assets_url() -> str | None:
    """Return the base URL of a mirror of the reference products' release assets (``LUMEN_ASSETS``), or None."""
    return os.environ.get("LUMEN_ASSETS") or None


def sim_toolchain() -> Path | None:
    """Return the lumen-sim image's tool chain file (``LUMEN_SIM_TOOLCHAIN``), or None outside that image."""
    value = os.environ.get("LUMEN_SIM_TOOLCHAIN")
    return Path(value) if value else None


def container() -> str | None:
    """Return the container image this process runs in (Apptainer's or Singularity's variable), or None."""
    return os.environ.get("APPTAINER_CONTAINER") or os.environ.get("SINGULARITY_CONTAINER") or None


def tool_environment(**extra: str) -> dict[str, str]:
    """Return this process's environment with ``extra`` added: a reference tool's run's (``lumen.compare.recipes``)."""
    return dict(os.environ, **extra)


def detector_path() -> tuple[Path, ...]:
    """Return the directories searched for calibrations, in order."""
    value = os.environ.get("LUMEN_DETECTORS", "")
    return tuple(Path(p) for p in value.split(os.pathsep) if p)


def cache_dir() -> Path:
    """Return the per-user cache root: ``LUMEN_CACHE``, else ``lumen-<user>`` in the system's temporary directory."""
    value = os.environ.get("LUMEN_CACHE")
    return Path(value) if value else Path(tempfile.gettempdir()) / f"lumen-{getpass.getuser()}"


GPU_ALLOCATED = ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS")  # Slurm's GPU ids of the allocation (non-empty: a GPU)
GPU_COUNT = "SLURM_GPUS_ON_NODE"  # Slurm's number of GPUs allocated on this node


def gpu_expected() -> str | None:
    """Return why a GPU is expected here (the environment), or None.

    ``JAX_PLATFORMS`` decides when it is set (naming cuda or gpu: expected; naming only others, e.g. cpu: not);
    otherwise a Slurm GPU allocation (``GPU_ALLOCATED`` non-empty, or ``GPU_COUNT`` above 0) expects one.
    """
    platforms = os.environ.get("JAX_PLATFORMS", "")
    if platforms:
        named = {p.strip() for p in platforms.lower().split(",")}
        return f"JAX_PLATFORMS={platforms}" if named & {"cuda", "gpu"} else None
    for v in GPU_ALLOCATED:
        if os.environ.get(v, "").strip():
            return f"{v}={os.environ[v]}"
    count = os.environ.get(GPU_COUNT, "").strip()
    return f"{GPU_COUNT}={count}" if count.isdigit() and int(count) > 0 else None


CGROUP = Path("/sys/fs/cgroup")  # the cgroup filesystem (v2 unified, or v1 with a "memory" hierarchy)
PROC_CGROUP = Path("/proc/self/cgroup")  # this process's cgroup paths
MEMINFO = Path("/proc/meminfo")  # the machine's memory: MemAvailable counts reclaimable page cache as available
PROC_STATUS = Path("/proc/self/status")  # this process's resident memory (VmRSS)
# Slurm's memory request of the job on this node, in MB: (variable, the count it is per: None, or the variable naming
# the CPUs or GPUs on this node); one of them is set when a job asked for memory, 0 meaning all of the node's
SLURM_MEMORY = (
    ("SLURM_MEM_PER_NODE", None),
    ("SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"),
    ("SLURM_MEM_PER_GPU", "SLURM_GPUS_ON_NODE"),
)


def _number(f: Path) -> float | None:
    """Return a cgroup file's number, None when it is missing or not a number (v2's "max": no limit)."""
    try:
        v = f.read_text().strip()
    except OSError:
        return None
    return float(v) if v.isdigit() else None


def _limited_cgroup() -> tuple[float, float] | None:
    """Return (limit, bytes in use that cannot be reclaimed) of the nearest cgroup with a memory limit, this process's
    own or an ancestor (a Slurm job's limit sits on the job, its steps below it); None when no visible one has a
    limit. In use: the cgroup's usage less its inactive file cache, which the kernel reclaims before it would refuse
    an allocation (cgroup v2 ``memory.current`` - ``inactive_file``; v1 ``memory.usage_in_bytes`` -
    ``total_inactive_file``)."""
    try:
        own = [ln.split(":", 2) for ln in PROC_CGROUP.read_text().splitlines()]
    except OSError:
        return None
    for root, path, files in [(CGROUP, p, ("memory.max", "memory.current", "inactive_file"))
                              for i, c, p in own if i == "0" and c == ""] + [
                              (CGROUP / "memory", p, ("memory.limit_in_bytes", "memory.usage_in_bytes",
                                                      "total_inactive_file"))
                              for _, c, p in own if "memory" in c.split(",")]:  # fmt: skip
        parts = [x for x in path.split("/") if x]
        for k in range(len(parts), -1, -1):  # the cgroup itself, then each ancestor up to the root
            d = root.joinpath(*parts[:k])
            limit, used = _number(d / files[0]), _number(d / files[1])
            if limit is None or used is None or limit >= host_ram():  # (v1 writes a huge number for no limit)
                continue
            try:
                stat = dict(ln.split() for ln in (d / "memory.stat").read_text().splitlines())
                used -= float(stat.get(files[2], 0.0))
            except (OSError, ValueError):
                pass
            return limit, max(used, 0.0)
    return None


def host_ram() -> float:
    """Return the machine's RAM in bytes."""
    return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))


def _resident() -> float | None:
    """Return this process's resident memory in bytes (``VmRSS``), None when it cannot be read."""
    try:
        st = dict(ln.split(":", 1) for ln in PROC_STATUS.read_text().splitlines() if ":" in ln)
        return float(st["VmRSS"].split()[0]) * 1024.0
    except (OSError, KeyError, ValueError):
        return None


def _slurm_limit() -> tuple[float, str] | None:
    """Return (bytes, the variables read) of Slurm's memory request for this job on this node (``SLURM_MEMORY``), None
    when none is set or it is 0 (the whole node)."""
    for var, per in SLURM_MEMORY:
        mb, n = os.environ.get(var, "").strip(), os.environ.get(per, "").strip() if per else "1"
        if mb.isdigit() and n.isdigit():
            b = float(mb) * 2.0**20 * int(n)
            return (b, var + (f" x {per}" if per else "")) if b > 0 else None
    return None


def _limit() -> tuple[float, float, str] | None:
    """Return (limit, bytes held that cannot be reclaimed, where the limit was read) of this process's memory limit,
    None when none is known: the nearest limited cgroup (``_limited_cgroup``); where none is visible, Slurm's request
    (``_slurm_limit``: a container that mounts its own /sys has no cgroup filesystem, and the job's limit is enforced
    outside it), less this process's resident memory (the job's other processes are not visible
    there)."""
    lim = _limited_cgroup()
    if lim is not None:
        return lim[0], lim[1], "cgroup"
    slurm = _slurm_limit()
    if slurm is None:
        return None
    return slurm[0], _resident() or 0.0, slurm[1]


def host_available() -> float:
    """Return the bytes of host memory available to this process now: the machine's available memory
    (``MemAvailable``, reclaimable page cache counted as available) and, under a known limit (``_limit``), no more
    than the limit less what is held against it and cannot be reclaimed. Without a limit a cgroup's usage is not
    subtracted: it counts page cache, which on a CI runner (every process of the job in one cgroup, after the installs)
    is most of the RAM, and left a run no memory at all. The memory of a device without memory statistics (the CPU),
    as a GPU's limit less JAX's use is."""
    try:
        info = dict(ln.split(":", 1) for ln in MEMINFO.read_text().splitlines() if ":" in ln)
        out = float(info["MemAvailable"].split()[0]) * 1024.0
    except (OSError, KeyError, ValueError):
        out = host_ram()
    lim = _limit()
    if lim is not None:
        out = min(out, lim[0] - lim[1])
    return max(out, 0.0)


def host_note() -> str:
    """Return the numbers ``host_available`` decides from, for an error message: the machine's ``MemAvailable``, the
    nearest cgroup memory limit and the bytes it holds that cannot be reclaimed (or that none has a limit), and this
    process's resident memory (``VmRSS``)."""
    gb = lambda b: f"{b / 1e9:.2f} GB"  # noqa: E731
    try:
        info = dict(ln.split(":", 1) for ln in MEMINFO.read_text().splitlines() if ":" in ln)
        avail = gb(float(info["MemAvailable"].split()[0]) * 1024.0)
    except (OSError, KeyError, ValueError):
        avail = "unknown"
    rss = _resident()
    lim = _limit()
    cg = "no memory limit known" if lim is None else f"memory limit {gb(lim[0])} ({lim[2]}), {gb(lim[1])} of it held"
    return (f"host MemAvailable {avail} of {gb(host_ram())} RAM, {cg}, this process "
            f"{'unknown' if rss is None else gb(rss)} resident")  # fmt: skip


def tallymap_cache() -> Path:
    """Return tallymap's kernel cache (CUDA and CPU): ``TALLYMAP_CACHE``, else ``<cache root>/tallymap``, set for it."""
    value = os.environ.get(TALLYMAP_CACHE)
    path = Path(value) if value else cache_dir() / "tallymap"
    os.environ[TALLYMAP_CACHE] = str(path)
    return path


def no_preallocation() -> None:
    """Have JAX take this process's device memory as it needs it (``XLA_PYTHON_CLIENT_PREALLOCATE=false``, unless
    set), before its first operation: for a process sharing the GPU with others (``lumen.testing.pytest_configure``)."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def gate_envs() -> Path:
    """Return where the MC gate installs a base ref's environment: ``LUMEN_GATE_ENVS``, else ``gate`` under the cache
    root."""
    value = os.environ.get("LUMEN_GATE_ENVS")
    return Path(value) if value else cache_dir() / "gate"


GATE_PLATFORMS = "LUMEN_GATE_PLATFORMS"  # the caller's JAX_PLATFORMS while the gate's coordinator runs on the CPU


def gate_parent() -> bool:
    """Return whether this process is the MC gate's coordinator, re-run on the CPU (``gate_parent_environment``)."""
    return GATE_PLATFORMS in os.environ


def gate_parent_environment() -> dict[str, str]:
    """Return the environment the gate's coordinator re-executes in: JAX on the CPU, the caller's platforms kept."""
    return dict(os.environ, JAX_PLATFORMS="cpu", **{GATE_PLATFORMS: os.environ.get("JAX_PLATFORMS", "")})


def child_environment(
    path: list[str] | None = None, caches: tuple[str, ...] = (), cache: str | Path | None = None
) -> dict[str, str]:
    """Return the environment of a gate side: the caller's JAX platforms back (``gate_parent_environment``); with
    ``path`` (the base side) one that imports only its own packages: no PYTHONPATH, PYTHONHOME, VIRTUAL_ENV or user
    site from here, ``path`` as its PYTHONPATH, each of ``caches`` under ``cache`` (its own)."""
    env = dict(os.environ)
    platforms = env.pop(GATE_PLATFORMS, None)
    if platforms is not None:
        env.pop("JAX_PLATFORMS", None)
        if platforms:
            env["JAX_PLATFORMS"] = platforms
    if path is None:
        return env
    env = {k: v for k, v in env.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONNOUSERSITE"] = "1"
    if path:
        env["PYTHONPATH"] = os.pathsep.join(str(x) for x in path)
    if cache is not None:
        env.update({k: str(Path(cache) / k.lower()) for k in caches})
    return env

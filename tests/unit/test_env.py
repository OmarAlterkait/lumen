"""The environment reads and the atomic cache writes."""

import os
import sys
import threading
from pathlib import Path

import pytest

from lumen import _cache, _env


def test_cache_dir_order(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMEN_CACHE", str(tmp_path / "c"))
    assert _env.cache_dir() == tmp_path / "c"
    monkeypatch.delenv("LUMEN_CACHE")
    (tmp_path / "x").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "x"))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", None)  # read TMPDIR again
    root = _env.cache_dir()
    assert root.parent == tmp_path / "x" and root.name.startswith("lumen-")  # one rule: never under HOME by default
    assert Path.home().resolve() not in root.resolve().parents


def test_detector_path_and_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMEN_DETECTORS", os.pathsep.join([str(tmp_path / "a"), "", str(tmp_path / "b")]))
    assert _env.detector_path() == (tmp_path / "a", tmp_path / "b")
    monkeypatch.delenv("LUMEN_DATA", raising=False)
    monkeypatch.setenv("LUMEN_CACHE", str(tmp_path / "c"))
    assert _env.data_dir() == tmp_path / "c" / "data"  # unset: under the cache root
    monkeypatch.setenv("LUMEN_DATA", str(tmp_path / "d"))
    assert _env.data_dir() == tmp_path / "d"


def test_atomic_write_leaves_no_partial_file(tmp_path):
    p = tmp_path / "e" / "blob.bin"
    _cache.write_bytes(p, b"x" * 1000)
    assert p.read_bytes() == b"x" * 1000
    assert [q.name for q in p.parent.iterdir()] == ["blob.bin"]


def test_concurrent_directory_builds_keep_one_complete_entry(tmp_path):
    target = tmp_path / "build" / "key"
    errors = []

    def build(i):
        try:
            with _cache.directory(target) as d:
                (Path(d) / "a.npy").write_bytes(b"same content")
                (Path(d) / "b.json").write_text("{}")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=build, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(q.name for q in target.iterdir()) == ["a.npy", "b.json"]
    assert [q.name for q in target.parent.iterdir()] == ["key"]


def test_the_tallymap_cache_is_under_the_cache_root(monkeypatch, tmp_path):
    monkeypatch.delenv("TALLYMAP_CACHE", raising=False)
    monkeypatch.setenv("LUMEN_CACHE", str(tmp_path / "c"))
    assert _env.tallymap_cache() == tmp_path / "c" / "tallymap"
    assert os.environ["TALLYMAP_CACHE"] == str(tmp_path / "c" / "tallymap")  # noqa: TID251 -- what tallymap reads
    monkeypatch.setenv("TALLYMAP_CACHE", str(tmp_path / "mine"))
    assert _env.tallymap_cache() == tmp_path / "mine"  # a directory named by the user is used as named


def test_every_kernel_lumen_compiles_is_cached_under_its_cache_root_never_in_home(tmp_path):
    """A kernel compiled outside the photon loop (``vmap_runner``: the placement check at conversion) lands under
    ``LUMEN_CACHE``, not tallymap's default ``~/.cache/tallymap`` (NEW-8: lumen set TALLYMAP_CACHE in the loop only)."""
    import subprocess
    import sys

    code = (
        "import jax.numpy as jnp\n"
        "from lumen import run\n"
        "name = run.resolve_backend('cpu')[0]\n"
        "f = run.vmap_runner(lambda tl, x: tl.add('z', 0, x), {'z': run.sum_output(1)}, name)\n"
        "f(jnp.ones(4, jnp.float32))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("TALLYMAP_")}  # noqa: TID251 -- the child's env
    env.update(HOME=str(tmp_path / "home"), LUMEN_CACHE=str(tmp_path / "cache"), JAX_PLATFORMS="cpu")
    (tmp_path / "home").mkdir()
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-3000:]
    assert not (tmp_path / "home" / ".cache").exists(), sorted(str(p) for p in (tmp_path / "home").rglob("*"))
    assert any((tmp_path / "cache" / "tallymap" / "host").glob("k_*.so"))


def test_jax_s_cuda_plugin_traceback_without_a_gpu_is_dropped_and_nothing_else(monkeypatch):
    """With ``lumen[cuda]`` on a machine without a GPU, jax 0.6.2 logs a traceback (its CUDA plugin's ``cuInit``
    fails) at its first backend use; ``import lumen`` drops that record and keeps every other one of the logger's.
    Where a GPU is expected the record is kept: it is the one explanation of the failure (``JAX_PLATFORMS=cuda``:
    jax then fails at its first operation with a bare AssertionError)."""
    import logging

    import lumen  # noqa: F401 -- installs the filter
    from lumen import _env

    monkeypatch.setattr(_env, "gpu_expected", lambda: None)

    def record(msg, exc):
        try:
            raise exc
        except RuntimeError:
            info = sys.exc_info()
        return logging.LogRecord("jax._src.xla_bridge", logging.ERROR, "xla_bridge.py", 444, msg,
                                 ("jax_plugins.xla_cuda12",), info)  # fmt: skip

    log = logging.getLogger("jax._src.xla_bridge")
    calling = "Jax plugin configuration error: Exception when calling %s.initialize()"
    no_gpu = RuntimeError("Unable to initialize backend 'cuda': INTERNAL: cuInit(0) failed: Unknown CUDA error 303")
    assert not log.filter(record(calling, no_gpu))
    monkeypatch.setattr(_env, "gpu_expected", lambda: "JAX_PLATFORMS=cuda")
    assert log.filter(record(calling, no_gpu))
    assert log.filter(record(calling, RuntimeError("plugin version 0.6.0 does not match jaxlib 0.6.2")))
    gone = "Jax plugin configuration error: Plugin module %s does not exist"
    missing = logging.LogRecord("jax._src.xla_bridge", logging.WARNING, "xla_bridge.py", 434, gone, ("x",), None)
    assert log.filter(missing)


def test_importing_lumen_leaves_jax_s_compilation_cache_alone(tmp_path):
    """``import lumen`` sets nothing in JAX's configuration: the persistent cache is JAX's own (its variables)."""
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_")}  # noqa: TID251 -- the child's env
    env["JAX_PLATFORMS"] = "cpu"
    code = ("import jax; c = jax.config; before = (c.jax_compilation_cache_dir, "
            "c.jax_persistent_cache_min_compile_time_secs); import lumen; "
            "print(before == (c.jax_compilation_cache_dir, c.jax_persistent_cache_min_compile_time_secs), "
            "c.jax_compilation_cache_dir)")  # fmt: skip
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["True", "None"], r.stdout


def test_the_version_is_the_source_tree_s_not_another_install_s(monkeypatch):
    """An installed lumen whose metadata describes another tree (an editable install elsewhere) does not name the
    version of the lumen imported: the tree's own version does (git describe, else its archive's describe-name)."""
    import json

    import lumen

    class Other:
        version = "9.9.9"

        def read_text(self, name):
            return json.dumps({"url": "file:///nowhere/else", "dir_info": {"editable": True}})

        def locate_file(self, name):
            return Path("/nowhere/else") / name

    monkeypatch.setattr(lumen, "distribution", lambda name: Other())
    v = lumen._version()
    assert v != "9.9.9" and (v == "0.0.0" or v[0].isdigit()), v


def _host(monkeypatch, tmp_path, cgroup: str, files: dict, available_gb: float, slurm: dict | None = None,
          resident_gb: float = 0.5):  # fmt: skip
    """Point lumen._env at a fake /proc/self/cgroup, cgroup tree, /proc/meminfo, /proc/self/status and Slurm's memory
    variables (``slurm``, none by default); {relative path: text}."""
    from lumen import _env

    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "self_cgroup").write_text(cgroup)
    (tmp_path / "meminfo").write_text(f"MemTotal: 16000000 kB\nMemAvailable: {int(available_gb * 1e9 / 1024)} kB\n")
    (tmp_path / "status").write_text(f"Name: python\nVmRSS: {int(resident_gb * 1e9 / 1024)} kB\n")
    for var in (
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_ON_NODE",
        "SLURM_MEM_PER_GPU",
        "SLURM_GPUS_ON_NODE",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in (slurm or {}).items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(_env, "PROC_STATUS", tmp_path / "status", raising=False)  # (lumen 0.2.3 read it in place)
    for rel, text in files.items():
        f = tmp_path / "cg" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    monkeypatch.setattr(_env, "PROC_CGROUP", tmp_path / "self_cgroup")
    monkeypatch.setattr(_env, "CGROUP", tmp_path / "cg")
    monkeypatch.setattr(_env, "MEMINFO", tmp_path / "meminfo")
    monkeypatch.setattr(_env, "host_ram", lambda: 16e9)
    return _env


def test_a_cgroup_s_usage_counts_only_under_its_limit(monkeypatch, tmp_path):
    """A CI runner: every process of the job, and the page cache of its installs, in one cgroup without a limit
    (memory.max "max"), its memory.current near the RAM. Its usage is not subtracted: the run has the machine's
    available memory (the CPU unit tier on GitHub's 16 GB runners found no room for one record before)."""
    g = 1e9
    env = _host(monkeypatch, tmp_path, "0::/system.slice/runner.service\n",
                {"system.slice/runner.service/memory.max": "max\n",
                 "system.slice/runner.service/memory.current": f"{int(15.5 * g)}\n"}, 8.0)  # fmt: skip
    assert env._limit() is None
    assert env.host_available() == pytest.approx(8 * g, rel=1e-6)


def test_the_memory_limit_is_the_nearest_above_the_process_and_reclaims_its_cache(monkeypatch, tmp_path):
    """A Slurm job: the limit sits on the job's cgroup, the process in a step below it. The limit is found there, and
    what the job holds counts without its inactive file cache (the kernel reclaims it first); cgroup v1 too, whose
    huge limit means none."""
    g = 1e9
    job = "system.slice/slurmstepd.scope/job_7"
    env = _host(monkeypatch, tmp_path, f"0::/{job}/step_batch/user/task_0\n",
                {f"{job}/memory.max": f"{int(4 * g)}\n", f"{job}/memory.current": f"{int(3.5 * g)}\n",
                 f"{job}/memory.stat": f"anon {int(1.5 * g)}\ninactive_file {int(2 * g)}\n",
                 f"{job}/step_batch/memory.max": "max\n",
                 f"{job}/step_batch/memory.current": "1\n"}, 100.0)  # fmt: skip
    assert env._limit()[0] == 4 * g
    assert env.host_available() == pytest.approx(2.5 * g, rel=1e-6)  # 4 - (3.5 - 2)
    env = _host(monkeypatch, tmp_path / "v1", "5:memory:/job_8\n",
                {"memory/job_8/memory.limit_in_bytes": "9223372036854771712\n",
                 "memory/job_8/memory.usage_in_bytes": f"{int(15 * g)}\n"}, 6.0)  # fmt: skip
    assert env._limit() is None and env.host_available() == pytest.approx(6 * g, rel=1e-6)


def test_a_slurm_job_s_memory_is_its_limit_where_no_cgroup_is_visible(monkeypatch, tmp_path):
    """A container that mounts its own /sys has no cgroup filesystem (an empty /sys/fs/cgroup), while the job's cgroup
    limit is enforced outside it: the limit is Slurm's request (per node, or per CPU or per GPU times those on the
    node, in MB) less this process's resident memory, not the node's MemAvailable. A visible limited cgroup wins; a
    request of 0 (the whole node) and no request are no limit."""
    g, mib = 1e9, 2.0**20
    job = "0::/system.slice/slurmstepd.scope/job_7/step_batch/user/task_0\n"
    env = _host(monkeypatch, tmp_path / "node", job, {}, 1500.0, {"SLURM_MEM_PER_NODE": "8192"})
    assert env._limit()[0] == 8192 * mib
    assert env.host_available() == pytest.approx(8192 * mib - 0.5 * g, rel=1e-6)
    assert "SLURM_MEM_PER_NODE" in env.host_note()
    env = _host(monkeypatch, tmp_path / "cpu", job, {}, 1500.0,
                {"SLURM_MEM_PER_CPU": "2048", "SLURM_CPUS_ON_NODE": "4"}, resident_gb=1.0)  # fmt: skip
    assert env.host_available() == pytest.approx(8192 * mib - 1.0 * g, rel=1e-6)
    env = _host(monkeypatch, tmp_path / "gpu", job, {}, 1500.0,
                {"SLURM_MEM_PER_GPU": "4096", "SLURM_GPUS_ON_NODE": "2"})  # fmt: skip
    assert env._limit()[0] == 8192 * mib
    env = _host(monkeypatch, tmp_path / "all", job, {}, 1500.0, {"SLURM_MEM_PER_NODE": "0"})
    assert env.host_available() == pytest.approx(1500 * g, rel=1e-6)
    env = _host(monkeypatch, tmp_path / "none", job, {}, 1500.0)
    assert env.host_available() == pytest.approx(1500 * g, rel=1e-6)
    seen = "system.slice/slurmstepd.scope/job_7"
    env = _host(monkeypatch, tmp_path / "seen", job, {f"{seen}/memory.max": f"{int(4 * g)}\n",
                                                       f"{seen}/memory.current": f"{int(1 * g)}\n"},
                1500.0, {"SLURM_MEM_PER_NODE": "8192"})  # fmt: skip
    assert env._limit()[0] == 4 * g and env.host_available() == pytest.approx(3 * g, rel=1e-6)

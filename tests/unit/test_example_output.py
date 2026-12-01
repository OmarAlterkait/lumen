"""The example helpers write nothing into the directory they run from (examples/example_tank.py)."""

import importlib.util
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _fresh_example_tank(monkeypatch):
    """Import examples/example_tank.py anew (its output directory is read at import)."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.delitem(sys.modules, "example_tank", raising=False)
    spec = importlib.util.spec_from_file_location("example_tank", EXAMPLES / "example_tank.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "example_tank", mod)
    spec.loader.exec_module(mod)
    return mod


def test_the_tutorial_detector_is_converted_into_lumens_cache_not_the_working_directory(tmp_path, monkeypatch):
    work, cache = tmp_path / "work", tmp_path / "cache"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("LUMEN_EXAMPLES_OUT", raising=False)
    monkeypatch.setenv("LUMEN_CACHE", str(cache))
    et = _fresh_example_tank(monkeypatch)
    det = et.detector()
    assert list(work.iterdir()) == []  # the working directory is unchanged
    assert et.OUT == cache / "examples"
    assert Path(det.path).resolve().parent == (cache / "examples").resolve()

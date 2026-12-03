"""The reference pages stay true to the code: the API page is what tools/docs/api_reference.py writes from the
docstrings and lists every public name, the errors page lists every raise site's message
(tools/docs/errors_reference.py) and a public import path of each error, the format page is what
tools/docs/format_reference.py writes from the records and the layout, and the value-set page's code runs."""

import importlib
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import doc_pages

ROOT = Path(__file__).resolve().parents[2]


def test_api_page_is_generated_from_the_docstrings():
    r = subprocess.run([sys.executable, str(ROOT / "tools/docs/api_reference.py"), "--check"], capture_output=True,
                       text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_api_page_lists_every_public_name():
    import lumen

    names = [f"lumen.{n}" for n in lumen.__all__]
    for m in lumen.LAZY_MODULES:
        names += [f"lumen.{m}", *(f"lumen.{m}.{n}" for n in importlib.import_module(f"lumen.{m}").__all__)]
    page = (ROOT / "docs/reference/api.md").read_text()
    missing = [n for n in names if f"`{n}`" not in page]
    assert not missing, missing


def test_errors_page_names_an_import_path_for_each_error():
    text = (ROOT / "docs/reference/errors.md").read_text()
    table = text[text.index("| Error | Import from |") :].split("\n\n")[0].splitlines()[2:]
    assert table
    for row in table:
        names, paths = (re.findall(r"`([\w.]+)`", c) for c in row.split(" | ")[:2])
        assert [p.rpartition(".")[2] for p in paths] == names, row
        for path in paths:
            module, _, name = path.rpartition(".")
            assert not any(part.startswith("_") for part in module.split(".")), path  # a public module
            assert issubclass(getattr(importlib.import_module(module), name), Exception), path


def test_errors_page_lists_every_message_the_code_raises():
    r = subprocess.run([sys.executable, str(ROOT / "tools/docs/errors_reference.py"), "--check"], capture_output=True,
                       text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_format_page_is_generated_from_the_records():
    r = subprocess.run([sys.executable, str(ROOT / "tools/docs/format_reference.py"), "--check"], capture_output=True,
                       text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_value_sets_page_runs(tmp_path, monkeypatch):
    (tmp_path / "examples").symlink_to(ROOT / "examples")  # the page names examples/data/toy_pmt.json
    monkeypatch.chdir(tmp_path)
    for i, code in enumerate(doc_pages.blocks("docs/reference/value-sets.md")):
        exec(compile(code, f"value-sets.md[{i}]", "exec"), {})
    assert (tmp_path / "my_pmt.json").exists()

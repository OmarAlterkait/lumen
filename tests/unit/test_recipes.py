"""Reference recipes (lumen.compare.recipes): the key, the chunks, a partial and a complete build, through a stand-in
tool of a package (its REFERENCE_TOOLS), with no Geant4."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from lumen.compare import event, recipes, references

TOOL = """
import numpy as np
uses = ("geant4",)
def identity(r):
    return {"toy": "1"}
def run_chunk(r, inputs, k, n, out):
    cfg = np.loadtxt(inputs["sources.cfg"], comments="#", ndmin=2)
    rng = np.random.default_rng(r["seed"] * 1000 + k)
    with open(out / f"chunk{k}_summary.txt", "w") as f:
        rows = []
        for s, (x, y, z, nph, e) in enumerate(cfg):
            nev = len(range(k, int(np.ceil(nph / 1000)), n))
            f.write(f"source {s} launched {nev * 1000}\\n")
            rows += [(s, int(i % 2), float(t), e) for i, t in enumerate(rng.exponential(5.0, nev * 3))]
    h = np.zeros(len(rows), [("src", "<i4"), ("sensor", "<i4"), ("t", "<f4"), ("E", "<f4")])
    if rows:
        h["src"], h["sensor"], h["t"], h["E"] = np.array(rows).T
    rows = ["sensor,path,lv,cx_mm,cy_mm,cz_mm", "1,w/b,volB,1,0,0", "0,w/a,volA,0,0,0", ""]
    (out / f"chunk{k}_sensors.csv").write_text("\\n".join(rows))
    np.save(out / f"chunk{k}_hits.npy", h)
STEP = [(c, "<f4") for c in ("q", "x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "b0", "b1", "edep", "len")]
def run_event(r, inputs, row, out):
    st = np.zeros(2, STEP + [("evt", "<i4"), ("pdg", "<i4"), ("nc", "<i4"), ("ns", "<i4"), ("mat", "<i4")])
    st["x0"], st["x1"], st["edep"], st["ns"] = 1000 * row["vertex_m"][0], 1000 * row["vertex_m"][0] + 1, 1.0, 10
    h = np.zeros(row["seed"] % 5, [("evt", "<i4"), ("sensor", "<i4"), ("t", "<f4"), ("E", "<f4"), ("origin", "<i4")])
    np.save(f"{out}_steps.npy", st)
    np.save(f"{out}_hits.npy", h)
    with open(f"{out}_sensors.csv", "w") as f:
        f.write("sensor,path,lv,cx_mm,cy_mm,cz_mm\\n0,w/a,volA,0,0,0\\n")
    with open(f"{out}_materials.csv", "w") as f:
        f.write("index,name\\n0,LAr\\n")
    with open(f"{out}_summary.txt", "w") as f:
        f.write(f"seed {row['seed']}\\ngdml {inputs['geometry.gdml']}\\n")
"""


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    pkg = tmp_path / "pkgs" / "toyrefs"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from toyrefs import tool\nREFERENCE_TOOLS = {'toy': tool}\n")
    (pkg / "tool.py").write_text(TOOL)
    (pkg / "toy.cfg").write_text("# x y z N E\n0 0 0 150000 3.0\n10 0 0 50000 2.5\n")
    (pkg / "toy.gdml").write_text("<gdml/>\n")
    rows = [dict(name=f"toy_mu_{i}", particle="mu-", mev=800.0, vertex_m=[0.1 * i, 0, 0], direction=[0, 0, 1],
                 seed=11 + i) for i in range(3)]  # fmt: skip
    (pkg / "events.json").write_text(json.dumps({"rows": rows}))
    m = dict(schema=references.SCHEMA, store=str(tmp_path / "store"), checks={}, products={},
             recipe_defaults={"seed": 7, "toy": {"flags": ["--a"]}},
             recipes={"toy-ref": {"tool": "toy", "gdml": "toy.gdml", "geometry": "original",
                                  "sources": "toy.cfg"},
                      "toy-events": {"tool": "toy", "gdml": "toy.gdml", "geometry": "original",
                                     "events": "events.json"}})  # fmt: skip
    (pkg / "references.json").write_text(json.dumps(m))
    chain = tmp_path / "toolchain.json"
    chain.write_text(json.dumps({"geant4": {"version": "10.7.4"}, "wcsim": {"patches": {"a.patch": "1"}}}))
    monkeypatch.setenv("LUMEN_SIM_TOOLCHAIN", str(chain))
    monkeypatch.syspath_prepend(str(tmp_path / "pkgs"))
    yield [str(pkg / "references.json")], chain
    sys.modules.pop("toyrefs", None)
    sys.modules.pop("toyrefs.tool", None)


def test_defaults_apply_and_chunks_are_events_of_a_thousand_photons(manifest):
    extra, _ = manifest
    r = recipes.recipe("toy-ref", extra)
    assert (r["seed"], r["flags"], r["_package"]) == (7, ["--a"], "toyrefs")
    d = recipes.prepare("toy-ref", extra)
    assert recipes.nchunks(d / "sources.cfg") == 2  # 150 + 50 events, 100 per chunk


def test_a_check_on_a_reference_not_built_is_skipped_with_the_command_that_builds_it(manifest, tmp_path, capsys):
    """A recipe not built yet is a reference its user makes and has not made, as a missing user-supplied product is:
    its check is skipped, with the build command (lumen 0.2.3 ended the events check with a traceback)."""
    import types

    from lumen.compare import cli

    extra, _ = manifest
    m = json.loads(Path(extra[0]).read_text())
    m["checks"] = {
        "events": [dict(name="toy_ev", detector="toy.lumen", reference="toy-events", lights=["scint"], samples=1024)]
    }
    Path(extra[0]).write_text(json.dumps(m))
    a = types.SimpleNamespace(check="events", names=["toy_ev"], all=False, references=extra, out=str(tmp_path / "v"),
                              detector_file=None, samples=None)  # fmt: skip
    assert cli.validate(a) == 0
    assert "events toy_ev: skipped: reference toy-events is not built" in capsys.readouterr().out


def test_a_partial_build_is_usable_and_the_full_one_is_read_only(manifest):
    extra, _ = manifest
    with pytest.raises(references.ReferenceUnavailableError, match="reference build toy-ref --package toyrefs"):
        references.product("toy-ref", {}, extra)
    out = recipes.build("toy-ref", extra, chunks=range(0, 1), log=lambda s: None)
    m = json.loads((out / "MANIFEST.json").read_text())
    assert (m["complete"], m["chunks"]["done"], m["chunks"]["total"]) == (False, 1, 2)
    assert recipes.status("toy-ref", extra) == "1/2 chunks"
    assert references.product("toy-ref", {}, extra) == out  # usable with the statistics it has
    out = recipes.build("toy-ref", extra, log=lambda s: None)
    m = json.loads((out / "MANIFEST.json").read_text())
    assert m["complete"] and recipes.status("toy-ref", extra) == "built"
    launched = json.loads((out / "launched.json").read_text())
    assert launched == [150000, 50000]  # every event of every source, once over the chunks
    with np.load(out / "hits.npz") as z:
        assert len(z["t"]) == m["hits"] and set(z["sensor"].tolist()) <= {0, 1}
    assert (out / "sensors.csv").read_text().splitlines()[1].startswith("0,w/b,volB")  # joined by placement path
    assert not (out / "hits.npz").stat().st_mode & 0o222
    assert references.provenance("toy-ref", extra)["key"] == m["key"]


def test_the_key_follows_the_inputs_and_the_tool_chain_parts_its_tool_uses(manifest):
    extra, chain = manifest
    k = recipes.key("toy-ref", extra)
    assert k == recipes.key("toy-ref", extra)
    chain.write_text(json.dumps({"geant4": {"version": "10.7.4"}, "wcsim": {"patches": {"b.patch": "2"}}}))
    assert recipes.key("toy-ref", extra) == k  # a part the tool does not use
    chain.write_text(json.dumps({"geant4": {"version": "11.2.2"}, "wcsim": {"patches": {"b.patch": "2"}}}))
    assert recipes.key("toy-ref", extra) != k


def test_a_build_outside_lumen_sim_is_refused_and_a_check_there_finds_the_reference(manifest, monkeypatch):
    extra, _ = manifest
    out = recipes.build("toy-ref", extra, log=lambda s: None)
    monkeypatch.delenv("LUMEN_SIM_TOOLCHAIN")
    with pytest.raises(recipes.RecipeError, match="lumen-sim"):
        recipes.key("toy-ref", extra)
    assert references.product("toy-ref", {}, extra) == out  # found by its recipe, inputs and tool


def test_an_events_recipe_runs_a_row_per_chunk_and_its_partial_reference_holds_the_events_run(manifest):
    extra, _ = manifest
    d = recipes.prepare("toy-events", extra)
    assert recipes.chunks_of(d) == 3 and not (d / "sources.cfg").exists()
    out = recipes.build("toy-events", extra, chunks=range(1, 2), log=lambda s: None)
    m = json.loads((out / "MANIFEST.json").read_text())
    assert (m["complete"], m["chunks"]["list"], m["events"]) == (False, "1", 1)
    assert sorted(p.name for p in out.glob("*.npz")) == ["toy_mu_1.npz"]
    assert references.product("toy-events", {}, extra) == out  # usable with the events it has
    out = recipes.build("toy-events", extra, log=lambda s: None)
    m = json.loads((out / "MANIFEST.json").read_text())
    assert m["complete"] and m["hits"] == sum((11 + i) % 5 for i in range(3)) and m["events"] == 3
    ev = event.read(out / "toy_mu_2.npz")
    assert ev.meta["case"] == "toy_mu_2" and ev.meta["position_mm"] == "200.0,0.0,0.0" and ev.meta["seed"] == "13"
    assert ev.steps["start"][0][0] == pytest.approx(0.2) and ev.materials == ("LAr",)
    assert json.loads((out / "events.json").read_text()) == json.loads((d / "events.json").read_text())
    assert recipes.status("toy-events", extra) == "built"


def test_an_edited_events_table_writes_the_inputs_again_and_makes_a_new_key(manifest):
    extra, _ = manifest
    d = recipes.prepare("toy-events", extra)
    k = recipes.key("toy-events", extra)
    table = recipes.table(d)
    (d.parents[3] / "pkgs" / "toyrefs" / "events.json").write_text(json.dumps({"rows": table[:2]}))
    d = recipes.prepare("toy-events", extra)
    assert recipes.chunks_of(d) == 2 and recipes.key("toy-events", extra) != k


@pytest.mark.parametrize("name", sorted({r["convert"]: n for n, r in sorted(recipes.recipes().items(), reverse=True)
                                          if "convert" in r}.values()))  # fmt: skip
def test_every_manifest_convert_writes_its_recipe_s_export(name, tmp_path):
    """A recipe's ``convert`` (a "module:function" string; here each one the manifest names, on its first recipe) is
    called as ``recipes`` calls it, (gdml, recipe): a signature that drifts from that breaks the reference's build,
    which no other test runs (0.2.4's toy_detector took a third argument: no overlap reference could be built)."""
    recipes._geometry(name, recipes.recipe(name), tmp_path)
    assert (tmp_path / "geometry.gdml").stat().st_size and json.loads((tmp_path / "export.json").read_text())[
        "lossless"
    ]

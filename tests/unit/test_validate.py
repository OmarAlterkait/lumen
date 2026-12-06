"""The validation machinery without a photon loop: manifests and the store, records, the report, the statistics, the
charge check's reference reading and sensor matching, and the gradient check's parameter families."""

import hashlib
import json
import types

import numpy as np
import pytest

from lumen.build import lookup
from lumen.compare import charge, gradients, records, references, report
from lumen.surfaces.types import G4_REFLECT, SurfaceType
from lumen.tools import stats


def product(store, pid, files):
    d = store / pid
    d.mkdir(parents=True)
    for name, text in files.items():
        (d / name).write_bytes(text)
    return {n: "sha256:" + hashlib.sha256(t).hexdigest() for n, t in files.items()}


@pytest.fixture
def manifest(tmp_path):
    """Another detector's own manifest and store (no code change): (its store, its manifest's path)."""
    store = tmp_path / "store"
    hits = tmp_path / "hits.npz"
    np.savez(hits, src=np.array([0, 0, 0], np.int32), sensor=np.array([0, 1, 1], np.int32),
             t=np.array([1.0, 2.0, 2.5], np.float32), E=np.array([3.0, 3.0, 3.0], np.float32))  # fmt: skip
    files = {"hits.npz": hits.read_bytes(), "launched.json": b"[100]", "sources.cfg": b"0 0 0 50 3.0\n",
             "sensors.csv": b"sensor,path,lv,cx_mm,cy_mm,cz_mm\n0,a,pmt,0,0,1000\n1,b,pmt,0,1000,0\n"}  # fmt: skip
    charge_entry = dict(name="toydet", detector="toydet", reference="toyref", dt=1.0, nt=10)
    doc = dict(schema=references.SCHEMA, store=str(store), checks={"charge": [charge_entry]},
               products={"toyref": dict(files=product(store, "toyref", files))})  # fmt: skip
    path = tmp_path / "references.json"
    path.write_text(json.dumps(doc))
    return store, path


def test_a_detector_brings_its_own_references(manifest):
    _, path = manifest
    spec = references.spec("charge", "toydet", (path,))
    assert spec["reference"] == "toyref" and "toydet" in references.names("charge", (path,))
    ref = charge.read_reference(references.product("toyref", spec, (path,)))
    assert ref["launched"].tolist() == [100.0] and ref["centres"].shape == (2, 3) and ref["n_cfg"].tolist() == [50.0]
    assert "coinc_sib" in references.names("overlaps", (path,))  # lumen's own entries stay listed


def test_a_check_name_is_one_entry_across_the_manifests(manifest, tmp_path):
    """A manifest naming a check another manifest names is refused, never silently preferred."""
    store, path = manifest
    again = tmp_path / "again.json"
    again.write_text(path.read_text())
    with pytest.raises(references.ReferenceStoreError, match="2 manifests name a charge check 'toydet'"):
        references.spec("charge", "toydet", [path, again])


def test_a_product_whose_file_changed_is_refused(manifest):
    store, path = manifest
    spec = references.spec("charge", "toydet", (path,))
    f = store / "toyref" / "launched.json"
    f.write_bytes(b"[101]")
    references._VERIFIED.clear()
    with pytest.raises(references.ReferenceStoreError, match="sha256"):
        references.product("toyref", spec, (path,))


def test_a_missing_product_is_fetched_from_its_release_asset_and_checked(tmp_path, monkeypatch):
    """A product the store lacks comes from its entry's url, or from the same file name under the LUMEN_ASSETS mirror;
    the archive's sha256 is checked and the product placed whole."""
    import tarfile

    files = {"a.txt": b"alpha", "b.npz": b"beta"}
    digests = product(tmp_path / "src", "p", files)
    asset = tmp_path / "assets" / "p.tar.gz"
    asset.parent.mkdir()
    with tarfile.open(asset, "w:gz") as t:
        for name in files:
            t.add(tmp_path / "src" / "p" / name, arcname=name)
    entry = dict(files=digests, url=asset.as_uri(), sha256="sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest())
    store = tmp_path / "store"
    path = tmp_path / "references.json"
    path.write_text(json.dumps(dict(schema=references.SCHEMA, store=str(store), checks={}, products={"p": entry})))
    d = references.product("p", {"_store": str(store)}, (path,))
    assert d == store / "p" and (d / "b.npz").read_bytes() == b"beta"
    assert sorted(q.name for q in store.iterdir()) == ["p"]  # placed whole, nothing left beside it
    bad = dict(entry, sha256="sha256:" + "0" * 64)
    path.write_text(json.dumps(dict(schema=references.SCHEMA, checks={}, products={"p": bad})))
    with pytest.raises(references.ReferenceStoreError, match="sha256 differs"):
        references.product("p", {"_store": str(tmp_path / "s2")}, (path,))
    assert not (tmp_path / "s2" / "p").exists()
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "p.tar.gz").write_bytes(asset.read_bytes())
    asset.unlink()  # the entry's own url is gone: only the mirror has it
    monkeypatch.setenv("LUMEN_ASSETS", mirror.as_uri())
    path.write_text(json.dumps(dict(schema=references.SCHEMA, checks={}, products={"p": entry})))
    d = references.product("p", {"_store": str(tmp_path / "s3")}, (path,))
    assert (d / "a.txt").read_bytes() == b"alpha"


def test_a_user_supplied_product_is_read_from_the_store_unchecked_and_its_check_skipped_without_it(tmp_path, capsys):
    """A product its user makes (``user_supplied``): no asset, no sha256; missing, its check is skipped, not failed."""
    path, store = tmp_path / "references.json", tmp_path / "store"
    entry = dict(files=["hits.npz"], user_supplied="see the package's refs/README.md")
    path.write_text(json.dumps(dict(schema=references.SCHEMA, store=str(store),
                                    checks={"charge": [dict(name="u", detector="toy", reference="u")]},
                                    products={"u": entry})))  # fmt: skip
    with pytest.raises(references.ReferenceUnavailableError, match="user-supplied.*refs/README.md"):
        references.product("u", {"_store": str(store)}, (path,))
    from lumen.compare import cli

    a = types.SimpleNamespace(check="charge", names=[], all=True, references=[str(path)], out=str(tmp_path / "v"),
                              detector_file=None, photons_factor=None)  # fmt: skip
    assert cli.validate(a) == 0 and "charge u: skipped: u: a user-supplied reference" in capsys.readouterr().out
    (store / "u").mkdir(parents=True)
    (store / "u" / "hits.npz").write_bytes(b"made by its user")
    assert references.product("u", {"_store": str(store)}, (path,)) == store / "u"


def test_geant4_on_the_overlap_free_export_gates_and_on_the_original_gdml_is_reported(tmp_path):
    """One rule for every detector: g4ref on the export (its producer's ``export``, naming the run on the original GDML,
    or none where the export rewrote nothing) gates; g4ref on the original GDML is reported; another simulation gates
    only where its detector has no export reference (an original-GDML g4ref run alone does not demote it)."""
    g4 = dict(binary=references.REFERENCE_ENGINE)
    products = {"g4-a": dict(files={}, producer=g4), "g4-a-owned": dict(files={}, producer=dict(g4, export=dict(
                tool="lumen.compare.ownership", sha256="sha256:0", original="g4-a"))),
                "sim-a": dict(files={}, producer=dict(tool="WCSim")), "g4-b": dict(files={}, producer=g4),
                "sim-b": dict(files={}, producer=dict(tool="WCSim")),
                "sim-c": dict(files={}, producer=dict(tool="WCSim")),
                "g4-c-owned": dict(files={}, producer=dict(g4, export=dict(tool="lumen.compare.ownership",
                                                                           sha256="sha256:1")))}  # fmt: skip
    named = (("a_g4", "a", "g4-a-owned"), ("a_g4_original", "a", "g4-a"), ("a", "a", "sim-a"), ("b_g4", "b", "g4-b"),
             ("b", "b", "sim-b"), ("c_g4", "c", "g4-c-owned"), ("c", "c", "sim-c"))  # fmt: skip
    entries = [dict(name=n, detector=d, reference=r) for n, d, r in named]
    path = tmp_path / "references.json"
    path.write_text(json.dumps(dict(schema=references.SCHEMA, checks={"charge": entries}, products=products)))
    m = (path,)
    gate = {e["name"]: references.gated("charge", references.spec("charge", e["name"], m), m) for e in entries}
    assert gate == {
        "a_g4": True,
        "a_g4_original": False,
        "a": False,
        "b_g4": False,
        "b": True,
        "c_g4": True,
        "c": False,
    }
    assert references.original("g4-a-owned", m) == "g4-a" and references.original("g4-a", m) is None
    assert references.original("g4-c-owned", m) is None and references.export("g4-c-owned", m)["sha256"] == "sha256:1"
    assert references.original("sim-a", m) is None


def test_geant4_against_geant4_and_the_reported_original_rows():
    """G4(export) / G4(original): photons normalised, Poisson errors, chi2 over the sensors with enough hits; the
    original GDML's rows never carry a verdict."""
    a, b = np.array([100.0, 400.0, 2.0]), np.array([50.0, 200.0, 1.0])
    g = charge.geant4_ratio(a, b, 2000, 1000)  # twice the photons, twice the hits
    assert g["ratio"] == pytest.approx(1.0) and g["chi2"] == 0.0 and g["ndf"] == 2 and g["k"] == 2.0
    assert g["err"] == pytest.approx(np.sqrt(1 / 502 + 1 / 251))
    assert charge.geant4_ratio(a * 0.9, b, 1000, 1000)["ratio"] == pytest.approx(1.8)
    out = [dict(src=0, band=0, geant4=charge.geant4_ratio(a, b, 1000, 1000),
                original=dict(n_ref=251.0, mu=255.0, mc_var=4.0))]  # fmt: skip
    rows = charge._original_rows("toy", out, "g4-orig")
    assert [r["quantity"] for r in rows] == ["Geant4 export / original source 0", "Geant4 export / original",
                                             "ratio to the original GDML's reference"]  # fmt: skip
    assert all(r["pass"] is None and r["reference"] == "g4-orig" for r in rows)
    assert rows[1]["value"] == pytest.approx(2.0) and rows[2]["value"] == pytest.approx(255 / 251)


def test_records_are_never_written_into_a_store(manifest, tmp_path):
    store, path = manifest
    rows = [records.row("charge", "toydet", "ratio", 0.999, 0.001, z=-1.0, passed=True, reference="toyref")]
    with pytest.raises(PermissionError, match="reference store"):
        records.write(rows, store / "out", "charge_toydet", (path,))
    path = records.write(rows, tmp_path / "out", "charge_toydet")
    back = records.read([tmp_path / "out"])
    assert path.exists() and set(records.FIELDS) <= set(back[0]) and back[0]["value"] == 0.999
    md = report.markdown(back)
    assert "| toydet | ratio | 0.999 ± 0.001 |" in md and "## Not validated" in md


def test_the_report_prints_every_gated_charge_row(tmp_path):
    names = ("ratio source 0", "sensors agree source 0", "ratio", "truncated weight")
    rows = [records.row("charge", "toydet", q, 0.5, 0.1, passed=True, reference="toyref") for q in names]
    rows.append(records.row("charge", "toydet", "mean time lumen - reference source 0 (ns)", 0.01, 0.02))
    records.write(rows, tmp_path / "out", "charge_toydet")
    md = report.markdown(records.read([tmp_path / "out"]))
    assert "| charge | toydet | 4 of 4 |" in md and "4 of 4 gated rows pass." in md
    assert all(f"| toydet | {r['quantity']} |" in md for r in rows)


def test_a_statistic_without_its_own_scale_is_shown_with_the_limit_it_passes_below():
    """The per-sensor and arrival-time rows carry their pass limit (the largest |z| and the KS distance whose p-value
    is the level), and the tables print it beside the value."""
    from scipy.stats import kstwobign

    rng = np.random.default_rng(0)
    h = rng.poisson(50.0, 40).astype(float)
    tm = stats.times(h, h[::-1], 1.0, 1e4, level=1e-3)
    en = np.sqrt(h.sum() * 1e4 / (h.sum() + 1e4))
    np.testing.assert_allclose(kstwobign.sf(tm["ks_limit"] * en), 1e-3, rtol=1e-6)
    assert stats.times(h, h, 1.0, 1e4)["ks_limit"] is None  # no level, no limit
    row = records.row("charge", "toydet", "sensors agree source 0 (largest |z|)", 3.45, limit=4.05, passed=True)
    assert "| 3.45 (limit 4.05) |" in report.table([row])


def test_a_quantity_with_a_pipe_stays_one_cell(tmp_path):
    """The per-sensor row's quantity holds "|z|": the report escapes it, so the row keeps its columns, its verdict and
    its place in the gated count."""
    import re

    rows = [records.row("charge", "toydet", "sensors agree source 0 (largest |z|)", 3.45, limit=4.05, passed=True,
                        reference="toyref"),
            records.row("charge", "toydet", "ratio", 1.0, 0.01, passed=True, reference="toyref")]  # fmt: skip
    records.write(rows, tmp_path / "out", "charge_toydet")
    md = report.markdown(records.read([tmp_path / "out"]))
    lines = [ln for ln in md.splitlines() if ln.startswith("| toydet |")]
    head = next(ln for ln in md.splitlines() if ln.startswith("| detector |"))
    cells = lambda ln: len(re.split(r"(?<!\\)\|", ln))  # noqa: E731
    assert len(lines) == 2 and all(cells(ln) == cells(head) for ln in lines)
    assert "| charge | toydet | 2 of 2 |" in md and "(largest \\|z\\|)" in md


def test_the_pass_rules_and_the_statistics():
    # three standard deviations above the null, no floor: Pearson terms (1, 2), or the null of the terms given
    assert stats.chi2_passes(1.04, 11096) and not stats.chi2_passes(1.041, 11096)
    assert stats.chi2_passes(1.7, 30) and not stats.chi2_passes(1.8, 30)
    assert stats.chi2_passes(1.07, 11096, 1.04, 2.2) and not stats.chi2_passes(1.09, 11096, 1.04, 2.2)


def test_the_per_sensor_terms_with_lumen_s_moment_variance_are_pearson_s():
    """The charge check's per-sensor terms, (mu - n)^2 / ((mu + n) / 2 + var_mc) with var_mc from lumen's photons'
    second moment (here unit-weight photons: sum x^2 = the count), have Pearson's null, 1 and 2 (the moment's own
    noise, over N photons, is negligible), and ``reference_test`` holds its level on such draws."""
    rg = np.random.default_rng(0)
    f, lam, s = 2.0, 50.0, 11_000
    vals, passed = [], []
    for _ in range(40):
        n = rg.poisson(lam, s).astype(float)
        q = rg.poisson(lam * f, s).astype(float)  # f times the reference's photons, unit weights
        mu, v = q / f, q / f**2  # sum x^2 = q: variance n/(n-1) (q - q^2/N) ~ q, in the reference's photons
        a = 0.5 * (mu + n)
        vals.append(np.mean((mu - n) ** 2 / (a + v)))
        passed.append(stats.reference_test(mu, v, q, n, a, n)["passed"])
    assert abs(np.mean(vals) - 1.0) < 3 * np.sqrt(2.0 / s) / np.sqrt(len(vals))
    assert np.std(vals) == pytest.approx(np.sqrt(2.0 / s), rel=0.4)
    assert sum(passed) >= 38  # level 0.0027 per draw


def test_the_node_split_and_richardson():
    h, late, early = stats.node_split(np.array([0.5, 9.75, -0.5]), 1.0, 10)
    assert h.sum() + late + early == pytest.approx(3.0) and h[0] == pytest.approx(1.0) and late == pytest.approx(0.75)
    assert stats.richardson(lambda x: np.exp(2 * x), 1 / 16) == pytest.approx(2.0, rel=1e-5)


def test_coincident_sensors_count_as_one():
    ref = dict(centres=np.array([[0.0, 0.0, 1000.0], [0.0, 1000.0, 0.0]]))
    lumen = np.array([[0.0, 1000.0, 0.0], [0.0, 0.0, 1000.0], [0.0, 0.0, 1000.0]])  # sensors 1 and 2 coincide
    of_ref, can = charge.match(ref, lumen, 5.0)
    assert of_ref.tolist() == [1, 0] and can.tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="farther"):
        charge.match(ref, lumen + 10.0, 5.0)


class _Optics:
    _painted = SurfaceType("painted", ("R", "sigma_alpha"), (), model=G4_REFLECT)
    rows = (lookup.Row(_painted, "surface:A"), lookup.Row(_painted, "surface:B"))


class _Params(dict):
    """The keys families() reads: values, and each key's gradient method (RINDEX pending)."""

    def info(self, key):
        pending = key.endswith("RINDEX")
        return types.SimpleNamespace(
            available=not pending, method="moving_paths+reweight" if pending else "reweight", range=(-np.inf, np.inf)
        )

    def set(self, key, value):
        return _Params(self, **{key: value})


def test_the_gradient_families_and_their_values():
    from lumen.format.calibrations import Table

    src = lambda k, c="value": types.SimpleNamespace(key=k, column=c)  # noqa: E731
    rows = {("surfaces", "A", "R"): src("surfaces/A/REFLECTIVITY"),
            ("surfaces", "B", "R"): src("surfaces/B/REFLECTIVITY"),
            ("surfaces", "A", "sigma_alpha"): src("surfaces/A/SIGMAALPHA"),
            ("media", "Water", "absorption"): src("materials/Water/ABSLENGTH"),
            ("media", "Water", "index"): src("materials/Water/RINDEX"),
            ("media", "Water", "energy"): src("materials/Water/ABSLENGTH", "energy")}  # fmt: skip
    det = types.SimpleNamespace(parts=types.SimpleNamespace(optics=_Optics(), key_rows=rows))
    p = _Params({"surfaces/A/REFLECTIVITY": np.float32(0.3), "surfaces/B/REFLECTIVITY": np.float32(1.0),
                 "surfaces/A/SIGMAALPHA": np.float32(0.1),
                 "materials/Water/ABSLENGTH": Table(np.ones(2), np.array([20.0, 30.0], np.float32)),
                 "materials/Water/RINDEX": Table(np.ones(2), np.array([1.33, 1.34], np.float32))})  # fmt: skip
    fams = gradients.families(det, p)
    want = {"surfaces/A/REFLECTIVITY": "add", "surfaces/B/REFLECTIVITY": "edge", "surfaces/A/SIGMAALPHA": "mul",
            "materials/Water/ABSLENGTH": "mul"}  # fmt: skip
    assert {f[0]: f[1] for f in fams} == want
    a = next(f for f in fams if f[0] == "surfaces/A/REFLECTIVITY")
    assert float(gradients.at(p, a, 0.1)["surfaces/A/REFLECTIVITY"]) == pytest.approx(0.3 + 0.1 * 0.3)
    b = next(f for f in fams if f[0] == "surfaces/B/REFLECTIVITY")
    assert float(gradients.at(p, b, 0.1)["surfaces/B/REFLECTIVITY"]) == pytest.approx(0.9)  # inward from the edge


def test_a_length_table_with_a_zero_knot_scales_as_one_family():
    """Hyper-K's mPMT gel (WCSim e2dc7a4): ABSLENGTH 0 at its end knots, a mean free path of 0 (absorbed at once).
    It is a value of the key, so the family multiplies it as any other table: the 0 knots stay 0 under the scale and
    the derivative is the table itself, carried by the other knots. It is not at its range's edge: scaling down keeps
    a 0 at 0."""
    import jax
    import jax.numpy as jnp

    from lumen.format.calibrations import Table
    from lumen.params import Params
    from lumen.rules.keys import PARAMS

    key = "materials/SilGel/ABSLENGTH"
    src = lambda c: types.SimpleNamespace(key=key, column=c)  # noqa: E731
    rows = {("media", "SilGel", "absorption"): src("value"), ("media", "SilGel", "energy"): src("energy")}
    det = types.SimpleNamespace(parts=types.SimpleNamespace(optics=_Optics(), key_rows=rows))
    gel = Table(np.array([0.1, 2.034, 4.136, 7.0]), np.array([0.0, 0.975, 0.22, 0.0], np.float32))
    p = Params({key: gel}, {key: PARAMS["ABSLENGTH"]}, {})
    fams = gradients.families(det, p)
    assert [(f[0], f[1], f[2]) for f in fams] == [(key, "mul", None)]
    for th in (0.0, gradients.H_VALUE, -gradients.H_VALUE):
        got = np.asarray(gradients.at(p, fams[0], th)[key].value)
        np.testing.assert_allclose(got, np.asarray(gel.value) * (1.0 + th), rtol=1e-6)
        assert got[0] == 0.0 and got[-1] == 0.0  # a 0 knot scaled stays 0
    d = jax.jvp(lambda t: gradients.at(p, fams[0], t)[key].value, (jnp.float32(0.0),), (jnp.float32(1.0),))[1]
    np.testing.assert_allclose(np.asarray(d), np.asarray(gel.value))  # the derivative: the other knots


def test_a_family_that_raises_fails_its_row_and_keeps_the_others(monkeypatch):
    """A family whose run raises does not abort the check: its row fails with the error's message, the families
    already finished keep their rows, the summary fails, and a shard still returns its record."""
    monkeypatch.setattr(gradients.lumen, "load", lambda path, **kw: None)
    monkeypatch.setattr(gradients, "_Runs", lambda det, spec, o: types.SimpleNamespace(det=det, p0=None))
    monkeypatch.setattr(references, "spec", lambda check, name, extra: {})
    monkeypatch.setattr(gradients, "families", lambda det, p: [(k, "mul", None, True) for k in "abc"])

    def one(runs, fam, tests):
        if fam[0] == "b":
            raise ValueError("materials/SilGel/ABSLENGTH has a value outside [0.0, inf] m or not finite")
        t = dict(z=0.0, p=1.0)
        return dict(ad=1.0, ad_e=0.1, fd=1.0, mode=fam[1], exact=dict(ratio=0.5, tested=1.0), value=t, production=t,
                    passed=True, note="", seeds={})  # fmt: skip

    monkeypatch.setattr(gradients, "family", one)
    lines = []
    rows = gradients.check("toy", detector="x", reverse=False, log=lines.append)
    assert [r["quantity"] for r in rows] == ["dQ a", "dQ b", "dQ c", "families passing"]
    bad = rows[1]
    assert bad["pass"] is False and bad["value"] is None and "outside [0.0, inf] m" in bad["extra"]["note"]
    assert bad["extra"]["family"] == 1 and bad["extra"]["families_total"] == 3
    assert "raised ValueError" in lines[1] and len(lines) == 3
    assert rows[-1]["pass"] is False and rows[-1]["value"] == 2  # two passed, and a failure fails the summary
    shard = gradients.check("toy", detector="x", reverse=False, shard=(1, 3))
    assert [r["quantity"] for r in shard] == ["dQ b"] and shard[0]["pass"] is False


class _Runs:
    """A fake check: G = 2 groups of 2 sensors, N photons; AD (per photon) and values from functions of the seed."""

    def __init__(self, ad_tiny=0.0, production=8, k=4, ladder="smooth", wrong_ad=False):
        self.o, self.p0 = dict(seeds=k, groups=2, photons=50, production=production), None
        self.ad_tiny, self.kind, self.seen = ad_tiny, ladder, {"tiny": set(), "ladder": 0, "value": set()}
        self.wrong = wrong_ad  # the ladder's slope 10 % off AD: AD misses a term

    def _pp(self, seed, shift, tiny=False):
        c = np.random.default_rng(seed).random((50, 2, 2)) + shift
        return c + 1e-3 * (np.random.default_rng(3000 + seed).random((50, 2, 2)) - 0.5) if tiny else c

    def jvp(self, fp, seeds, eps=None):
        if eps is not None:
            self.seen["tiny"] |= set(range(seeds))
        shift = self.ad_tiny if eps is not None else 0.0
        c = np.stack([self._pp(s, shift, tiny=eps is not None) for s in range(seeds)])
        return np.full_like(c, 20.0 / 50), c  # the value: 20 per group

    def value(self, p, seeds, reference=None, eps=None):  # the value test's runs (the fake ladder takes no runs)
        self.seen["value"].add(eps)
        c = np.stack([np.random.default_rng(1000 + s).random((50, 2, 2)) + 1.0 for s in range(seeds)])
        if reference is None:  # its own values: the same seed's light, another realisation of the last per mille
            c = c + 1e-3 * np.stack([np.random.default_rng(2000 + s).random((50, 2, 2)) - 0.5 for s in range(seeds)])
        return c

    def ladder(self, f, one_sided):
        self.seen["ladder"] += 1
        ad = gradients.groups(np.stack([np.random.default_rng(s).random((50, 2, 2)) for s in range(self.o["seeds"])]))
        hs = [gradients.H / 2**k for k in range(4)]
        c = np.random.default_rng(7).uniform(50.0, 150.0, (len(ad), 1, 1)) * np.array([1.0, 1.0, 2.0])
        dev = {"smooth": lambda h: 0.0,  # FD = AD at every step
               "rough": lambda h: 100.0 * np.sqrt(h) * np.array([1.0, 1.0, 2.0]),  # FD grows as h^-1/2: not asymptotic
               "edge": lambda h: c * h**1.5}[self.kind]  # a support edge: FD to AD as h^1/2, per seed  # fmt: skip
        m = 1.1 if self.wrong else 1.0
        return {x: np.array([20.0, 20.0, 40.0]) + m * x * ad + np.sign(x) * dev(abs(x)) for x in hs + [-h for h in hs]}


def test_the_gradient_family_tests(monkeypatch):
    """The three tests from the recorded statistics: a clean family passes; the roulette moving the derivative fails the
    production test; a realisation not smooth at the ladder's steps is not tested for exactness (its order reported)
    and is gated on the other two; a family moving a support edge (FD tending to AD as h^1/2) is tested against its
    FD extrapolated at that order, so an AD missing a term fails (lumen 0.2.3 passed it on the other two tests); the
    production test runs on ``production`` seeds and the ladder on K; the value test's two sides run at the TINY
    roulette."""
    monkeypatch.setattr(gradients, "at", lambda p, fam, t: t)
    clean = _Runs()
    r = gradients.family(clean, ("k", "mul", None, True))
    assert r["passed"] is True and r["exact"]["applies"] and r["exact"]["ratio"] <= 1.0, r["note"]
    assert clean.seen["tiny"] == set(range(8)) and clean.seen["ladder"] == 1 and len(r["seeds"]["f0"]) == 4
    assert clean.seen["value"] == {gradients.TINY}  # both sides at the TINY roulette: they share every decision
    assert len(r["seeds"]["ad"]) == 8 and len(r["seeds"]["v_ref"]) == 4  # the per-seed statistics are kept
    off = gradients.family(_Runs(ad_tiny=0.05), ("k", "mul", None, True))
    assert off["passed"] is False and "production off" in off["note"]
    edge = gradients.family(_Runs(ladder="edge"), ("k", "mul", None, False))  # moves a support edge (structure)
    assert edge["passed"] is True and "moves a support edge" in edge["note"], edge["note"]
    wrong = gradients.family(_Runs(ladder="edge", wrong_ad=True), ("k", "mul", None, False))
    assert wrong["passed"] is False and "FD limit off" in wrong["note"], wrong["note"]
    rough = gradients.family(_Runs(ladder="rough"), ("k", "mul", None, True))
    assert not rough["exact"]["applies"] and "exactness reported" in rough["note"] and rough["passed"] is True
    assert gradients.DEFAULTS["production"] == 64


def test_a_sharded_gradient_check_merges_into_one_summary(tmp_path):
    """Each shard holds families j % n == i; the merge needs every family exactly once, from one sharding."""
    from lumen.compare import gradients

    def fam(q, ok, n=2):
        return records.row("gradients", "toy", f"dQ {q}", 1.0, passed=ok, seconds=1.0, shard_of=n, families_total=3,
                           family="abc".index(q), settings={"photons": 16})  # fmt: skip

    a, b = [fam("a", True), fam("c", True)], [fam("b", None)]
    rows = gradients.merge("toy", [a, b])
    s = rows[-1]
    assert s["quantity"] == "families passing" and s["pass"] is True and s["value"] == 2
    assert s["extra"]["gated"] == 2 and s["extra"]["families"] == 3
    with pytest.raises(ValueError, match="two shards"):
        gradients.merge("toy", [a, a])
    with pytest.raises(ValueError, match="2 of 3"):
        gradients.merge("toy", [a, []])
    shard = records.read([records.write(a, tmp_path, "s0")])
    shard[0]["gpu"] = "a GPU"  # as a shard run on one stamps it
    out = records.read([records.write(gradients.merge("toy", [shard, b]), tmp_path, "merged")])
    assert out[0]["gpu"] == "a GPU" and out[-1]["gpu"] == records.environment()["gpu"]  # the merge keeps each row's


def test_a_manifest_s_reverse_flag_is_honoured(monkeypatch):
    """The reverse row runs when the manifest says ``"reverse": true``; the command's flag only overrides it."""
    from lumen.compare import cli

    monkeypatch.setattr(gradients.lumen, "load", lambda path, **kw: None)
    monkeypatch.setattr(gradients, "_Runs", lambda det, spec, o: types.SimpleNamespace(det=det, p0=None))
    monkeypatch.setattr(gradients, "families", lambda det, p: [])
    monkeypatch.setattr(gradients, "_reverse", lambda name, runs, fams: records.row("gradients", name, "reverse", 0.0))

    def ran(manifest, flag):
        monkeypatch.setattr(references, "spec", lambda check, name, extra: manifest)
        return any(r["quantity"] == "reverse" for r in gradients.check("toy", detector="x", reverse=flag))

    assert ran({"reverse": True}, None) and not ran({}, None)
    assert not ran({"reverse": True}, False) and ran({}, True)
    flags = ([], ["--reverse"], ["--no-reverse"])
    assert [cli._parser().parse_args(["gradients", *f]).reverse for f in flags] == [None, True, False]


def test_each_check_takes_its_own_flags_only(tmp_path, monkeypatch):
    """A flag of another check is refused, not ignored; ``geometry`` is the manifest entry even where a file of that
    name exists (the check on a detector file is ``geometry-file``)."""
    from lumen.compare import cli, geometry

    for argv in (["overlaps", "coinc_sib", "--g4ref", "x"], ["charge", "sk", "--only", "y"]):
        with pytest.raises(SystemExit):
            cli._parser().parse_args(argv)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sk").mkdir()
    monkeypatch.setattr(geometry, "main", lambda argv: pytest.fail("the detector-file parser ran"))
    monkeypatch.setattr(cli, "validate", lambda a: (a.check, a.names, a.g4ref))
    assert cli.main(["geometry", "sk", "--g4ref", "g4"]) == ("geometry", ["sk"], "g4")


def test_a_geometry_check_outside_lumen_sim_fails_in_one_line(monkeypatch, capsys):
    """Without lumen-sim's tool chain (and no --g4ref) the geometry check cannot run Geant4: a FAIL line naming both
    remedies, not a RecipeError traceback."""
    from lumen.compare import cli, geometry, recipes

    def outside(*a, **k):
        raise recipes.RecipeError("a reference is built in the lumen-sim image")

    monkeypatch.setattr(geometry, "validate", outside)
    assert cli.main(["geometry", "wcte"]) == 1
    out = capsys.readouterr().out
    assert (
        out == "geometry wcte: FAIL: a reference is built in the lumen-sim image (or give --g4ref, a g4ref binary: "
        "tools/g4ref/build.sh)\n"
    )


def test_a_check_runs_the_entries_named_or_all_of_them_only_when_asked(monkeypatch, capsys):
    """A check without entry names runs nothing: it asks for names or ``--all`` (every entry is many detectors)."""
    from lumen.compare import cli

    monkeypatch.setattr(cli, "validate", lambda a: (a.names, a.all))
    for argv in (["charge"], ["gradients", "sk", "--all"]):
        with pytest.raises(SystemExit):
            cli.main(argv)
    assert "or --all" in capsys.readouterr().err
    assert cli.main(["charge", "sk"]) == (["sk"], False) and cli.main(["overlaps", "--all"]) == ([], True)


def test_the_mc_gate_outside_a_clone_says_to_run_it_from_one(monkeypatch, tmp_path, capsys):
    """The gate compares a clone's working tree with a base ref: lumen installed from a wheel is refused with one line
    naming the remedy (lumen 0.2.3 ended with a traceback naming site-packages' parent as "lumen")."""
    import lumen
    from lumen import _env
    from lumen.compare import cli, mc

    monkeypatch.setattr(lumen, "__file__", str(tmp_path / "site-packages" / "lumen" / "__init__.py"))
    with pytest.raises(RuntimeError, match=r"not from a git clone.*pip install -e"):
        mc.base_commit(None)
    monkeypatch.setenv(_env.GATE_PLATFORMS, "")  # the coordinator itself: no re-execution on the CPU
    monkeypatch.setattr(mc, "gate", lambda *a, **k: mc.base_commit(None))
    assert cli.main(["gate", "--package", "lumen"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("gate: lumen runs from") and err.count("\n") == 1


def test_the_mc_gate_runs_each_side_from_its_own_trees_and_refuses_another(monkeypatch, tmp_path):
    """The base side is lumen and the package both at the base release, the working side both clones as they are:
    a package release on a new lumen API is compared with the last release as it was (0.2.4's families could not be
    gated, their working trees run under lumen 0.2.3). A side whose module comes from another tree is refused."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    import lumen
    from lumen.compare import mc

    def git(*a):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                       capture_output=True)  # fmt: skip

    repo = tmp_path / "toypkg"
    (repo / "src" / "toypkg").mkdir(parents=True)
    init = repo / "src" / "toypkg" / "__init__.py"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for v in ("1", "2"):  # the release, then the working tree
        init.write_text(f"__version__ = {v!r}\n")
        git("add", "src/toypkg/__init__.py")
        git("commit", "-q", "-m", v)
        if v == "1":
            git("tag", "v1")
    monkeypatch.syspath_prepend(str(repo / "src"))
    monkeypatch.delitem(sys.modules, "toypkg", raising=False)
    lumen_root = Path(lumen.__file__).resolve().parents[1]  # lumen's import root: both sides' lumen here
    venv = tmp_path / "base"
    venv.mkdir()
    (venv / "venv").symlink_to(lumen_root)
    checkout = mc.checkout
    monkeypatch.setattr(mc, "checkout", lambda m: (lumen_root.parent, Path(lumen_root.name)) if m is lumen
                        else checkout(m))  # fmt: skip
    monkeypatch.setattr(mc, "_dirty", lambda repo: "0")
    monkeypatch.setattr(mc, "base_commit", lambda base: (lumen_root.parent, "v1", "0" * 40))
    monkeypatch.setattr(mc, "base_env", lambda *a, **k: (Path(sys.executable), venv))
    what, sides = mc.sides("toypkg", envs=tmp_path / "envs", log=lambda s: None)
    assert [s[0] for s in sides] == ["base", "work"] and "base v1" in what
    side = tmp_path / "gate_side.py"
    shutil.copyfile(Path(mc.__file__).with_name("gate_side.py"), side)
    probe = (
        "import sys, json, gate_side; gate_side.imports(json.loads(sys.argv[1])); import toypkg; "
        "print(toypkg.__version__)"
    )

    def run(py, spec, env):
        cmd = [*py, "-c", f"import sys; sys.path.insert(0, {str(tmp_path)!r}); {probe}", json.dumps(spec)]
        return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

    got = {tag: run(py, spec, env) for tag, py, spec, env in sides}
    assert {t: r.stdout.strip() for t, r in got.items()} == {"base": "1", "work": "2"}, {
        t: r.stderr for t, r in got.items()
    }
    _, py, spec, env = sides[1]
    shadowed = run(py, dict(spec, expect=dict(spec["expect"], toypkg=str(tmp_path / "elsewhere"))), env)
    assert shadowed.returncode and "toypkg is imported from" in shadowed.stderr and "refused" in shadowed.stderr


def test_the_mc_gate_compares_bit_for_bit():
    """lumen.compare.mc: identical records pass; one cell's last bit, or another key, fails and is counted."""
    from lumen.compare import mc

    rng = np.random.default_rng(0)
    ref = dict(keys=np.array(["a", "b"]), names=np.array(["s0", "s1", "s2"]), primal=rng.random((4, 3)),
               tangent=rng.random((2, 4, 3)))  # fmt: skip
    same, lines = mc.compare(ref, {k: np.copy(v) for k, v in ref.items()})
    assert same and len(lines) == 3 and all("bitwise identical" in x for x in lines)
    new = {k: np.copy(v) for k, v in ref.items()}
    new["tangent"][1, 2, 0] = np.nextafter(new["tangent"][1, 2, 0], 2.0)
    same, lines = mc.compare(ref, new)
    assert not same and "DIFFERS (1 of 12 cells)" in lines[2] and "bitwise identical" in lines[1]
    assert mc.compare(ref, dict(new, keys=np.array(["a", "c"])))[0] is False


def test_the_one_compare_command_runs_the_mc_records_and_reports_the_environment(tmp_path):
    """``python -m lumen.compare mc compare`` (the one command) exits 0 on identical records and names the environment
    entries that differ first; a run's environment records jax, jaxlib, tallymap, CUDA, NVRTC and the device."""
    import json

    from lumen.compare import cli, mc, records

    env = records.environment()
    assert {"lumen", "tallymap", "jax", "jaxlib", "cuda", "nvrtc"} <= set(env["commits"]) and env["gpu"]
    rng = np.random.default_rng(1)
    ref = dict(keys=np.array(["a"]), names=np.array(["s0", "s1"]), primal=rng.random((2, 2)),
               tangent=rng.random((1, 2, 2)), environment=json.dumps(env))  # fmt: skip
    other = dict(ref, environment=json.dumps({**env, "commits": {**env["commits"], "jax": "0.0.1"}}))
    np.savez(tmp_path / "a.npz", **ref)
    np.savez(tmp_path / "b.npz", **other)
    assert cli.main(["mc", "compare", str(tmp_path / "a.npz"), str(tmp_path / "b.npz")]) == 0
    assert mc.environment_changes(dict(np.load(tmp_path / "a.npz")), dict(np.load(tmp_path / "b.npz"))) == [
        f"environment jax: {env['commits']['jax']} -> 0.0.1"
    ]


def test_the_mc_agreement_is_the_one_test():
    """lumen.compare.mc.agree: two records of the same expectation on other seeds agree; a shifted family does not."""
    from lumen.compare import mc

    def rec(seed0, shift=0.0):
        r = np.random.default_rng(seed0)
        return dict(keys=np.array(["a"]), names=np.array([f"s{i}" for i in range(40)]), seed0=seed0,
                    primal=r.poisson(50.0, (16, 40)).astype(float),
                    tangent=(r.normal(1.0, 0.3, (1, 16, 40)) + shift))  # fmt: skip

    ok, lines = mc.agree(rec(0), rec(16))
    assert ok and all("agrees" in x and "independent" in x for x in lines), lines
    ok, lines = mc.agree(rec(0), rec(16, shift=0.3))
    assert not ok and "DIFFERS" in lines[1] and "agrees" in lines[0]
    r = rec(0)  # paired: a deterministic offset within float32 rounding is no failure, one past it is
    near = dict(r, tangent=r["tangent"] * (1.0 + 2e-7))
    assert mc.agree(r, near)[0]
    assert not mc.agree(r, dict(r, tangent=r["tangent"] * (1.0 + 1e-4)))[0]


def _coupled(rng, k, n, delta, eps=0.01, w=0.005):
    """Return per-seed outputs (k, 1) of two sides sharing every uniform, and each seed's photons (n, 1, 2) per side.

    A photon at reference weight w plays the roulette at eps; on one side its weight is w (1 + delta) (the live values
    reweighted, the ratio carried by a survivor), on the other the roulette reads w (1 + delta) itself: an unbiased
    pair whose difference is the survivors' offset and its compensation, the rare photon kept on one side only.
    """
    a, b, ca, cb = [], [], [], []
    for _ in range(k):
        u = rng.random(n)
        pa = np.where(u < w / eps, eps * (1 + delta), 0.0)  # kept at wr / eps, then carries eps w / wr
        pb = np.where(u < w * (1 + delta) / eps, eps, 0.0)  # kept at its own weight / eps, then carries eps
        a.append([pa.sum()]), b.append([pb.sum()])
        ca.append(np.stack([pa, pa], -1)[:, None]), cb.append(np.stack([pb, pb], -1)[:, None])
    return np.array(a), np.array(b), ca, cb


def test_the_gradient_check_runs_its_seeds_as_blocks_of_few_launches():
    """A seed is a block of N photons: the seeds a launch of at most ``api.CHUNK`` photons holds run in one simulate
    (at seed j for the j-th launch), every seed once and in order, the first K seeds the same blocks whatever the
    seeds asked for (the ladder's K and the production test's)."""
    runs, calls = object.__new__(gradients._Runs), []
    runs.o, runs.per_launch = dict(photons=3), 2

    def f(j, m):
        calls.append((j, m))
        return (np.arange(j * 2 * 3 * 2, (j * 2 + m) * 3 * 2, dtype=float),)  # photon id x 2 cells: (m N, 1, 2)

    (c,) = runs._blocks(f, 5)
    assert calls == [(0, 2), (1, 2), (2, 1)] and c.shape == (5, 3, 1, 2)
    assert np.array_equal(c.ravel(), np.arange(5 * 3 * 2)) and np.array_equal(runs._blocks(f, 3)[0], c[:3])
    assert gradients.groups(c).shape == (5, 2, 2)


def test_the_value_test_floor_is_the_unsampled_flips_variance():
    """Two sides on the same uniforms, unbiased, whose decisions differ rarely (0.01 per seed): on 16 seeds the paired
    spread shows the survivors' offset without its compensation and the test rejects nearly always; with the floor
    from the offsets (``gradients.disagreement``) it rejects at about its level, and still finds a bias of a few
    floors."""
    rng = np.random.default_rng(12)
    level, runs, k, n, delta = 0.05, 300, 16, 2000, 1e-5
    rej = {"none": 0, "floor": 0, "bias": 0}
    for _ in range(runs):
        a, b, ca, cb = _coupled(rng, k, n, delta)
        floor = np.sqrt(sum(gradients.disagreement(x, y) for x, y in zip(ca, cb, strict=True))[0, :1]) / k
        rej["none"] += stats.mean_test(a, b, paired=True, level=level)["passed"] is False
        rej["floor"] += stats.mean_test(a, b, paired=True, level=level, floor=floor)["passed"] is False
        rej["bias"] += stats.mean_test(a + 5 * floor, b, paired=True, level=level, floor=floor)["passed"] is False
    sd = np.sqrt(level * (1 - level) / runs)
    assert rej["none"] / runs > 0.5, rej
    assert rej["floor"] / runs <= level + 3 * sd, rej
    assert rej["bias"] / runs >= 0.8, rej


def _no_power(*args, **kw):
    """A statistical test whose outputs all lack power (``stats.mean_test``'s result then)."""
    return dict(z=np.zeros(6), df=np.zeros(6), power=np.zeros(6, bool), stat=0.0, p=1.0, n=0, level=1e-3, passed=None)


def test_a_gate_never_passes_on_nothing():
    """The one rule (``stats.verdict``, ``stats.gate``): a failure fails; no result passing, an empty set included, is
    no verdict and fails a gate; a summary with no family gated fails."""
    assert stats.verdict([]) is None and stats.gate([]) is False
    assert stats.verdict([None, None]) is None and stats.gate([None]) is False
    assert stats.verdict([True, None]) is True and stats.gate([True, None]) is True
    assert stats.verdict([True, False, None]) is False and stats.gate([False]) is False
    reported = [records.row("gradients", "toy", "dQ a", 0.0, passed=None)]
    assert gradients.summary("toy", reported, 1, 0.0, {})["pass"] is False
    assert gradients.summary("toy", [], 0, 0.0, {})["pass"] is False


def test_no_power_is_reported_never_agreement(monkeypatch):
    """Records with too few seeds for any difference to show have no verdict, and the gate does not pass on them; a
    gradient family whose statistical tests lack power keeps a failed exactness test (deterministic: it needs no
    power), passes on a passed one, and is reported with neither."""
    from lumen.compare import mc

    def rec(seed0):
        r = np.random.default_rng(seed0)
        return dict(keys=np.array(["a"]), names=np.array(["s0", "s1"]), seed0=seed0,
                    primal=r.poisson(50.0, (3, 2)).astype(float), tangent=r.normal(1.0, 0.3, (1, 3, 2)))  # fmt: skip

    ok, lines = mc.agree(rec(0), rec(3))  # 3 seeds: below ln(tests / ALPHA)
    assert ok is False and all("no power" in x for x in lines), lines
    monkeypatch.setattr(stats, "mean_test", _no_power)
    monkeypatch.setattr(gradients, "at", lambda p, fam, t: t)
    wrong = gradients.family(_Runs(wrong_ad=True), ("k", "mul", None, True))
    assert wrong["passed"] is False and "not exact" in wrong["note"] and "without power" in wrong["note"]
    assert gradients.family(_Runs(), ("k", "mul", None, True))["passed"] is True  # exact, and nothing failed
    rough = gradients.family(_Runs(ladder="edge"), ("k", "mul", None, False))
    assert rough["passed"] is None and "no test has power" in rough["note"]


def test_a_failing_gradient_row_names_its_test_and_statistic(monkeypatch):
    """The note of a failed statistical test is what was measured (the test, its score and p against its level), not
    an explanation."""
    monkeypatch.setattr(gradients, "at", lambda p, fam, t: t)
    off = gradients.family(_Runs(ad_tiny=0.05), ("k", "mul", None, True))
    assert off["passed"] is False and "production off (z " in off["note"] and "roulette" not in off["note"]


def test_a_charge_row_where_lumen_detects_nothing_fails():
    """lumen at 0 against a reference count has an error (the two samples' mean as Poisson variance) and a score,
    never z = 0; a reference count too small to reject at the level is reported (no power)."""
    t = stats.ratio_test(0.0, 0.0, 50.0)
    assert t["passed"] is False and t["err"] > 0 and t["z"] == pytest.approx(-10.0) and t["ratio"] == 0.0
    assert stats.ratio_test(0.0, 0.0, 3.0)["passed"] is None and stats.ratio_test(52.0, 4.0, 50.0)["passed"] is True
    s, nt = 2, 10  # sensors, time nodes
    r = dict(charge=np.zeros((s, 1)), charge_var=np.zeros((s, 1)), Q2=np.zeros((s, 1)), photons=1000,
             H=np.zeros((1, 1, nt)), **dict.fromkeys(("total", "total_Q2", "total_var", "Tw_total", "Tw_total_var",
                                                       "cov_total"), np.zeros(1)))  # fmt: skip
    ctx = dict(can=np.arange(s), types=np.array(["pmt", "pmt"]), dist=np.array([1.0, 2.0]), launched=500.0,
               distance_groups=1, p_group=np.ones(1), t_ref=np.full(60, 3.0), dt=1.0, tests=1)  # fmt: skip
    row = charge.compare_band(r, 0, np.array([30.0, 30.0]), np.ones(s), ctx)
    assert row["mu"] == 0.0 and row["ratio_passed"] is False and row["z"] < -3.0
    health = dict(truncated=0.0, lost=0.0, abandoned=0.0, escaped=0.0, photons=1000, launched=500.0)
    rows = charge._rows("toy", {"reference": "ref"}, [dict(row, src=0, band=0)], health, {"gated": True})
    assert [x["pass"] for x in rows if x["quantity"].startswith("ratio")] == [False, False]
    # a navigation failure gates on every detector: lost or abandoned weight that could move the total beyond its
    # Monte Carlo error (here 0) fails the check
    assert {x["quantity"]: x["pass"] for x in rows}["lost and abandoned weight"] is True
    rows = charge._rows(
        "toy", {"reference": "ref"}, [dict(row, src=0, band=0)], dict(health, lost=2.0), {"gated": True}
    )
    assert {x["quantity"]: x for x in rows}["lost and abandoned weight"]["pass"] is False


def _timed(rng, n, scale, shift=0.0, weighted=False):
    """A lumen-like sample of n photons (weight 1, or roulette-like: half dropped, the rest weight 2) detected at
    exponential times: its totals' moments, and its times split onto nodes as ``Detected`` does."""
    t = rng.exponential(scale, n) + shift
    w = np.where(rng.random(n) < 0.5, 0.0, 2.0) if weighted else np.ones(n)
    tw = w * t
    var = lambda a, b: n / (n - 1.0) * ((a * b).sum() - a.sum() * b.sum() / n)  # noqa: E731
    mom = dict(total=w.sum(), total_Q2=(w * w).sum(), Tw_total=tw.sum(), total_var=var(w, w), Tw_total_var=var(tw, tw),
               cov_total=var(w, tw))  # fmt: skip
    h = np.zeros(400)
    j = np.floor(t).astype(int)
    f = t - j
    for jj, ww in ((j, 1.0 - f), (j + 1, f)):
        ok = jj < 400
        np.add.at(h, jj[ok], (w * ww)[ok])
    return mom, h


@pytest.mark.parametrize("weighted", [False, True])
def test_the_time_tests_hold_their_level_and_see_a_shift(weighted):
    """The arrival-time tests (``stats.mean_time_test``, ``stats.times``) on samples of one distribution pass at
    about their level (lumen's error from its photons' moments, the KS sample its Kish count); a shift of a tenth of
    the times' spread over 1e5 hits fails both."""
    rng = np.random.default_rng(7)
    level = stats.ALPHA
    zs, fails = [], 0
    for _ in range(200):
        mom, hl = _timed(rng, 20000, 20.0, weighted=weighted)
        ref = rng.exponential(20.0, 10000)
        mt = stats.mean_time_test(mom["total"], mom["Tw_total"], mom["total_var"], mom["Tw_total_var"],
                                  mom["cov_total"], ref, level)  # fmt: skip
        n_eff = float(stats.effective_count(mom["total"], mom["total_Q2"]))
        tm = stats.times(hl, stats.node_split(ref, 1.0, 400)[0], 1.0, n_eff, level)
        zs.append(mt["z"])
        fails += (mt["passed"] is False) + (tm["ks_passed"] is False)
    assert abs(np.mean(zs)) < stats.z_limit(df=199) / np.sqrt(200) and 0.8 < np.std(zs) < 1.2, (np.mean(zs), np.std(zs))
    assert fails <= 2  # 400 tests at 0.27 %: about 1 expected
    mom, hl = _timed(rng, 200000, 20.0, shift=2.0, weighted=weighted)
    ref = rng.exponential(20.0, 100000)
    mt = stats.mean_time_test(mom["total"], mom["Tw_total"], mom["total_var"], mom["Tw_total_var"], mom["cov_total"],
                              ref, level)  # fmt: skip
    n_eff = float(stats.effective_count(mom["total"], mom["total_Q2"]))
    tm = stats.times(hl, stats.node_split(ref, 1.0, 400)[0], 1.0, n_eff, level)
    assert mt["passed"] is False and mt["dt"] == pytest.approx(2.0, abs=0.3) and tm["ks_passed"] is False
    assert stats.mean_time_test(10.0, 100.0, 1.0, 1.0, 0.0, np.full(3, 5.0), level)["passed"] is None  # no power


def test_gpu_sh_refuses_a_cpu_fallback(tmp_path, monkeypatch):
    """tools/ci/gpu.sh stops before the physics tier when JAX does not run on a GPU (the tier would skip itself)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "tools" / "ci" / "gpu.sh"
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("OUT", str(tmp_path))
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)  # this python first
    p = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=300)
    assert p.returncode != 0 and "JAX runs on cpu, not a GPU" in p.stderr, (p.returncode, p.stdout, p.stderr)
    assert "passed" not in p.stdout


def _probe(monkeypatch, g4_mat, g4_pv):
    """Geant4's answer at the check's points, without g4ref (``geometry.geant4_probe``'s return)."""
    from lumen.compare import geometry

    def fake(g4ref, gdml, pts, prefix):
        return np.array(g4_mat, object), np.array(g4_pv, object), np.ones(len(pts), int), 0.0

    monkeypatch.setattr(geometry, "geant4_probe", fake)


def _located(df, mat, pv):
    n = len(mat)
    return dict(df=df, lv="Det", pts=np.zeros((n, 3)), kind=np.ones(n, int), n_uniform=0, mat=np.array(mat, object),
                pv=np.array(pv, object), inst=np.zeros(n, int), used_mat=np.array(mat, object),
                used_inst=-np.ones(n, int), mesh_pv=set(), seconds={})  # fmt: skip


def _overlap_df(skin_b=None):
    """Two sibling LAr volumes A and B overlapping by less than the contact tolerance (the sliver a probe lands in),
    each its own placement; B optionally carrying a skin surface."""
    from types import SimpleNamespace

    from lumen.format import schema

    pl = [SimpleNamespace(name="pvA0x1", volume="A"), SimpleNamespace(name="pvB0x2", volume="B")]
    skins = (schema.Skin("skinB", surface=skin_b, volume="B"),) if skin_b else ()
    return SimpleNamespace(name="toy", placements=pl, skins=skins, borders=())


def test_a_placement_name_alone_is_reported_and_a_material_or_surface_mismatch_fails(monkeypatch, tmp_path):
    """The geometry check passes a point where lumen and Geant4 agree on the material and the optical surfaces though
    they name different placements (siblings of one material overlapping by less than the contact tolerance: lumen's
    A, Geant4's B), counting it with an example; a different material, or different surfaces, fails."""
    from lumen.compare import geometry

    same = _located(_overlap_df(), ["LAr", "LAr"], ["pvA", "pvA"])
    _probe(monkeypatch, ["LAr", "LAr"], ["pvA", "pvB"])
    r = geometry.compare(same, "toy.gdml", "g4ref", tmp_path / "a")
    assert r["mismatch_outside_meshes"] == 0 and r["placement_mismatch"] == 0 and r["placement_name_only"] == 1
    assert r["placement_name_example"][:2] == ["pvA", "pvB"]

    _probe(monkeypatch, ["LAr", "STEEL"], ["pvA", "pvB"])  # another material there: fails
    r = geometry.compare(same, "toy.gdml", "g4ref", tmp_path / "b")
    assert r["material_mismatch"] == 1 and r["mismatch_outside_meshes"] == 1

    skinned = _located(_overlap_df(skin_b="reflector"), ["LAr", "LAr"], ["pvA", "pvA"])
    _probe(monkeypatch, ["LAr", "LAr"], ["pvA", "pvB"])  # the same material, but B carries a skin A has not: fails
    r = geometry.compare(skinned, "toy.gdml", "g4ref", tmp_path / "c")
    assert r["placement_mismatch"] == 1 and r["placement_name_only"] == 0 and r["mismatch_outside_meshes"] == 1


def test_the_geometry_verdict_counts_the_points_in_the_detector_volume(monkeypatch, tmp_path):
    """A mismatch outside the detector volume (its box reaches the surroundings: overlapping siblings there that lumen
    neither transports light in nor resolves) is reported, not failed; one inside fails, whichever side places the
    point inside: lumen's scene as simulated, or Geant4 in a placement of the detector."""
    from lumen.compare import geometry

    # points: 0 outside on both sides, a material mismatch; 1 inside as lumen simulates it; 2 inside by Geant4's name
    lum = _located(_overlap_df(), ["Foam", "LAr", "LAr"], ["pvA", "pvA", "pvA"])
    lum["used_inst"] = np.array([-1, 0, -1])
    lum["detector_pv"] = {"pvB"}
    _probe(monkeypatch, ["Air", "LAr", "LAr"], ["pvA", "pvA", "pvB"])
    r = geometry.compare(lum, "toy.gdml", "g4ref", tmp_path / "a")
    assert r["detector_points"] == 2 and r["mismatch_outside_detector"] == 1 and r["mismatch_in_detector"] == 0
    _probe(monkeypatch, ["Air", "LAr", "STEEL"], ["pvA", "pvA", "pvB"])  # Geant4 has steel in the detector: fails
    r = geometry.compare(lum, "toy.gdml", "g4ref", tmp_path / "b")
    assert r["mismatch_in_detector"] == 1 and r["mismatch_outside_detector"] == 1


def test_the_detector_volume_s_names_are_its_placement_and_every_one_below_it(monkeypatch):
    from types import SimpleNamespace as V

    from lumen.build import lowering
    from lumen.compare import geometry

    pl = [V(name="pvDet0x1", volume="Det"), V(name="pvIn", volume="In"), V(name="pvDeep", volume="Leaf"),
          V(name="pvOut", volume="Out")]  # fmt: skip
    vols = {"W": V(daughters=(0, 3)), "Det": V(daughters=(1,)), "In": V(daughters=(2,)), "Leaf": V(daughters=()),
            "Out": V(daughters=())}  # fmt: skip
    df = V(placements=pl, volumes=vols, detector_volume="Det")
    monkeypatch.setattr(lowering, "find_detector", lambda df_, spec: V(lv="Det", placement="pvDet0x1"))
    assert geometry.detector_names(df) == ({"pvDet", "pvIn", "pvDeep"}, {"pvOut"})
    monkeypatch.setattr(lowering, "find_detector", lambda df_, spec: V(lv="W", placement=None))  # the world
    assert geometry.detector_names(df) == (None, set())

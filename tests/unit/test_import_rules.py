"""The general import rules (lumen.build.import_rules): a thin WLS or sensor volume makes the detector float64, and
absorbed at entry."""

import dataclasses

import numpy as np
import pytest
from film_toy import RECIPE, film_gdml
from optics_toy import read_toy

import lumen
from lumen.build import import_rules
from lumen.format import schema

# holder poses (mm, GDML deg): unrotated, 180 deg about y (SBND's East foils), -+90 about z, 90 about y, and 90
# about x then z (a composite: the order of the angles matters)
HOLDERS = (((-500, 0, -500), None), ((500, 0, -500), (0, 180, 0)), ((-500, 0, 500), (0, 0, 90)),
           ((500, 0, 500), (0, 0, -90)), ((0, 0, 0), (0, 90, 0)), ((0, 450, 0), (90, 0, 90)))  # fmt: skip


def convert(tmp_path, text):
    src = tmp_path / "film.gdml"
    src.write_text(text)
    return lumen.load(lumen.convert(src, tmp_path / "film.lumen", recipe=RECIPE))


def test_a_wls_film_thinner_than_float32_resolves_makes_the_detector_float64(tmp_path):
    """A 20 nm WLS box (its wall below float32's contact tolerance where it is placed) is converted in float64, the
    report naming it, and loading it in float32 is refused (it warned, and ran the layer untracked); the 25.4 um slab
    (SBND's split TPB) stays float32, tracked as a volume, its material Geant4's (bulk WLS), the foil keeping its
    skin."""
    from lumen.format import io

    src = _write(tmp_path, "thin", film_gdml(HOLDERS[:2], film=2e-5))
    path = lumen.convert(src, tmp_path / "thin.lumen", recipe=RECIPE)
    df = io.read(path)
    assert df.precision == "float64"
    assert any("precision float64" in r and "FilmLV" in r for r in df.report), df.report
    with pytest.raises(ValueError, match="asks for precision 'float64'.*would not be tracked"):
        lumen.load(path, precision="float32")
    det = convert(tmp_path, film_gdml(HOLDERS))
    assert det.file.precision == "float32" and det.precision == "float32"
    assert det.file.materials["Shifter"].optics.name == "geant4"
    assert [k.surface for k in det.file.skins if k.volume == "FoilLV"] == ["paint"]
    assert [c.name for c in det.parts.library.media["Shifter"].medium.channels] == ["wls"]


def test_a_float64_detector_s_placements_are_checked_at_float64(tmp_path):
    """The thin film makes the detector float64; its two counting slabs overlap by 100 nm, deeper than float64's
    contact tolerance there (4e-9 m) and within float32's (3.4e-6 m). The placement check ran at float32 whatever
    the file's precision, so it took the overlap for a contact and reported none."""
    from lumen.format import io

    text = film_gdml(HOLDERS[:2], film=2e-5).replace('x="0" y="700"', 'x="0" y="-690.0001"')
    df = io.read(lumen.convert(_write(tmp_path, "overlap", text), tmp_path / "overlap.lumen", recipe=RECIPE))
    assert df.precision == "float64"
    assert any("Slab1LV owned by Slab0LV" in r for r in df.report), [r for r in df.report if "placement" in r]


def _write(tmp_path, name, text):
    src = tmp_path / f"{name}.gdml"
    src.write_text(text)
    return src


def test_a_wall_is_the_median_chord_across_it_whatever_the_solid():
    """The wall census (lumen.geometry.walls) of a slab, a box, a tube's wall and a sphere's shell: their thickness."""
    from lumen.geometry import solids as so
    from lumen.geometry import walls

    def boxed(node, half):
        node.bbox = (-np.asarray(half, float), np.asarray(half, float))
        return node

    def box(hx, hy, hz):
        planes = [
            ((1, 0, 0), hx),
            ((-1, 0, 0), hx),
            ((0, 1, 0), hy),
            ((0, -1, 0), hy),
            ((0, 0, 1), hz),
            ((0, 0, -1), hz),
        ]
        return boxed(so.q_planes(planes), (hx, hy, hz))

    r, h = 0.5, 3.5e-6
    tube = so.Op(
        "sub", boxed(so.q_cyl(r + h, -1.0, 1.0), (r + h, r + h, 1.0)), boxed(so.q_cyl(r, -1.1, 1.1), (r, r, 1.1))
    )
    shell = so.Op("sub", boxed(so.q_sphere(0.1 + 2e-6), (0.1 + 2e-6,) * 3), boxed(so.q_sphere(0.1), (0.1,) * 3))
    assert walls.thickness(box(1.0, 1.0, 5e-7)) == pytest.approx(1e-6, rel=1e-6)
    assert walls.thickness(tube) == pytest.approx(h, rel=0.05)
    assert walls.thickness(shell) == pytest.approx(2e-6, rel=0.05)
    assert 0.5 < walls.thickness(box(0.5, 1.0, 1.5)) < 2.0  # about its smallest side, 1 m


def test_the_import_rules_apply_once(tmp_path):
    """a converted detector read back (from YAML) meets the rules again and is unchanged"""
    from lumen.format import io

    df = convert(tmp_path, film_gdml(HOLDERS)).file
    again = import_rules.apply(df)
    assert io.content_digest(io.to_files(again)) == io.content_digest(io.to_files(df))


def _mesh_toy(df, absorption):
    mats = dict(df.materials)
    a = schema.Property("ABSLENGTH", np.array([absorption, absorption]), energy=np.array([1.0, 20.0]))
    mats["Steel"] = dataclasses.replace(mats["Steel"], properties={"ABSLENGTH": a})
    tris = np.array(
        [
            [[0, 0, 0], [0.01, 0, 0], [0, 0.02, 0]],
            [[0, 0, 0], [0, 0.02, 0], [0, 0, 0.03]],
            [[0, 0, 0], [0, 0, 0.03], [0.01, 0, 0]],
            [[0.01, 0, 0], [0, 0, 0.03], [0, 0.02, 0]],
        ],
        float,
    )
    solids = {**df.solids, "b": dataclasses.replace(df.solids["b"], type="tessellated", mesh="b")}  # Blk is a mesh
    return dataclasses.replace(df, materials=mats, solids=solids, meshes={**df.meshes, "b": tris})


@pytest.mark.parametrize("absorption", [1e-11, 1e-6])
def test_a_mesh_material_absorbing_within_the_band_is_tracked_as_geant4_tracks_it(tmp_path_factory, absorption):
    """No import rule binds a mesh's material opaque: it dropped the Fresnel reflection at the mesh's face (a CSG box
    of the same material kept it), and every other volume of that material turned opaque too (ANNIE's tank wall)."""
    df = import_rules.apply(_mesh_toy(read_toy(tmp_path_factory), absorption))
    assert df.materials["Steel"].optics.name == "geant4" and df.materials["Liq"].optics.name == "geant4"
    assert not any("bound opaque" in r for r in df.report)


@pytest.mark.parametrize("opaque", [True, False])
def test_an_opaque_material_offers_no_light_to_sources(tmp_path_factory, opaque):
    """A material bound opaque (``lumen:opaque``) has no RINDEX parameter, so a Cherenkov source in it is refused and
    an event's steps in it are left out."""
    from lumen.build import spec

    toy = _mesh_toy(read_toy(tmp_path_factory), 1e-11)
    n = schema.Property("RINDEX", np.array([1.33, 1.34]), energy=np.array([1.0, 20.0]))
    steel = dataclasses.replace(toy.materials["Steel"], properties={**toy.materials["Steel"].properties, "RINDEX": n})
    if opaque:
        steel = dataclasses.replace(steel, optics=schema.OpticsModel("lumen:opaque", settings={}, origin="recipe"))
    df = dataclasses.replace(toy, materials={**toy.materials, "Steel": steel})
    assert ("materials/Steel/RINDEX" not in spec.detector_values(df, {})[0]) is opaque


def test_a_write_to_a_parameters_table_raises(tmp_path_factory):
    from lumen.build import spec

    df = read_toy(tmp_path_factory)
    t = next(v for v in spec.detector_values(df, {})[0].values() if hasattr(v, "energy"))
    with pytest.raises(ValueError, match="read-only"):
        t.value[:] = 1.0

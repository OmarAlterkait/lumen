"""g4ref (lumen.compare's Geant4 reference application) run on small geometries: needs the lumen-sim image (Geant4
10.7.4 and its tool chain, ``LUMEN_SIM_TOOLCHAIN``); g4ref is compiled once for the module."""

import shutil
import subprocess

import numpy as np
import pytest

from lumen.compare import recipes


def _geant4() -> bool:
    try:
        recipes.toolchain()
    except recipes.RecipeError:
        return False
    return shutil.which("geant4-config") is not None


pytestmark = [pytest.mark.slow, pytest.mark.skipif(not _geant4(), reason="needs Geant4 (the lumen-sim image)")]

C_MM_NS = 299.792458

# A 0.1 mm TPB coat and a 1 m gas box beside it (siblings sharing the face z = 0), a glisur ground
# dielectric_dielectric border between them both ways (NEXT-100's gas <-> TPB kind, polish 0.01), and a sensor at
# the gas box's far end. Lengths in mm.
GDML = """<?xml version="1.0" encoding="UTF-8" ?>
<gdml>
<define>
  <matrix name="RI_GAS" coldim="2" values="1.0*eV 1.01 12.0*eV 1.01"/>
  <matrix name="RI_TPB" coldim="2" values="1.0*eV 1.67 12.0*eV 1.67"/>
  <matrix name="ABS_LONG" coldim="2" values="1.0*eV 1.0e6 12.0*eV 1.0e6"/>
  <matrix name="ABS_TPB" coldim="2" values="1.0*eV 1.0 12.0*eV 1.0"/>
</define>
<materials>
  <element name="toyXe" formula="Xe" Z="54"> <atom value="131.29"/> </element>
  <element name="toyC" formula="C" Z="6"> <atom value="12.011"/> </element>
  <material name="GXe" state="gas"> <property name="RINDEX" ref="RI_GAS"/>
    <property name="ABSLENGTH" ref="ABS_LONG"/> <D value="0.09"/> <fraction n="1.0" ref="toyXe"/> </material>
  <material name="TPB" state="solid"> <property name="RINDEX" ref="RI_TPB"/>
    <property name="ABSLENGTH" ref="ABS_TPB"/> <D value="1.08"/> <fraction n="1.0" ref="toyC"/> </material>
</materials>
<solids>
  <box name="world_s" x="3000" y="3000" z="3000" lunit="mm"/>
  <box name="coat_s" x="2" y="2" z="0.1" lunit="mm"/>
  <box name="active_s" x="2000" y="2000" z="1000" lunit="mm"/>
  <box name="sens_s" x="2000" y="2000" z="10" lunit="mm"/>
  <opticalsurface name="TPB_GLISUR" model="glisur" finish="ground" type="dielectric_dielectric" value="0.01"/>
</solids>
<structure>
  <volume name="SENS"> <materialref ref="GXe"/> <solidref ref="sens_s"/> </volume>
  <volume name="ACTIVE"> <materialref ref="GXe"/> <solidref ref="active_s"/>
    <physvol name="sens"> <volumeref ref="SENS"/> <position name="sens_p" z="495" unit="mm"/> </physvol>
  </volume>
  <volume name="COAT"> <materialref ref="TPB"/> <solidref ref="coat_s"/> </volume>
  <volume name="WORLD"> <materialref ref="GXe"/> <solidref ref="world_s"/>
    <physvol name="coat"> <volumeref ref="COAT"/> <position name="coat_p" z="-0.05" unit="mm"/> </physvol>
    <physvol name="active"> <volumeref ref="ACTIVE"/> <position name="active_p" z="500" unit="mm"/> </physvol>
  </volume>
  <bordersurface name="coat_active" surfaceproperty="TPB_GLISUR">
    <physvolref ref="coat"/> <physvolref ref="active"/> </bordersurface>
  <bordersurface name="active_coat" surfaceproperty="TPB_GLISUR">
    <physvolref ref="active"/> <physvolref ref="coat"/> </bordersurface>
</structure>
<setup name="Default" version="1.0"> <world ref="WORLD"/> </setup>
</gdml>
"""


@pytest.fixture(scope="module")
def g4ref(tmp_path_factory):
    """The g4ref binary of this lumen's g4ref.cc, compiled into a temporary cache."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LUMEN_CACHE", str(tmp_path_factory.mktemp("cache")))
        return str(recipes.G4ref.binary())


def test_light_leaving_a_glisur_coat_crosses_the_gas_at_the_gas_s_speed(g4ref, tmp_path):
    """Photons born in the coat that leave it through the glisur border reach the sensor 1 m away at the gas's group
    velocity (c / 1.01): every hit's flight time over its distance from the source is the gas's index (the path in
    the coat is at most a few mm). Geant4's glisur facet loop can refract, swap the media and then reflect, ending
    beyond the border with a reflection status; g4ref's speed reset used to give such a photon the coat's speed,
    c / 1.67, for its whole flight through the gas (the NEXT toy's late Geant4 times)."""
    (tmp_path / "toy.gdml").write_text(GDML)
    (tmp_path / "sources.cfg").write_text("0 0 -0.05 200000 2.95\n")
    subprocess.run([g4ref, "--gdml", str(tmp_path / "toy.gdml"), "--config", str(tmp_path / "sources.cfg"),
                    "--sens-regex", "^SENS$", "--seed", "1", "--out", str(tmp_path / "run")],
                   check=True, capture_output=True)  # fmt: skip
    h = np.load(tmp_path / "run_hits.npy")
    n_app = h["t"] * C_MM_NS / np.sqrt(h["x"] ** 2 + h["y"] ** 2 + (h["z"] + 0.05) ** 2)
    assert len(h) > 10000 and np.median(n_app) == pytest.approx(1.01, abs=0.005), (len(h), np.median(n_app))
    slow = int(np.sum(n_app > 1.3))
    assert slow == 0, f"{slow} of {len(h)} hits crossed the gas slower than c / 1.3 (max index {n_app.max():.3f})"


THREE = ("--iscalc-prescale", "1", "--iscalc-qproton", "1", "--iscalc-temperature", "87")


@pytest.mark.parametrize("given", [(), THREE, ("--iscalc-recombination", "ellipsmodbox_larql")])
def test_iscalc_has_no_default_configuration(g4ref, tmp_path, given):
    """--iscalc runs with the experiment's ScintPreScale, proton quenching, temperature and recombination model given
    explicitly; a missing one is refused, not taken from SBND."""
    (tmp_path / "toy.gdml").write_text(GDML)
    r = subprocess.run([g4ref, "--gdml", str(tmp_path / "toy.gdml"), "--gun", "mu-", "--gun-mev", "100", "--events",
                        "1", "--iscalc", "GXe", *given, "--out", str(tmp_path / "run")],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 2 and "--iscalc needs" in r.stderr, (r.returncode, r.stderr[-500:])


# A 1 m block of a NaI-like scintillator (10 photons / MeV, enough to light every deposit's step) that contains a
# 662 keV gamma's shower. Lengths in mm.
SCINT_GDML = """<?xml version="1.0" encoding="UTF-8" ?>
<gdml>
<define>
  <matrix name="RI" coldim="2" values="1.0*eV 1.8 12.0*eV 1.8"/>
  <matrix name="ABS" coldim="2" values="1.0*eV 1.0e6 12.0*eV 1.0e6"/>
  <matrix name="FAST" coldim="2" values="1.0*eV 1.0 12.0*eV 1.0"/>
  <matrix name="YIELD" coldim="1" values="10.0"/>
  <matrix name="ONE" coldim="1" values="1.0"/>
  <matrix name="TAU" coldim="1" values="10.0"/>
</define>
<materials>
  <element name="toyNa" formula="Na" Z="11"> <atom value="22.99"/> </element>
  <element name="toyI" formula="I" Z="53"> <atom value="126.904"/> </element>
  <material name="Scint" state="solid"> <property name="RINDEX" ref="RI"/> <property name="ABSLENGTH" ref="ABS"/>
    <property name="FASTCOMPONENT" ref="FAST"/> <property name="SCINTILLATIONYIELD" ref="YIELD"/>
    <property name="RESOLUTIONSCALE" ref="ONE"/> <property name="FASTTIMECONSTANT" ref="TAU"/>
    <property name="YIELDRATIO" ref="ONE"/>
    <D value="3.67"/> <composite n="1" ref="toyNa"/> <composite n="1" ref="toyI"/> </material>
</materials>
<solids> <box name="world_s" x="1000" y="1000" z="1000" lunit="mm"/> </solids>
<structure> <volume name="WORLD"> <materialref ref="Scint"/> <solidref ref="world_s"/> </volume> </structure>
<setup name="Default" version="1.0"> <world ref="WORLD"/> </setup>
</gdml>
"""


@pytest.mark.parametrize("light", ["--scintillation", "--cherenkov"])
def test_a_gamma_s_local_deposits_are_steps_when_scintillation_is_on(g4ref, tmp_path, light):
    """With scintillation, a contained 662 keV gamma's steps hold its whole energy: the neutral steps that deposit
    energy (a photoabsorption's binding energy, sub-cut electrons) are recorded as points at their ends, where
    G4Scintillation makes their light, with that light counted. They used to be left out, and the light of a
    photopeak event with them (the iodine K shell, 33 keV of 662). A Cherenkov-only run records charged steps alone,
    as before (a neutral step makes no Cherenkov light)."""
    (tmp_path / "toy.gdml").write_text(SCINT_GDML)
    subprocess.run([g4ref, "--gdml", str(tmp_path / "toy.gdml"), "--gun", "gamma", "--gun-mev", "0.662", "--events",
                    "20", light, "--kill-optical", "--seed", "3", "--out", str(tmp_path / "run")],
                   check=True, capture_output=True)  # fmt: skip
    s = np.load(tmp_path / "run_steps.npy")
    neutral = s[s["q"] == 0]
    if light == "--cherenkov":
        assert len(neutral) == 0 and np.all(s["pdg"] != 22), np.unique(s["pdg"])
        return
    assert len(neutral) > 0 and np.all(neutral["pdg"] == 22) and np.all(neutral["edep"] > 0), np.unique(s["pdg"])
    for a, b in (("x0", "x1"), ("y0", "y1"), ("z0", "z1"), ("t0", "t1")):
        assert np.array_equal(neutral[a], neutral[b]), a
    assert np.all(neutral["len"] == 0) and np.sum(neutral["ns"]) > 0
    per_event = np.bincount(s["evt"], weights=s["edep"].astype(float), minlength=20)
    assert per_event == pytest.approx(0.662, abs=2e-4), per_event

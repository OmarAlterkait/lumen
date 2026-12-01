"""The NEXT-like toy detectors of lumen's NEXT tests, and the reduction of their Geant4 runs.

    python tools/g4ref/next_toy.py write tests/data/next_toy      # the GDML cases (committed)
    python tools/g4ref/next_toy.py reduce tests/data/next_toy RUNDIR/<case>  # the reference counts

One geometry at NEXT-100's scales (a metre-scale teflon light tube coated with 3 um of TPB whose inner face lies on
the active gas; a SiPM board at one end, its teflon mask carrying a 4 um TPB coating whose face lies on the gas
through the mask and the board, four SiPM windows with sensitive areas; a PMT at the other end), in four cases that
switch on one kind of surface each:

- ``plain``: the sensors' own skins only (polished dielectric_metal with EFFICIENCY, Geant4's InvokeSD) and the light
  tube's unified ground skin;
- ``sigma1``: ``plain`` and the mask's unified ground skin with sigma_alpha = 1 rad;
- ``glisur``: ``plain`` and the glisur ground dielectric_dielectric borders gas <-> TPB (polish 0.01), which the
  volumes meet across coincident faces only;
- ``all``: every surface together.

The surfaces are nexus's NEXT-100 kinds (``gas_tpb_teflon_surf``, ``SIPM_BOARD_MASK_OPSURF``, ``PHOTOCATHODE``,
``SIPM_OPSURF``, ``refl_Surf``); there is no wavelength shifting in the toy, so one photon energy runs through.

The Geant4 reference of each case is g4ref on its own GDML, from the two point sources of ``SOURCES`` (mm, photons,
eV):

    tools/g4ref/build.sh g4ref                       # against the Geant4 whose release goes into the manifest
    for c in plain sigma1 glisur all; do
      g4ref --gdml tests/data/next_toy/next_toy_$c.gdml --config sources.cfg \
            --sens-regex '^(PMT_PHOTOCATHODE|SIPM_SENSE)$' --seed 31 --batch 1000 --out run_$c
      python tools/g4ref/next_toy.py reduce tests/data/next_toy run_$c
    done

``reduce`` writes ``tests/data/next_toy/geant4.json``: per case, the detected photons per sensor group (pmt, sipm)
and per SiPM, as fractions of the photons launched, with their binomial errors, and the Geant4 release. A run that
wrote its hits (no ``--no-hits``; ``wls`` is run so, in chunks ``--chunk k --nchunks 40 --out run_wls/chunk<k>``,
which reproduce the unsplit run) also gives per group the hits' arrival times: their mean, its standard error, their
spread and their split onto ``T_NODES`` nodes ``T_DT`` apart, the inputs of the charge check's two time tests. The
toy's WLS delay is TPB's WLSTIMECONSTANT, 2 ns, under G4OpWLS's default "delta" profile (g4ref's ``--wls-profile``
default, and lumen's for a material without a ``wls_time_profile`` setting): the delay itself.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

SOURCES = ((0.0, 0.0, 0.0, 1000000, 2.95), (0.0, 0.0, -550.0, 1000000, 2.95))  # x y z N E_eV, mm
GROUPS = {"pmt": "PMT_PHOTOCATHODE", "sipm": "SIPM_SENSE"}
T_DT, T_NODES = 0.5, 128  # ns: the arrival-time nodes of a run with hits (``_times``; the wls hits end by 62 ns)

GDML = r"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- A NEXT-like toy at NEXT-100's scales, small enough for a test: a metre-scale teflon light tube coated with
     3 um of TPB whose inner face lies on the gas, a SiPM board at one end (a teflon mask carrying a TPB coating
     whose face lies on the gas, four SiPM windows with sensitive areas) and a PMT at the other, both read by
     their own skin surface. The surfaces are nexus's NEXT-100 kinds: a glisur ground dielectric_dielectric border
     gas <-> TPB (polish 0.01), a unified ground dielectric_metal skin on the mask (sigma_alpha 1 rad), a unified
     ground skin on the tube, and polished dielectric_metal skins with EFFICIENCY on the photocathode and the
     sensitive areas. Lengths in mm, as nexus writes them. The surfaces are filled in per case
     (tools/g4ref/next_toy.py). -->
<gdml>
<define>
  <matrix name="E2" coldim="2" values="1.0*eV 1.0 12.0*eV 1.0"/>
  <matrix name="RI_GAS" coldim="2" values="1.0*eV 1.01 12.0*eV 1.01"/>
  <matrix name="RI_TPB" coldim="2" values="1.0*eV 1.67 12.0*eV 1.67"/>
  <matrix name="RI_QUARTZ" coldim="2" values="1.0*eV 1.47 12.0*eV 1.47"/>
  <matrix name="ABS_LONG" coldim="2" values="1.0*eV 1.0e6 12.0*eV 1.0e6"/>
  <matrix name="ABS_TPB" coldim="2" values="1.0*eV 1.0e4 12.0*eV 1.0e4"/>
  <matrix name="REFL_TEFLON" coldim="2" values="1.0*eV 0.97 12.0*eV 0.97"/>
  <matrix name="REFL_ZERO" coldim="2" values="1.0*eV 0.0 12.0*eV 0.0"/>
  <matrix name="LOBE_ONE" coldim="2" values="1.0*eV 1.0 12.0*eV 1.0"/>
  <matrix name="EFF_SIPM" coldim="2" values="1.0*eV 0.4 12.0*eV 0.4"/>
  <matrix name="EFF_PMT" coldim="2" values="1.0*eV 0.3 12.0*eV 0.3"/>
</define>
<materials>
  <element name="toyXe" formula="Xe" Z="54"> <atom value="131.29"/> </element>
  <element name="toyC" formula="C" Z="6"> <atom value="12.011"/> </element>
  <material name="GXe" state="gas"> <property name="RINDEX" ref="RI_GAS"/>
    <property name="ABSLENGTH" ref="ABS_LONG"/> <D value="0.09"/> <fraction n="1.0" ref="toyXe"/> </material>
  <material name="TPB" state="solid"> <property name="RINDEX" ref="RI_TPB"/>
    <property name="ABSLENGTH" ref="ABS_TPB"/> <D value="1.08"/> <fraction n="1.0" ref="toyC"/> </material>
  <material name="Quartz" state="solid"> <property name="RINDEX" ref="RI_QUARTZ"/>
    <property name="ABSLENGTH" ref="ABS_LONG"/> <D value="2.2"/> <fraction n="1.0" ref="toyC"/> </material>
  <material name="Teflon" state="solid"> <D value="2.2"/> <fraction n="1.0" ref="toyC"/> </material>
  <material name="Copper" state="solid"> <D value="8.96"/> <fraction n="1.0" ref="toyC"/> </material>
</materials>
<solids>
  <box name="WorldBox" x="3000" y="3000" z="3000" lunit="mm"/>
  <tube name="GasTube" rmax="700" z="1600" deltaphi="360" aunit="deg" lunit="mm"/>
  <tube name="ActiveTube" rmax="500" z="1200" deltaphi="360" aunit="deg" lunit="mm"/>
  <tube name="TubeSolid" rmin="500" rmax="520" z="1200" deltaphi="360" aunit="deg" lunit="mm"/>
  <tube name="CoatSolid" rmin="500" rmax="500.003" z="1200" deltaphi="360" aunit="deg" lunit="mm"/>
  <box name="BoardBox" x="400" y="400" z="20" lunit="mm"/>
  <box name="MaskBox" x="200" y="200" z="6" lunit="mm"/>
  <box name="MaskCoatBox" x="200" y="200" z="0.004" lunit="mm"/>
  <box name="SipmBox" x="60" y="60" z="1" lunit="mm"/>
  <box name="SipmSenseBox" x="30" y="30" z="0.2" lunit="mm"/>
  <tube name="PmtBody" rmax="100" z="40" deltaphi="360" aunit="deg" lunit="mm"/>
  <tube name="PmtCath" rmax="95" z="0.2" deltaphi="360" aunit="deg" lunit="mm"/>
{solids}</solids>
<structure>
  <volume name="SIPM_SENSE"> <materialref ref="Copper"/> <solidref ref="SipmSenseBox"/> </volume>
  <volume name="SIPM"> <materialref ref="Quartz"/> <solidref ref="SipmBox"/>
    <physvol name="sipm_sense"> <volumeref ref="SIPM_SENSE"/>
      <position name="pss" unit="mm" x="0" y="0" z="-0.4"/> </physvol>
  </volume>
  <volume name="MASK_COAT"> <materialref ref="TPB"/> <solidref ref="MaskCoatBox"/> </volume>
  <volume name="MASK"> <materialref ref="Teflon"/> <solidref ref="MaskBox"/>
    <physvol name="mask_coat"> <volumeref ref="MASK_COAT"/>
      <position name="pmc" unit="mm" x="0" y="0" z="2.998"/> </physvol>
  </volume>
  <volume name="BOARD"> <materialref ref="Copper"/> <solidref ref="BoardBox"/>
    <physvol name="mask"> <volumeref ref="MASK"/> <position name="pm" unit="mm" x="0" y="0" z="7"/> </physvol>
    <physvol name="sipm1"> <volumeref ref="SIPM"/> <position name="ps1" unit="mm" x="-150" y="-150" z="9.5"/>
    </physvol>
    <physvol name="sipm2"> <volumeref ref="SIPM"/> <position name="ps2" unit="mm" x="150" y="-150" z="9.5"/>
    </physvol>
    <physvol name="sipm3"> <volumeref ref="SIPM"/> <position name="ps3" unit="mm" x="-150" y="150" z="9.5"/>
    </physvol>
    <physvol name="sipm4"> <volumeref ref="SIPM"/> <position name="ps4" unit="mm" x="150" y="150" z="9.5"/>
    </physvol>
  </volume>
  <volume name="PMT_PHOTOCATHODE"> <materialref ref="Copper"/> <solidref ref="PmtCath"/> </volume>
  <volume name="PMT"> <materialref ref="Quartz"/> <solidref ref="PmtBody"/>
    <physvol name="pmt_cath"> <volumeref ref="PMT_PHOTOCATHODE"/>
      <position name="pcath" unit="mm" x="0" y="0" z="-19.9"/> </physvol>
  </volume>
  <volume name="TUBE_COAT"> <materialref ref="TPB"/> <solidref ref="CoatSolid"/> </volume>
  <volume name="LIGHT_TUBE"> <materialref ref="Teflon"/> <solidref ref="TubeSolid"/>
    <physvol name="tube_coat"> <volumeref ref="TUBE_COAT"/> </physvol>
  </volume>
  <volume name="ACTIVE"> <materialref ref="GXe"/> <solidref ref="ActiveTube"/> </volume>
  <volume name="GAS"> <materialref ref="GXe"/> <solidref ref="GasTube"/>
    <physvol name="active"> <volumeref ref="ACTIVE"/> </physvol>
    <physvol name="light_tube"> <volumeref ref="LIGHT_TUBE"/> </physvol>
    <physvol name="board"> <volumeref ref="BOARD"/> <position name="pb" unit="mm" x="0" y="0" z="-620"/> </physvol>
    <physvol name="pmt"> <volumeref ref="PMT"/> <position name="pp" unit="mm" x="0" y="0" z="630"/> </physvol>
  </volume>
  <volume name="WORLD"> <materialref ref="Teflon"/> <solidref ref="WorldBox"/>
    <physvol name="gas"> <volumeref ref="GAS"/> </physvol>
  </volume>
{structure}</structure>
<setup name="Default" version="1.0"> <world ref="WORLD"/> </setup>
</gdml>
"""


SENSOR_SOLIDS = """\
  <opticalsurface name="PHOTOCATHODE" model="unified" finish="polished" type="dielectric_metal" value="1">
    <property name="REFLECTIVITY" ref="REFL_ZERO"/> <property name="EFFICIENCY" ref="EFF_PMT"/>
  </opticalsurface>
  <opticalsurface name="SIPM_OPSURF" model="unified" finish="polished" type="dielectric_metal" value="1">
    <property name="REFLECTIVITY" ref="REFL_ZERO"/> <property name="EFFICIENCY" ref="EFF_SIPM"/>
  </opticalsurface>
  <opticalsurface name="TUBE_REFL" model="unified" finish="ground" type="dielectric_metal" value="0.01">
    <property name="REFLECTIVITY" ref="REFL_TEFLON"/> <property name="SPECULARLOBECONSTANT" ref="LOBE_ONE"/>
  </opticalsurface>
"""
SENSOR_SKINS = """\
  <skinsurface name="pmt_cathode_skin" surfaceproperty="PHOTOCATHODE">
    <volumeref ref="PMT_PHOTOCATHODE"/> </skinsurface>
  <skinsurface name="sipm_skin" surfaceproperty="SIPM_OPSURF"> <volumeref ref="SIPM_SENSE"/> </skinsurface>
  <skinsurface name="light_tube_skin" surfaceproperty="TUBE_REFL"> <volumeref ref="LIGHT_TUBE"/> </skinsurface>
"""
MASK_SOLIDS = """\
  <opticalsurface name="MASK_OPSURF" model="unified" finish="ground" type="dielectric_metal" value="1">
    <property name="REFLECTIVITY" ref="REFL_TEFLON"/> <property name="SPECULARLOBECONSTANT" ref="LOBE_ONE"/>
  </opticalsurface>
"""
MASK_SKINS = """\
  <skinsurface name="mask_skin" surfaceproperty="MASK_OPSURF"> <volumeref ref="MASK"/> </skinsurface>
"""
GLISUR_SOLIDS = """\
  <opticalsurface name="TPB_GLISUR" model="glisur" finish="ground" type="dielectric_dielectric" value="0.01"/>
"""
GLISUR_BORDERS = """\
  <bordersurface name="active_tube_coat" surfaceproperty="TPB_GLISUR">
    <physvolref ref="active"/> <physvolref ref="tube_coat"/> </bordersurface>
  <bordersurface name="tube_coat_active" surfaceproperty="TPB_GLISUR">
    <physvolref ref="tube_coat"/> <physvolref ref="active"/> </bordersurface>
  <bordersurface name="gas_mask_coat" surfaceproperty="TPB_GLISUR">
    <physvolref ref="gas"/> <physvolref ref="mask_coat"/> </bordersurface>
  <bordersurface name="mask_coat_gas" surfaceproperty="TPB_GLISUR">
    <physvolref ref="mask_coat"/> <physvolref ref="gas"/> </bordersurface>
"""
# the wls case: the TPB shifts the light (as NEXT's does), the sensors are blind to the unshifted light, and the
# tube's coating is 1 um -- 0.63 of float32's band at the toy's scale -- so only a navigator that resolves it sees
# anything. WLSABSLENGTH absorbs above 2.65 eV only, so a shifted photon is not absorbed again.
WLS_PATCH = (
    (
        '<box name="MaskCoatBox" x="200" y="200" z="0.004" lunit="mm"/>',
        '<box name="MaskCoatBox" x="200" y="200" z="0.001" lunit="mm"/>',
    ),
    (
        '<tube name="CoatSolid" rmin="500" rmax="500.003" z="1200" deltaphi="360" aunit="deg" lunit="mm"/>',
        '<tube name="CoatSolid" rmin="500" rmax="500.001" z="1200" deltaphi="360" aunit="deg" lunit="mm"/>',
    ),
    (
        '<position name="pmc" unit="mm" x="0" y="0" z="2.998"/>',
        '<position name="pmc" unit="mm" x="0" y="0" z="2.9995"/>',
    ),
    (
        '<matrix name="EFF_SIPM" coldim="2" values="1.0*eV 0.4 12.0*eV 0.4"/>',
        '<matrix name="EFF_SIPM" coldim="2" values="1.0*eV 0.4 2.5*eV 0.4 2.6*eV 0.0 12.0*eV 0.0"/>',
    ),
    (
        '<matrix name="EFF_PMT" coldim="2" values="1.0*eV 0.3 12.0*eV 0.3"/>',
        '<matrix name="EFF_PMT" coldim="2" values="1.0*eV 0.3 2.5*eV 0.3 2.6*eV 0.0 12.0*eV 0.0"/>\n'
        '  <matrix name="WLS_ABS" coldim="2" values="1.0*eV 1.0e6 2.65*eV 1.0e6 2.7*eV 0.0005 12.0*eV 0.0005"/>\n'
        '  <matrix name="WLS_COMP" coldim="2" values="1.0*eV 0.0 2.0*eV 1.0 2.3*eV 1.0 2.4*eV 0.0 12.0*eV 0.0"/>\n'
        '  <matrix name="WLS_TAU" coldim="1" values="2.0"/>',
    ),
    (
        '<material name="TPB" state="solid"> <property name="RINDEX" ref="RI_TPB"/>',
        '<material name="TPB" state="solid"> <property name="RINDEX" ref="RI_TPB"/>\n'
        '    <property name="WLSABSLENGTH" ref="WLS_ABS"/> <property name="WLSCOMPONENT" ref="WLS_COMP"/>\n'
        '    <property name="WLSTIMECONSTANT" ref="WLS_TAU"/>',
    ),
)
CASES = {
    "plain": ("", "", ()),
    "sigma1": (MASK_SOLIDS, MASK_SKINS, ()),
    "glisur": (GLISUR_SOLIDS, GLISUR_BORDERS, ()),
    "all": (MASK_SOLIDS + GLISUR_SOLIDS, MASK_SKINS + GLISUR_BORDERS, ()),
    "wls": (MASK_SOLIDS + GLISUR_SOLIDS, MASK_SKINS + GLISUR_BORDERS, WLS_PATCH),
}


def write(out: Path):
    """Write every case's GDML under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    for case, (solids, structure, patch) in CASES.items():
        text = GDML.format(solids=SENSOR_SOLIDS + solids, structure=SENSOR_SKINS + structure)
        for old_, new_ in patch:
            assert old_ in text, old_
            text = text.replace(old_, new_, 1)
        (out / f"next_toy_{case}.gdml").write_text(text)
        print(f"wrote {out / f'next_toy_{case}.gdml'}")
    (out / "sources.cfg").write_text(
        "# x y z N E_eV (mm)\n" + "".join(f"{x} {y} {z} {n} {e}\n" for x, y, z, n, e in SOURCES)
    )


def geant4_version(name: str) -> str:
    """Return the release of a G4Version string ("$Name: geant4-11-03-patch-00 [MT]$": "11.3.0")."""
    m = re.search(r"geant4-(\d+)-(\d+)(?:-patch-(\d+))?", name)
    if m is None:
        raise ValueError(f"not a Geant4 version string: {name!r}")
    return f"{int(m[1])}.{int(m[2])}.{int(m[3] or 0)}"


def reduce(out: Path, run: Path):
    """Add one case's counts (the g4ref run with prefix ``run``, or a directory ``run`` of its chunks
    ``chunk<k>_*``) to ``out/geant4.json``, and the hits' arrival times per group when the run wrote its hits."""
    case = run.name.split("_", 1)[1]
    parts = sorted(run.glob("chunk*_summary.txt")) if run.is_dir() else [run.parent / f"{run.name}_summary.txt"]
    counts, sipms, launched, times, version = {g: 0 for g in GROUPS}, {}, 0, {g: [] for g in GROUPS}, set()
    for part in parts:
        base = str(part)[: -len("_summary.txt")]
        summary = part.read_text()
        version.add(geant4_version(re.search(r"^geant4 (.*)$", summary, re.M)[1]))
        launched += sum(int(m[1]) for m in re.finditer(r"^source .* launched (\d+)$", summary, re.M))
        table = [line.split(",") for line in Path(base + "_sensors.csv").read_text().splitlines()[1:] if line]
        path_of = {int(r[0]): r[1] for r in table}
        lv_of = {int(r[0]): r[2] for r in table}
        totals = [line.split(",") for line in Path(base + "_totals.csv").read_text().splitlines()[1:] if line]
        for r in totals:  # src, sensor, n, ...
            i, n = int(r[1]), int(r[2])
            for g, lv in GROUPS.items():
                if lv_of[i] == lv:
                    counts[g] += n
            m = re.search(r"/sipm(\d)", path_of[i])
            if m:
                sipms[f"sipm{m[1]}"] = sipms.get(f"sipm{m[1]}", 0) + n
        hits = Path(base + "_hits.npy")
        if times is not None and hits.exists():
            h = np.load(hits)
            lv = np.array([lv_of.get(int(i), "") for i in range(max(lv_of) + 1)])[h["sensor"]]
            for g, name in GROUPS.items():
                times[g].append(h["t"][lv == name].astype(np.float64))
        else:
            times = None  # a part without hits: no times
    if len(version) != 1:
        raise SystemExit(f"{run}: parts of several Geant4 releases {sorted(version)}")
    rec = {
        "geant4": version.pop(),
        "launched": launched,
        "gdml_sha256": _sha(out / f"next_toy_{case}.gdml"),
        "source_sha256": _sha(Path(__file__).parents[2] / "src" / "lumen" / "compare" / "g4ref.cc"),
    }
    for k, c in sorted(counts.items()) + sorted(sipms.items()):
        rec[k] = c / launched
        rec[k + "_error"] = float(np.sqrt(c * (1 - c / launched))) / launched
        rec[k + "_counts"] = c
    if times is not None:
        rec |= _times({g: np.concatenate(t) for g, t in times.items()}, counts)
    path = out / "geant4.json"
    all_rec = json.loads(path.read_text()) if path.exists() else {}
    all_rec[case] = rec
    path.write_text(json.dumps(all_rec, indent=1, sort_keys=True) + "\n")
    print(f"{case}: " + ", ".join(f"{k} {rec[k]:.5g}" for k in sorted(counts)))
    for g in GROUPS if times is not None else ():
        print(
            f"  {g}: t {rec[g + '_t_mean']:.4f} +- {rec[g + '_t_error']:.4f} ns, sd {rec[g + '_t_sd']:.3f}, "
            f"late {rec[g + '_t_late']:.0f} of {rec[g + '_counts']}"
        )


def _times(t: dict, counts: dict) -> dict:
    """Return per group the hits' arrival times (ns): count, mean, its standard error and the spread (the mean time
    test's inputs, ``lumen.tools.stats.mean_time_test``), and the times split onto ``T_NODES`` nodes of ``T_DT`` ns
    (``lumen.tools.stats.node_split``, the KS test's histogram) with the weight beyond them."""
    from lumen.tools.stats import node_split

    rec = {"t_dt": T_DT, "t_nodes": T_NODES}
    for g, v in t.items():
        if len(v) != counts[g]:
            raise SystemExit(f"{g}: {len(v)} hits but {counts[g]} counted")
        h, late, early = node_split(v, T_DT, T_NODES)
        rec |= {f"{g}_t_mean": float(v.mean()), f"{g}_t_error": float(v.std(ddof=1) / np.sqrt(len(v))),
                f"{g}_t_sd": float(v.std(ddof=1)), f"{g}_t_hist": [round(float(x), 4) for x in h],
                f"{g}_t_late": late}  # fmt: skip
        assert early == 0.0, (g, early)
    return rec


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    what, out = sys.argv[1], Path(sys.argv[2])
    if what == "write":
        write(out)
    elif what == "reduce":
        reduce(out, Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)

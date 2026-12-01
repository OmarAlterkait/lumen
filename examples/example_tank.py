"""The tutorial detector: a 1 m water cube with 8 disc PMTs (examples/data/example_tank.gdml) and its recipe.

    from example_tank import detector
    det = detector()          # converted once into lumen's cache (or $LUMEN_EXAMPLES_OUT), then loaded

The recipe says what the GDML cannot: which volume lumen simulates (the detector volume), which volumes are sensors,
how a photon is counted there, and which sensor model turns the light into photoelectrons and waveforms.
"""
# ruff: noqa: T201, TID251, D103  (an example script: it prints, reads its output directory from the environment)
# fmt: off

import hashlib
import os
from pathlib import Path

import lumen
from lumen import _env
from lumen.format.sensorsets import SensorGroup

DATA = Path(__file__).resolve().parent / "data"
GDML = DATA / "example_tank.gdml"
# where the converted detector goes: $LUMEN_EXAMPLES_OUT, else "examples" under lumen's per-user cache root (as lumen's
# own conversions), never the directory it is run from
OUT = Path(os.environ.get("LUMEN_EXAMPLES_OUT") or _env.cache_dir() / "examples")

RECIPE = lumen.Recipe(
    name="example_tank",
    detector_volume="TankLV",                 # the water; light leaving it is absorbed
    groups=(
        SensorGroup(
            "pmt",
            rule="border_into",               # counted across the CathodeSurface border into each PMT volume
            lv="PMT",                         # the logical volume of the 8 PMTs; one sensor per placement
            values=str(DATA / "toy_pmt.json"),            # the PMT values: QE, timing, charge, pulse
            readout={"gate": (-10.0, 60.0)},  # ns after emission
        ),
    ),
)


def detector(calibration="nominal"):
    """Return the loaded tutorial detector, converting it on first use (keyed by the GDML's content)."""
    digest = hashlib.sha256(GDML.read_bytes()).hexdigest()[:12]
    path = OUT / f"example_tank-{digest}.lumen"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        lumen.convert(GDML, path, recipe=RECIPE)
    return lumen.load(path, calibration=calibration)


def sensor_positions(det):
    """Return each sensor's centre (S, 3) in m, in the order of ``Light.arrivals`` (``Detector.sensor_table``)."""
    return det.sensor_table().position

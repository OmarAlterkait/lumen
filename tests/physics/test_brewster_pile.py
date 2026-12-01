"""Polarisation carried end to end: a pile of plates at Brewster's angle, on a GPU.

Five parallel glass plates (n 1.5, 2 mm, 5 mm apart along their normal) in vacuum are tilted so that a pencil beam
meets each of their ten faces at Brewster's angle; a slab behind them counts the transmitted light. At every face
R_p = 0 and every plane of incidence is the same, so unpolarised light carried through (incoherent sums over the
reflections between the faces) is transmitted with T = (1 + (1 - R_s) / (1 + 9 R_s)) / 2 = 0.68274, R_s =
((n^2 - 1) / (n^2 + 1))^2. Light whose state were forgotten after each face would be transmitted with
(1 - R) / (1 + 9 R), R = R_s / 2: 0.55595. lumen's transmitted fraction (error from its photons' moments) against
the first within the suites' threshold, against the second far outside it. Geant4 10.7.4 (g4ref, 16e6 photons)
gives 0.682836 +- 0.000116 on the same toy.
"""

import math

import numpy as np
import pytest

import lumen
from lumen import sources
from lumen.compare import photons
from lumen.format.sensorsets import SensorGroup
from lumen.recipe import Recipe
from lumen.tools.stats import z_limit
from lumen.units import HC

N_GLASS, PLATES, THICK, PITCH = 1.5, 5, 2.0, 5.0  # index, plates, thickness and pitch along the normal (mm)
N = 1 << 19  # T's error 6.4e-4 (0.09 %): 0.3 % resolved at the threshold, 0.556 some 200 errors away
E_EV = 2.95


def exact():
    """Return (T carried, T with the state dropped at each face)."""
    rs = ((N_GLASS**2 - 1) / (N_GLASS**2 + 1)) ** 2
    stack = lambda r: (1 - r) / (1 + (2 * PLATES - 1) * r)  # noqa: E731  equal incoherent faces
    return 0.5 * (1 + stack(rs)), stack(rs / 2)


def pile_gdml() -> str:
    th = math.degrees(math.atan(N_GLASS))
    dx = PITCH / math.cos(math.radians(th))  # the plates' centres on the beam axis
    pv = "".join(f'   <physvol name="pP{k}"><volumeref ref="volP"/>\n    <position name="pP{k}p" '
                 f'x="{(k - PLATES // 2) * dx:.6f}" y="0" z="0" unit="mm"/>\n'
                 f'    <rotation name="pP{k}r" z="{th:.9f}" unit="deg"/></physvol>\n'
                 for k in range(PLATES))  # fmt: skip
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<gdml>
 <define><matrix name="RIX1" coldim="2" values="1.5*eV 1.0 4.0*eV 1.0"/>
  <matrix name="RIXG" coldim="2" values="1.5*eV {N_GLASS} 4.0*eV {N_GLASS}"/></define>
 <materials>
  <element name="H" formula="H" Z="1"><atom value="1.008"/></element>
  <material name="Vac"><D value="1e-6" unit="g/cm3"/><fraction n="1" ref="H"/>
   <property name="RINDEX" ref="RIX1"/></material>
  <material name="Gls"><D value="2.2" unit="g/cm3"/><fraction n="1" ref="H"/>
   <property name="RINDEX" ref="RIXG"/></material>
 </materials>
 <solids>
  <box name="sWorld" x="4000" y="4000" z="4000" lunit="mm"/>
  <box name="sP" x="{THICK}" y="1000" z="1000" lunit="mm"/>
  <box name="sS" x="100" y="1000" z="1000" lunit="mm"/>
 </solids>
 <structure>
  <volume name="volP"><materialref ref="Gls"/><solidref ref="sP"/></volume>
  <volume name="volS"><materialref ref="Vac"/><solidref ref="sS"/></volume>
  <volume name="volWorld"><materialref ref="Vac"/><solidref ref="sWorld"/>
{pv}   <physvol name="pS"><volumeref ref="volS"/><position name="pSp" x="800" y="0" z="0" unit="mm"/></physvol>
  </volume>
 </structure>
 <setup name="Default" version="1.0"><world ref="volWorld"/></setup>
</gdml>
"""


@pytest.fixture(scope="module")
def pile(tmp_path_factory):
    d = tmp_path_factory.mktemp("pile")
    (d / "pile.gdml").write_text(pile_gdml())
    group = SensorGroup("slab", rule="any_entry", lv="volS", settings={"entry_efficiency": 1.0})
    recipe = Recipe("pile", "volWorld", groups=(group,))
    return lumen.load(lumen.convert(d / "pile.gdml", d / "pile.lumen", recipe=recipe))


def test_a_brewster_pile_transmits_unpolarised_light_with_its_state_carried(pile):
    diag = photons.Detected(1, (-np.inf, np.inf))
    src = sources.Point(np.array([-0.8, 0.0, 0.0]), n_photons=float(N), lam=HC / E_EV, direction=(1.0, 0.0, 0.0))
    c = photons.detected(lumen.simulate(pile, src, samples=N, seed=11, diagnostics=(diag,)), diag)
    t, err = float(c["total"][0]) / N, math.sqrt(float(c["total_var"][0])) / N
    carried, dropped = exact()
    print(f"T {t:.6f} +- {err:.6f}; carried {carried:.6f} (z {(t - carried) / err:+.2f}); dropped {dropped:.6f}")
    assert abs(t - carried) / err < z_limit(1), (t, err, carried)
    assert abs(t - dropped) / err > z_limit(1), (t, err, dropped)

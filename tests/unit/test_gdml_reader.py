"""The GDML reader (lumen.gdml.reader): the expression evaluator, lengths in metres, fail-closed reading, and the
exporter defects Geant4 refuses (denormal numbers, identical re-definitions, matrices not a multiple of coldim,
non-finite matrix values): each repaired with a warning (tests/unit/test_gdml_repairs.py has one toy per
case and Geant4's verdicts); a conflicting re-definition is an error."""

import math

import pytest

from lumen.gdml import reader, units

HEAD = (
    '<?xml version="1.0"?>\n<gdml xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    'xsi:noNamespaceSchemaLocation="gdml.xsd">\n'
)
WORLD = """ <solids>
  <box name="wbox" x="1000" y="1000" z="1000" lunit="mm"/>
  {solids}
 </solids>
 <structure>
  {volumes}
  <volume name="World"><materialref ref="Air"/><solidref ref="wbox"/>{physvols}</volume>
 </structure>
 <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"""


def _gdml(tmp_path, define="", solids="", volumes="", physvols="", name="t.gdml"):
    p = tmp_path / name
    p.write_text(
        HEAD + f" <define>\n{define}\n </define>\n" + WORLD.format(solids=solids, volumes=volumes, physvols=physvols)
    )
    return str(p)


def test_evaluator_units_constants_matrices_functions():
    ev = reader.Evaluator()
    ev.define("b", "2*a")  # defined before a: resolved lazily
    ev.define("a", "3")
    ev.define("q", "1.5", 10.0)  # a quantity of 1.5 cm: the unit as its value (the reader looks the name up)
    ev.matrices["m"] = (2, [1.0, 2.0, 3.0, 4.0])
    assert ev.eval("b + 1") == 7.0
    assert ev.eval("q") == 15.0  # mm
    assert ev.eval("2*eV") == pytest.approx(2e-6)  # MeV
    assert ev.eval("m[2,1] + m[3]") == 6.0  # 1-based, row-major
    assert ev.eval("sqrt(16)^2 - pi") == pytest.approx(16 - math.pi)
    assert ev.eval("30*deg") == pytest.approx(math.pi / 6)
    assert ev.eval("parsec") == 3.0856775807e19  # CLHEP's SystemOfUnits.h: 3.0856775807e+16 m
    for bad in ("nosuch + 1", "1 +", "foo(2)", "m[9]"):
        with pytest.raises(reader.GDMLError):
            ev.eval(bad)


def test_reads_a_small_file(tmp_path):
    p = _gdml(
        tmp_path,
        define='<constant name="L" value="200"/><position name="p1" x="L/2" unit="mm"/>',
        solids='<box name="b" x="L" y="L" z="L" lunit="mm"/>',
        volumes='<volume name="V"><materialref ref="Water"/><solidref ref="b"/></volume>',
        physvols='<physvol name="pv"><volumeref ref="V"/><positionref ref="p1"/></physvol>',
    )
    G = reader.read(p)
    assert G.world == "World" and G.solids["b"].params["x"] == 0.2  # metres
    pl = G.volumes["World"].placements[0]
    assert pl.name == "pv" and pl.transform.position == (0.1, 0.0, 0.0) and pl.child == "V"
    assert G.report == []


def test_an_expression_names_what_geant4_s_evaluator_defines_in_10_7_4_or_11_2():
    """A name is read when Geant4's GDML evaluator (CLHEP's setStdMath and setSystemOfUnits) defines it in 10.7.4 or
    in 11.2 (um, nm, pc, parsec, year, millielectronvolt are 11.2's), at CLHEP's value; one neither defines is refused
    as both Geant4s refuse it. lumen read PhysicalConstants.h's names and others no evaluator has, and refused
    10.7.4's electrical, radiation and optical units."""
    ev = reader.Evaluator()
    assert ev.eval("2*um") == 2e-3 and ev.eval("nm") == 1e-6 and ev.eval("pc") == ev.eval("parsec") == 3.0856775807e19
    assert ev.eval("year") == 365 * 24 * 3600 * 1e9 and ev.eval("micron") == ev.eval("um")
    assert ev.eval("volt") == units.UNIT_TABLE["volt"][1] and ev.eval("kV") == 1e3 * ev.eval("volt")
    assert ev.eval("tesla") == units.UNIT_TABLE["tesla"][1] and ev.eval("ohm") > 0 and ev.eval("lux") > 0
    for bad in ("hbarc", "c_light", "twopi", "perCent", "inch", "l", "meV"):
        with pytest.raises(reader.GDMLError, match="unknown identifier"):
            ev.eval(f"1*{bad}")


def test_a_unit_attribute_is_a_name_of_geant4_s_units_table_of_the_element_s_category(tmp_path):
    """Geant4 looks a unit attribute up by exact name (G4UnitDefinition::GetValueOf) and checks its category on solids'
    lunit/aunit, <define> positions and rotations, and a material's atom, D, P, T and MEE. lumen evaluated it as an
    expression: lunit="cm2" read 1 as 1 cm2 = 100 mm2 -> 0.1 m, lunit="deg" 1.7e-5 m, D unit="g" 999.99 g/cm3."""

    def box(lunit, aunit="rad", extra=""):
        return _gdml(tmp_path, define=extra, solids=f'<box name="b" x="1" y="1" z="1" lunit="{lunit}"/>'
                     f'<tube name="t" rmax="1" z="1" deltaphi="1" aunit="{aunit}" lunit="m"/>')  # fmt: skip

    for bad, why in (
        ("cm2", "a unit of surface, not of length"),
        ("deg", "a unit of angle, not of length"),
        ("2*mm", "not a name in Geant4's units table"),
        ("inch", "not a name"),
        (" mm", "not a name"),
    ):
        with pytest.raises(reader.GDMLError, match=why):
            reader.read(box(bad))
    assert reader.read(box("Ang")).solids["b"].params["x"] == pytest.approx(1e-10, rel=1e-15)
    assert reader.read(box("fm")).solids["b"].params["x"] == pytest.approx(1e-15, rel=1e-15)
    with pytest.raises(reader.GDMLError, match="a unit of length, not of angle"):
        reader.read(box("m", aunit="mm"))
    with pytest.raises(reader.GDMLError, match="not of length"):
        reader.read(box("m", extra='<position name="p" x="1" unit="deg"/>'))
    with pytest.raises(reader.GDMLError, match="not a name"):
        reader.read(box("m", extra='<quantity name="q" value="1" unit="2*cm"/>'))
    reader.read(box("m", extra='<quantity name="q" value="1" unit="W"/>'))  # a quantity's unit: any category

    def material(d_unit):
        mats = (f'</define>\n <materials><material name="M"><D value="1000" unit="{d_unit}"/><fraction n="1" '
                'ref="O"/></material></materials>\n <define>')  # fmt: skip
        return reader.read(_gdml(tmp_path, define=mats, solids='<box name="b" x="1" y="1" z="1"/>'))

    with pytest.raises(reader.GDMLError, match="a unit of mass, not of volumic mass"):
        material("g")
    assert material("kg/m3").materials["M"].density_g_cm3 == pytest.approx(1.0, rel=1e-15)


def test_lengths_convert_exactly_to_metres(tmp_path):
    """a plain literal in a decimal unit is scaled exactly (rounded once); an expression as Geant4 evaluates it"""
    p = _gdml(
        tmp_path,
        define='<constant name="L" value="0.1"/>',
        solids='<box name="b" x="12.5" y="3" z="L*3" lunit="cm"/>',
        volumes='<volume name="V"><materialref ref="Water"/><solidref ref="b"/></volume>',
        physvols='<physvol><volumeref ref="V"/><position name="q" x="0.3" unit="m"/>'
        '<rotation name="r" z="90" unit="deg"/></physvol>',
    )
    G = reader.read(p)
    b = G.solids["b"].params
    assert b["x"] == 0.125 and b["y"] == 0.03 and b["z"] == 0.1 * 3 * 10.0 / 1000.0
    pl = G.volumes["World"].placements[0]
    assert pl.name == "V_PV" and pl.transform.position == (0.3, 0.0, 0.0)  # Geant4's name of an unnamed physvol
    assert pl.transform.rotation == (0.0, 0.0, 90 * math.pi / 180.0)


@pytest.mark.parametrize(
    "what,kw",
    [
        (
            "unknown constant",
            dict(
                solids='<box name="b" x="NOPE" y="1" z="1"/>',
                volumes='<volume name="V"><materialref ref="W"/><solidref ref="b"/></volume>',
            ),
        ),
        (
            "missing positionref",
            dict(
                solids='<box name="b" x="1" y="1" z="1"/>',
                volumes='<volume name="V"><materialref ref="W"/><solidref ref="b"/></volume>',
                physvols='<physvol><volumeref ref="V"/><positionref ref="nope"/></physvol>',
            ),
        ),
        ("loop", dict(define='<loop for="i" from="1" to="3" step="1"/>')),
        (
            "replicavol",
            dict(
                solids='<box name="b" x="1" y="1" z="1"/>',
                volumes='<volume name="V"><materialref ref="W"/><solidref ref="b"/></volume>',
                physvols='<replicavol number="3"><volumeref ref="V"/></replicavol>',
            ),
        ),
        ("physvol file", dict(physvols='<physvol><file name="other.gdml"/></physvol>')),
        ("volume placed before it is defined", dict(physvols='<physvol><volumeref ref="Later"/></physvol>')),
        ("boolean of a missing solid", dict(solids='<union name="u"><first ref="wbox"/><second ref="nope"/></union>')),
    ],
)
def test_fails_closed(tmp_path, what, kw):
    with pytest.raises(reader.GDMLError):
        reader.read(_gdml(tmp_path, **kw))


DEFECTS = """<matrix name="den" coldim="2" values="1.5e-06 2.2305392e-316 3e-06 0.25"/>
<matrix name="dup" coldim="2" values="1e-06 1 2e-06 2"/>
<matrix name="dup" coldim="2" values="1e-06 1 2e-06 2"/>
<matrix name="odd" coldim="2" values="1e-06 1 2e-06 2 3e-06"/>
<matrix name="gv" coldim="2" values="1e-06 inf 2e-06 299.8"/>"""


@pytest.mark.parametrize("lines,kind", [((0,), "denormal"), ((1, 2), "identical_redefinition"), ((3,), "matrix_tail"),
                                        ((4,), "non_finite")])  # fmt: skip
def test_what_geant4_refuses_is_refused_with_its_repair_named(tmp_path, lines, kind):
    define = "\n".join(DEFECTS.splitlines()[i] for i in lines)
    with pytest.raises(reader.GDMLError, match=f"the repair {kind!r}"):
        reader.read(_gdml(tmp_path, define=define))


@pytest.mark.parametrize("x", ["1/0", "exp(1000)", "10^400", "sin(1, 2)", "log(-1)", "+" * 5000 + "1"])
def test_an_arithmetic_error_is_a_gdml_error_naming_the_attribute(tmp_path, x):
    """1/0, an overflow, a wrong argument count, a domain error and a too-deep expression were Python's own errors,
    naming neither the solid nor the attribute."""
    with pytest.raises(reader.GDMLError, match="box 'b' attribute x: .* does not evaluate"):
        reader.read(_gdml(tmp_path, solids=f'<box name="b" x="{x}" y="1" z="1"/>'))


def test_a_chain_of_defines_deeper_than_the_recursion_limit_is_a_gdml_error(tmp_path):
    chain = "".join(f'<constant name="c{i}" value="c{i - 1} + 1"/>' for i in range(1, 3000))
    with pytest.raises(reader.GDMLError, match="does not evaluate: maximum recursion depth"):
        reader.read(_gdml(tmp_path, define='<constant name="c0" value="0"/>' + chain,
                          solids='<box name="b" x="c2999" y="1" z="1"/>'))  # fmt: skip


def test_an_unused_matrix_that_does_not_evaluate_is_refused(tmp_path):
    with pytest.raises(reader.GDMLError, match="'broken'"):  # unused: Geant4 evaluates every matrix it reads
        reader.read(_gdml(tmp_path, define='<matrix name="broken" coldim="1" values="NOPE"/>'))


def test_an_integer_with_a_fractional_part_is_refused_as_geant4_does(tmp_path):
    """G4GDMLEvaluator::EvaluateInteger (a FatalException, Geant4 10.7.4 G4GDMLEvaluator.cc:260-279) reads coldim,
    a composite's n and an isotope's Z and N: coldim 2.4 was read as 2 columns before."""
    with pytest.raises(reader.GDMLError, match="expected to have an integer value"):
        reader.read(_gdml(tmp_path, define='<matrix name="m" coldim="2.4" values="1 2 3 4"/>'))
    reader.read(_gdml(tmp_path, define='<matrix name="m" coldim="4/2" values="1 2 3 4"/>'))  # an integer value


def test_conflicting_redefinition_is_an_error(tmp_path):
    bad = '<matrix name="dup" coldim="1" values="1"/>\n<matrix name="dup" coldim="1" values="2"/>'
    with pytest.raises(reader.GDMLError, match="conflicting"):
        reader.read(_gdml(tmp_path, define=bad))
    with pytest.raises(reader.GDMLError, match="conflicting"):
        reader.read(_gdml(tmp_path, define='<constant name="c" value="1"/><constant name="c" value="2"/>'))


def test_g4_strip():
    assert reader.g4_strip("WCBarrel0x564f8ce03230") == "WCBarrel"
    assert reader.g4_strip("plain") == "plain"

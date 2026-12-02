"""Units in GDML: CLHEP's table (Geant4's internal units mm, ns, MeV, rad) and the exact conversion to lumen's units.

``UNITS`` maps every name a GDML expression may use to its value in Geant4's internal units: the names Geant4's GDML
evaluator defines in 10.7.4 or in 11.2 (11.2's are a superset: 10.7.4's and um, nm, parsec, pc, minute, hour, day,
year, millielectronvolt), so a file valid in either reads the same. A name's value is CLHEP's (SystemOfUnits.h:
``_CLHEP``, else Geant4's units table) where it gives the name, else the 11.2 evaluator's own arithmetic
(``_evaluator_units``). ``UNIT_TABLE`` is Geant4's units table, the names a ``unit``, ``lunit`` or ``aunit`` attribute
may hold (an exact name, not an expression), each with its category.
``LENGTH_M`` and ``ENERGY_EV`` (``lumen.units``, shared with the YAML reader) give the units that are exact decimal
multiples of a metre and an electronvolt: a plain literal in one of them converts by exact decimal arithmetic
(``exact("12.5", LENGTH_M["mm"])`` is exactly 0.0125, rounded once), and anything else is evaluated with CLHEP's unit
values and converted by one multiplication (Geant4's own evaluator reads some unit expressions a few 1e-7 off:
``lumen.gdml.reader``).

``shift`` is the exporter's side of the same rule: the shortest repr of a double with its decimal point moved, exactly
(``shift("0.0125", 3)`` is "12.5"), so that the importer's exact scaling reads the same double back.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal

from lumen.units import E_CHARGE_C, NUMBER

_EV = 1.0e-6
_JOULE = _EV / E_CHARGE_C
_S = 1.0e9
_M = 1000.0
_KG = _JOULE * _S * _S / (_M * _M)
_G = 1.0e-3 * _KG
_CM = 10.0
_PASCAL = _JOULE / (_M**3)
# CLHEP's definitions (SystemOfUnits.h, PhysicalConstants.h), in the same arithmetic
_PARSEC = 3.0856775807e16 * _M

_CLHEP = {
    "mm": 1.0, "millimeter": 1.0, "cm": 10.0, "centimeter": 10.0, "m": 1000.0,
    "meter": 1000.0, "km": 1.0e6, "kilometer": 1.0e6, "um": 1.0e-3,
    "micrometer": 1.0e-3, "nm": 1.0e-6, "nanometer": 1.0e-6,
    "angstrom": 1.0e-7, "fermi": 1.0e-12, "pc": _PARSEC, "parsec": _PARSEC,
    "mm2": 1.0, "cm2": 100.0, "m2": 1.0e6, "mm3": 1.0, "cm3": 1000.0,
    "m3": 1.0e9, "L": 1.0e6, "liter": 1.0e6,
    "cL": 1.0e4, "mL": 1.0e3,
    "rad": 1.0, "radian": 1.0, "mrad": 1.0e-3, "milliradian": 1.0e-3,
    "deg": math.pi / 180.0, "degree": math.pi / 180.0, "sr": 1.0,
    "steradian": 1.0,
    "eV": _EV, "electronvolt": _EV, "keV": 1.0e-3, "kiloelectronvolt": 1e-3,
    "MeV": 1.0, "megaelectronvolt": 1.0, "GeV": 1.0e3, "gigaelectronvolt": 1e3,
    "TeV": 1.0e6, "PeV": 1.0e9, "joule": _JOULE, "J": _JOULE,
    "s": _S, "second": _S, "ms": 1.0e6, "millisecond": 1.0e6, "us": 1.0e3,
    "microsecond": 1.0e3, "ns": 1.0, "nanosecond": 1.0, "ps": 1.0e-3,
    "picosecond": 1.0e-3, "Hz": 1.0 / _S, "hertz": 1.0 / _S,
    "kg": _KG, "kilogram": _KG, "g": _G, "gram": _G, "mg": 1.0e-3 * _G,
    "milligram": 1.0e-3 * _G,
    "mole": 1.0, "mol": 1.0, "kelvin": 1.0, "K": 1.0,
    "pascal": _PASCAL, "Pa": _PASCAL, "bar": 1.0e5 * _PASCAL,
    "atmosphere": 101325.0 * _PASCAL, "atm": 101325.0 * _PASCAL,
    "candela": 1.0, "cd": 1.0,
    "pi": math.pi, "e": math.e, "gamma": 0.577215664901532861,
}  # fmt: skip
_STD_MATH = ("pi", "e", "gamma", "radian", "rad", "degree", "deg")  # CLHEP's Evaluator::setStdMath variables


def _evaluator_units(meter, kilogram, second, ampere, kelvin, mole, candela) -> dict:  # noqa: PLR0913, PLR0915 -- its signature and body are CLHEP's
    """Return the names Geant4 11.2's GDML evaluator defines, with their values.

    A line for line transcription of CLHEP's ``Evaluator::setSystemOfUnits`` (setSystemOfUnits.cc: the same arithmetic
    in the same order), given the base units in Geant4's internal ones as ``G4GDMLEvaluator`` does. 11.2's names are
    10.7.4's and um, nm, parsec, pc, minute, hour, day, year and millielectronvolt; its e_SI is CLHEP's (10.7.4's
    evaluator has the older 1.60217733e-19).
    """
    v = {}
    kilo_ = 1.0e03
    mega_ = 1.0e06
    giga_ = 1.0e09
    tera_ = 1.0e12
    peta_ = 1.0e15
    deci_ = 1.0e-01
    centi_ = 1.0e-02
    milli_ = 1.0e-03
    micro_ = 1.0e-06
    nano_ = 1.0e-09
    pico_ = 1.0e-12
    m = meter
    v["meter"] = m
    v["metre"] = m
    v["m"] = m
    kg = kilogram
    v["kilogram"] = kg
    v["kg"] = kg
    s = second
    v["second"] = s
    v["s"] = s
    A = ampere
    v["ampere"] = A
    v["amp"] = A
    v["A"] = A
    K = kelvin
    v["kelvin"] = K
    v["K"] = K
    mol = mole
    v["mole"] = mol
    v["mol"] = mol
    cd = candela
    v["candela"] = cd
    v["cd"] = cd
    rad = 1.0
    v["radian"] = rad
    v["rad"] = rad
    v["milliradian"] = milli_ * rad
    v["mrad"] = milli_ * rad
    pi = 3.14159265358979323846
    deg = rad * pi / 180.0
    v["degree"] = deg
    v["deg"] = deg
    sr = 1.0
    v["steradian"] = sr
    v["sr"] = sr
    Hz = 1.0 / s
    v["hertz"] = Hz
    v["Hz"] = Hz
    N = m * kg / (s * s)
    v["newton"] = N
    v["N"] = N
    Pa = N / (m * m)
    v["pascal"] = Pa
    v["Pa"] = Pa
    atm = 101325.0 * Pa
    v["atmosphere"] = atm
    v["atm"] = atm
    bar = 100000 * Pa
    v["bar"] = bar
    J = N * m
    v["joule"] = J
    v["J"] = J
    W = J / s
    v["watt"] = W
    v["W"] = W
    C = A * s
    v["coulomb"] = C
    v["C"] = C
    V = J / C
    v["volt"] = V
    v["V"] = V
    ohm = V / A
    v["ohm"] = ohm
    S = 1.0 / ohm
    v["siemens"] = S
    v["S"] = S
    F = C / V
    v["farad"] = F
    v["F"] = F
    T = V * s / (m * m)
    v["tesla"] = T
    v["T"] = T
    Gs = 1.0e-4 * T
    v["gauss"] = Gs
    v["Gs"] = Gs
    Wb = V * s
    v["weber"] = Wb
    v["Wb"] = Wb
    H = Wb / A
    v["henry"] = H
    v["H"] = H
    lm = cd * sr
    v["lumen"] = lm
    v["lm"] = lm
    lx = lm / (m * m)
    v["lux"] = lx
    v["lx"] = lx
    Bq = 1.0 / s
    v["becquerel"] = Bq
    v["Bq"] = Bq
    v["kilobecquerel"] = kilo_ * Bq
    v["kBq"] = kilo_ * Bq
    v["megabecquerel"] = mega_ * Bq
    v["MBq"] = mega_ * Bq
    v["gigabecquerel"] = giga_ * Bq
    v["GBq"] = giga_ * Bq
    v["curie"] = 3.7e10 * Bq
    v["Ci"] = 3.7e10 * Bq
    v["millicurie"] = milli_ * 3.7e10 * Bq
    v["mCi"] = milli_ * 3.7e10 * Bq
    v["microcurie"] = micro_ * 3.7e10 * Bq
    v["uCi"] = micro_ * 3.7e10 * Bq
    Gy = J / kg
    v["gray"] = Gy
    v["Gy"] = Gy
    v["kilogray"] = kilo_ * Gy
    v["milligray"] = milli_ * Gy
    v["microgray"] = micro_ * Gy
    Sv = J / kg
    v["sievert"] = Sv
    v["Sv"] = Sv
    mm = milli_ * m
    v["millimeter"] = mm
    v["mm"] = mm
    cm = centi_ * m
    v["centimeter"] = cm
    v["cm"] = cm
    v["decimeter"] = deci_ * m
    km = kilo_ * m
    v["kilometer"] = km
    v["km"] = km
    v["micrometer"] = micro_ * m
    v["micron"] = micro_ * m
    v["um"] = micro_ * m
    v["nanometer"] = nano_ * m
    v["nm"] = nano_ * m
    parsec = 3.0856775807e16 * m
    v["parsec"] = parsec
    v["pc"] = parsec
    v["angstrom"] = 1.0e-10 * m
    v["fermi"] = 1.0e-15 * m
    v["m2"] = m * m
    v["mm2"] = mm * mm
    v["cm2"] = cm * cm
    v["km2"] = km * km
    barn = 1.0e-28 * m * m
    v["barn"] = barn
    v["millibarn"] = milli_ * barn
    v["mbarn"] = milli_ * barn
    v["microbarn"] = micro_ * barn
    v["nanobarn"] = nano_ * barn
    v["picobarn"] = pico_ * barn
    v["m3"] = m * m * m
    v["mm3"] = mm * mm * mm
    v["cm3"] = cm * cm * cm
    v["cc"] = cm * cm * cm
    v["km3"] = km * km * km
    L = 1.0e-3 * m * m * m
    v["liter"] = L
    v["litre"] = L
    v["L"] = L
    v["centiliter"] = centi_ * L
    v["cL"] = centi_ * L
    v["milliliter"] = milli_ * L
    v["mL"] = milli_ * L
    dpt = 1.0 / m
    v["diopter"] = dpt
    v["dioptre"] = dpt
    v["dpt"] = dpt
    g = 0.001 * kg
    v["gram"] = g
    v["g"] = g
    v["milligram"] = milli_ * g
    v["mg"] = milli_ * g
    v["millisecond"] = milli_ * s
    v["ms"] = milli_ * s
    v["microsecond"] = micro_ * s
    v["us"] = micro_ * s
    v["nanosecond"] = nano_ * s
    v["ns"] = nano_ * s
    v["picosecond"] = pico_ * s
    v["ps"] = pico_ * s
    minute = 60 * s
    v["minute"] = minute
    hour = 60 * minute
    v["hour"] = hour
    day = 24 * hour
    v["day"] = day
    year = 365 * day
    v["year"] = year
    v["milliampere"] = milli_ * A
    v["mA"] = milli_ * A
    v["microampere"] = micro_ * A
    v["nanoampere"] = nano_ * A
    v["kilohertz"] = kilo_ * Hz
    v["kHz"] = kilo_ * Hz
    v["megahertz"] = mega_ * Hz
    v["MHz"] = mega_ * Hz
    v["kilonewton"] = kilo_ * N
    v["kN"] = kilo_ * N
    v["kilobar"] = kilo_ * bar
    v["kbar"] = kilo_ * bar
    v["millibar"] = milli_ * bar
    v["mbar"] = milli_ * bar
    v["kilojoule"] = kilo_ * J
    v["kJ"] = kilo_ * J
    v["megajoule"] = mega_ * J
    v["MJ"] = mega_ * J
    v["gigajoule"] = giga_ * J
    v["GJ"] = giga_ * J
    e_SI = 1.602176634e-19
    ePlus = e_SI * C
    eV = ePlus * V
    v["electronvolt"] = eV
    v["eV"] = eV
    v["millielectronvolt"] = milli_ * eV
    v["kiloelectronvolt"] = kilo_ * eV
    v["keV"] = kilo_ * eV
    v["megaelectronvolt"] = mega_ * eV
    v["MeV"] = mega_ * eV
    v["gigaelectronvolt"] = giga_ * eV
    v["GeV"] = giga_ * eV
    v["teraelectronvolt"] = tera_ * eV
    v["TeV"] = tera_ * eV
    v["petaelectronvolt"] = peta_ * eV
    v["PeV"] = peta_ * eV
    v["kilowatt"] = kilo_ * W
    v["kW"] = kilo_ * W
    v["megawatt"] = mega_ * W
    v["MW"] = mega_ * W
    v["gigawatt"] = giga_ * W
    v["GW"] = giga_ * W
    v["kilovolt"] = kilo_ * V
    v["kV"] = kilo_ * V
    v["megavolt"] = mega_ * V
    v["MV"] = mega_ * V
    v["millifarad"] = milli_ * F
    v["mF"] = milli_ * F
    v["microfarad"] = micro_ * F
    v["uF"] = micro_ * F
    v["nanofarad"] = nano_ * F
    v["nF"] = nano_ * F
    v["picofarad"] = pico_ * F
    v["pF"] = pico_ * F
    v["kilogauss"] = kilo_ * Gs
    v["kGs"] = kilo_ * Gs
    return v


# Geant4 10.7.4's units table (G4UnitsTable.cc, G4UnitDefinition::BuildUnitsTable): (name, symbol, category, value),
# values from CLHEP's SystemOfUnits.h. A unit attribute is a name or symbol of it, looked up exactly
# (G4UnitDefinition::GetValueOf: any other is a FatalException, InvalidUnit)
_VOLT, _TESLA, _BECQUEREL = 1.0e-6, 1.0e-6 * _S / (_M * _M), 1.0 / _S
_G4_UNITS = (
    ("parsec", "pc", "Length", _PARSEC), ("kilometer", "km", "Length", 1.0e6), ("meter", "m", "Length", _M),
    ("centimeter", "cm", "Length", _CM), ("millimeter", "mm", "Length", 1.0), ("micrometer", "um", "Length", 1.0e-3),
    ("nanometer", "nm", "Length", 1.0e-6), ("angstrom", "Ang", "Length", 1.0e-7), ("fermi", "fm", "Length", 1.0e-12),
    ("kilometer2", "km2", "Surface", 1.0e12), ("meter2", "m2", "Surface", 1.0e6),
    ("centimeter2", "cm2", "Surface", 100.0), ("millimeter2", "mm2", "Surface", 1.0),
    ("barn", "barn", "Surface", 1.0e-22), ("millibarn", "mbarn", "Surface", 1.0e-25),
    ("microbarn", "mubarn", "Surface", 1.0e-28), ("nanobarn", "nbarn", "Surface", 1.0e-31),
    ("picobarn", "pbarn", "Surface", 1.0e-34),
    ("kilometer3", "km3", "Volume", 1.0e18), ("meter3", "m3", "Volume", 1.0e9),
    ("centimeter3", "cm3", "Volume", 1000.0), ("millimeter3", "mm3", "Volume", 1.0),
    ("liter", "L", "Volume", 1.0e6), ("dL", "dL", "Volume", 1.0e5), ("cL", "cL", "Volume", 1.0e4),
    ("mL", "mL", "Volume", 1.0e3),
    ("radian", "rad", "Angle", 1.0), ("milliradian", "mrad", "Angle", 1.0e-3),
    ("degree", "deg", "Angle", math.pi / 180.0),
    ("steradian", "sr", "Solid angle", 1.0), ("millisteradian", "msr", "Solid angle", 1.0e-3),
    ("second", "s", "Time", _S), ("millisecond", "ms", "Time", 1.0e6), ("microsecond", "us", "Time", 1.0e3),
    ("nanosecond", "ns", "Time", 1.0), ("picosecond", "ps", "Time", 1.0e-3),
    ("hertz", "Hz", "Frequency", 1.0 / _S), ("kilohertz", "kHz", "Frequency", 1.0e3 / _S),
    ("megahertz", "MHz", "Frequency", 1.0e6 / _S),
    ("eplus", "e+", "Electric charge", 1.0), ("coulomb", "C", "Electric charge", 1.0 / E_CHARGE_C),
    ("electronvolt", "eV", "Energy", _EV), ("kiloelectronvolt", "keV", "Energy", 1.0e-3),
    ("megaelectronvolt", "MeV", "Energy", 1.0), ("gigaelectronvolt", "GeV", "Energy", 1.0e3),
    ("teraelectronvolt", "TeV", "Energy", 1.0e6), ("petaelectronvolt", "PeV", "Energy", 1.0e9),
    ("joule", "J", "Energy", _JOULE),
    ("GeV/cm", "GeV/cm", "Energy/Length", 1.0e3 / _CM), ("MeV/cm", "MeV/cm", "Energy/Length", 1.0 / _CM),
    ("keV/cm", "keV/cm", "Energy/Length", 1.0e-3 / _CM), ("eV/cm", "eV/cm", "Energy/Length", _EV / _CM),
    ("milligram", "mg", "Mass", 1.0e-3 * _G), ("gram", "g", "Mass", _G), ("kilogram", "kg", "Mass", _KG),
    ("g/cm3", "g/cm3", "Volumic Mass", _G / _CM**3), ("mg/cm3", "mg/cm3", "Volumic Mass", 1.0e-3 * _G / _CM**3),
    ("kg/m3", "kg/m3", "Volumic Mass", _KG / _M**3),
    ("g/cm2", "g/cm2", "Mass/Surface", _G / _CM**2), ("mg/cm2", "mg/cm2", "Mass/Surface", 1.0e-3 * _G / _CM**2),
    ("kg/cm2", "kg/cm2", "Mass/Surface", _KG / _CM**2),
    ("cm2/g", "cm2/g", "Surface/Mass", _CM**2 / _G),
    ("eV*cm2/g", " eV*cm2/g", "Energy*Surface/Mass", _EV * _CM**2 / _G),  # (Geant4's symbol has the space)
    ("keV*cm2/g", "keV*cm2/g", "Energy*Surface/Mass", 1.0e-3 * _CM**2 / _G),
    ("MeV*cm2/g", "MeV*cm2/g", "Energy*Surface/Mass", _CM**2 / _G),
    ("GeV*cm2/g", "GeV*cm2/g", "Energy*Surface/Mass", 1.0e3 * _CM**2 / _G),
    ("watt", "W", "Power", _JOULE / _S), ("newton", "N", "Force", _JOULE / _M),
    ("pascal", "Pa", "Pressure", _PASCAL), ("bar", "bar", "Pressure", 1.0e5 * _PASCAL),
    ("atmosphere", "atm", "Pressure", 101325.0 * _PASCAL),
    ("ampere", "A", "Electric current", 1.0 / E_CHARGE_C / _S),
    ("milliampere", "mA", "Electric current", 1.0e-3 / E_CHARGE_C / _S),
    ("microampere", "muA", "Electric current", 1.0e-6 / E_CHARGE_C / _S),
    ("nanoampere", "nA", "Electric current", 1.0e-9 / E_CHARGE_C / _S),
    ("volt", "V", "Electric potential", _VOLT), ("kilovolt", "kV", "Electric potential", 1.0e-3),
    ("megavolt", "MV", "Electric potential", 1.0),
    ("volt/m", "V/m", "Electric field", _VOLT / _M), ("kilovolt/m", "kV/m", "Electric field", 1.0e-3 / _M),
    ("megavolt/m", "MV/m", "Electric field", 1.0 / _M),
    ("weber", "Wb", "Magnetic flux", _VOLT * _S),
    ("tesla", "T", "Magnetic flux density", _TESLA), ("kilogauss", "kG", "Magnetic flux density", 1.0e-1 * _TESLA),
    ("gauss", "G", "Magnetic flux density", 1.0e-4 * _TESLA),
    ("kelvin", "K", "Temperature", 1.0), ("mole", "mol", "Amount of substance", 1.0),
    ("g/mole", "g/mol", "Molar mass", _G),
    ("becquerel", "Bq", "Activity", _BECQUEREL), ("curie", "Ci", "Activity", 3.7e10 * _BECQUEREL),
    ("gray", "Gy", "Dose", _JOULE / _KG),
)  # fmt: skip
UNIT_TABLE: dict = {}
for _name, _symbol, _category, _value in _G4_UNITS:  # the first entry of a name wins, as in GetValueOf's search
    for _key in (_name, _symbol):
        UNIT_TABLE.setdefault(_key, (_category, _value))

_AMPERE = 1.0 / E_CHARGE_C / _S  # CLHEP: coulomb / second, coulomb = eplus / e_SI
# a name's value: CLHEP's (the table above, else Geant4's units table) where it gives the name, else the evaluator's
UNITS = {
    n: _CLHEP[n] if n in _CLHEP else UNIT_TABLE[n][1] if n in UNIT_TABLE else v
    for n, v in {**dict.fromkeys(_STD_MATH), **_evaluator_units(_M, _KG, _S, _AMPERE, 1.0, 1.0, 1.0)}.items()
}

LITERAL = re.compile(rf"^\s*{NUMBER}\s*$")  # lumen.units.NUMBER, the YAML reader's too
PRODUCT = re.compile(rf"^\s*({NUMBER})\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def is_literal(text: str | None) -> bool:
    """Whether a GDML attribute is a plain decimal number (no expression)."""
    return text is not None and LITERAL.match(text) is not None


PLAIN_LEADS = (-5, 16)  # a literal whose leading digit's exponent is in [-5, 16) is written without an exponent


def plain(d: Decimal) -> str:
    """Return a finite decimal as the shortest plain literal of its digits ("12.5", "0.002", "2e-21", "-0").

    The value is kept exactly: trailing zeros are dropped, and an exponent is written only for a leading digit outside
    ``PLAIN_LEADS`` (as Python's repr does), with no "+" sign. Every literal is one ``LITERAL`` matches.
    """
    sign, digits, exponent = d.as_tuple()
    if not isinstance(exponent, int):
        raise ValueError(f"not a finite decimal: {d}")
    s = "-" if sign else ""
    full = "".join(map(str, digits))  # no leading zeros unless the value is zero
    ds = full.rstrip("0")
    if not ds:
        return s + "0"
    exponent += len(full) - len(ds)
    lead = len(ds) + exponent - 1  # the exponent of the leading digit
    if not PLAIN_LEADS[0] <= lead < PLAIN_LEADS[1]:
        return s + ds[0] + ("." + ds[1:] if len(ds) > 1 else "") + f"e{lead}"
    if exponent >= 0:
        return s + ds + "0" * exponent
    if lead >= 0:
        return s + ds[: lead + 1] + "." + ds[lead + 1 :]
    return s + "0." + "0" * (-lead - 1) + ds


def shift(text: str, places: int) -> str:
    """Return the decimal literal ``text`` times ``10**places``, exactly, as a plain literal (``plain``)."""
    return plain(Decimal(text).scaleb(places))

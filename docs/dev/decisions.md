# Decisions

Why lumen is built the way it is: one short entry per decision, numbered in the order they were written down. Cite an
entry as "decisions.md, 7" or by its title. A decision that is replaced keeps its number and says what replaced it.

Each entry: **Decision** (what holds), **Why** (the reason, with the measurement when there is one), **Where** (the
code that carries it), and when useful **Revisit** (what would change it).

## 1. Geant4 semantics as general rules, never per-detector flags

**Decision.** Every Geant4 behaviour lumen reproduces is a general rule (`rules/`, `build/import_rules.py`), applied
to every detector, never a recipe switch. Literal Geant4 ports exist only as test references.
**Why.** A collaborator's GDML must behave as Geant4 runs it without anyone knowing which switch to set.
**Where.** `rules/navigation.py`, `rules/boundary.py`, `rules/optics.py`, `build/import_rules.py`.

## 2. Geometry is not a parameter; a value change never recompiles

**Decision.** Every value except the geometry is a traced parameter, and changing one never recompiles. This outranks
a 10 % speed loss.
**Why.** Calibration and reconstruction call `simulate` thousands of times with new values.
**Where.** `transport/step.py` (`Operands`), `run.py` (`ClosedOverValues`), `tests/physics/test_no_recompile.py`.

## 3. float32 physics, float64 references

**Decision.** The photon loop's physics runs in float32; float64 or closed forms appear only as test references. The
navigator's precision is decision 29 (float32 by default, float64 on request: the geometry and the photon's position,
never the physics), so this entry is about the physics alone.
**Why.** Speed and memory on GPUs; the known float32 limits are measured and listed
(`docs/explanation/known-limits.md`).
**Where.** `transport/` (the physics); `compare/oracle.py` is the float64 reference. The navigator: decision 29.

## 4. Fail closed

**Decision.** Anything lumen cannot treat as Geant4 would is refused, naming the object, the Geant4 rule and the fix.
**Why.** A silent approximation in a detector file is found, if ever, only after a physics result.
**Where.** The importer, the library, `rules/boundary.py` (`BoundaryError`); the messages are catalogued in
`docs/reference/errors.md`.

## 5. One import of tallymap

**Decision.** Only `run.py` imports tallymap; the physics never does.
**Why.** The photon-loop engine can change without touching the physics.
**Where.** `run.py`.

## 6. Plain words for users

**Decision.** Everything a user reads uses plain physics words, one meaning each (`docs/reference/vocabulary.md`).
**Why.** Users are physicists new to lumen, not readers of its code or its history.
**Where.** Style rule 10 (enforced by review); `docs/dev/vocabulary.md` maps the code's words to the user's.

## 7. jax pinned to 0.6.2

**Decision.** jax and jaxlib are pinned exactly, and tallymap by tag.
**Why.** On jax 0.5.3 a program loaded from the persistent compilation cache was not bitwise equal to a fresh compile
on the CPU (navigator face misses); on 0.6.2 it is, on the CPU and the GPU. tallymap 0.7.0 and 0.7.1 are tested on 0.6.2.
**Where.** `pyproject.toml` dependencies; `tests/physics/test_persistent_cache.py`;
`docs/dev/validation.md`.
**Revisit.** When tallymap supports a newer jax and the cache check passes on it.

## 8. Absorbed at entry, on meshes only (replaced, 0.2.3: a mesh is tracked as Geant4 tracks it)

**Decision (0.2.3).** No import rule binds a material opaque. A medium whose ABSLENGTH is below the band, on a mesh as
on any solid, is tracked as Geant4 tracks it: the photon reflects at its face (Fresnel) or refracts in and is absorbed
on its first step. Until 0.2.2 a mesh volume's material absorbing within the band where its meshes are was bound
opaque (`lumen:opaque`, origin "import").
**Why.** The rule dropped the Fresnel share at the mesh's face (0.0387 at normal incidence, 0.054 at 45 deg, against a
CSG box of the same material and Geant4), bound every other volume of the material opaque too (ANNIE's tank wall `WC`),
and depended on whether the mesh was inside the recipe's detector volume before it was closed. Without it a mesh gives
the CSG box's numbers exactly, and ANNIE, the one detector the rule fired on, gives bit-identical arrivals and
derivatives (the MC gate's photons and keys, 16 seeds x 65,536 photons, 0.2.2 against 0.2.3 on one GPU). The 0.1 failure that led to it was the all-volumes version (the PMT interiors' Air).
**Where.** `build/import_rules.py` (no rule); `build/binding.absorbed_at_entry` stays (it closes the detector volume).

## 9. A WLS film is a volume the navigator resolves (its refusal: replaced by 29's rule)

**Decision (0.2, user 2026-11-19; the refusal replaced in 0.2.2, the rule made to hold in 0.2.3).** A WLS or sensor
volume thinner than float32 resolves where it is placed makes its detector float64 (decision 29's rule; until 0.2.2 a
thin WLS box was refused at conversion), and nothing runs it in float32: `lumen.load(precision="float32")` on such a
detector is refused (it warned, then ran the layer untracked), and a float64 navigator without JAX's 64-bit mode is
refused where it is made (`geometry.navigate.Navigator`; its arrays would have become float32 on the device, silently).
lumen lowers no film onto a surface (no layered surface, no `lumen:wls_film`). A recipe makes
such a film a volume: SBND's 23 nm TPB on its CPA foil becomes the front half of the foil (25.4 um of TPB, bulk WLS
with TPB's tables) on a 25.4 um vm2000 half that keeps the Surface_vm2000 skin (lumen-tpc, origin "recipe").
**Why.** Below the band two crossings are one. The split slab is G4OpWLS's own law on the film (TPB absorbs the VUV
within ~1e-14 m and is index-matched to LAr; d/L ~2.5e-7 in the visible; WLSTIMECONSTANT 0); it differs from the 23 nm
volume by at most 0.2 ps of flight, ~50 um x tan(theta) laterally and ~1e-4 of side-face entries, and the slab is
1.7 contact tolerances thick at a 4 m scale (tested: `tests/unit/test_navigator.py`). It removes the film lowering
from six modules, the layered kernel branch and the photon's layer state.
**Where.** `build/import_rules.py` (`thin_layers`), `api.load`, `geometry/navigate.py` (`rules.navigation.check_x64`),
`rules.navigation.band`; lumen-tpc's SBND recipe.

## 10. The hit angle at the crossing point, in the sensor's own frame

**Decision.** The CE coordinate is θ = acos(z / r) of the crossing point on the sensor, in its placement frame.
**Why.** WCSim evaluates the formula at the step's start point in the glass's frame (WCSimWCSD.cc:75-84, 220-224), a
proxy off by the glass thickness: lumen's SK expected PE is 0.2-0.3 % below that proxy's. WCSim's point would make CE
depend on the photon's origin for a sensor placed straight in the detector volume, with a derivative singular at that
volume's centre.
**Where.** `transport/step.py` (`sensor_angle`).

## 11. One detection rule: the detection at normal incidence is the data's number

**Decision.** "Detected" is one quantity, the step's detect deposit `q`, for arrivals, the charge and time histograms
and the checks. A surface's EFFICIENCY means what its reader's reference code means: stock Geant4 detects EFFICIENCY of
the absorbed light. (GLG4's thin-film photocathode and the `lumen:thin_film` reader were deleted in 0.2: no detector
used them; either can return as an interaction model, `surfaces.types.Interaction`, whose detect deposit is
independent of its continuing shares.) A sensor
model that applies its QE after tracking (`lumen:sensor`) defines the detection itself: its QE is the datasheet QE, the
detection per photon at normal incidence; the sensor is read with every absorption counted, the deposit is the
physical absorbed share, and the sensor model's readout divides it by the cathode type's own A_n(λ) at the crossing's
indices (`surfaces.types.per_normal`; the deposit carries 1/A_n, `Deposit.inv_an`, and `readout.grid.Grid.normalise`
divides), refused where the QE exceeds A_n at the run's values (`build/values.py`). The surface's EFFICIENCY is then not read; where it is not 1 the build records so in the
entry's provenance (the eff row's note in `Parts.key_rows`), not as a warning. The analog photon of a truth run is
absorbed with the physical share and carries 1/A_n (`Analog.scale`), so its photoelectron probability is QE·CE/A_n.
**Why.** Before, arrivals counted the absorbed share while the charge counted it over A_n. One convention for the data: the data hold the measured, sourced number, and the cathode
model that introduces the absorption divides by it. lumen's SK expected PE stays 1/0.907 of WCSim's (0.75/0.68):
WCSimWCSD counts (1 − rgcff)·QE·4/3 of the photons reaching the cathode (WCSimWCSD.cc:209-214, rgcff 0.32 on SK, so
0.907·QE), lumen counts QE. Arrivals count the physical absorbed share on every sensor; only the sensor model's charge
and time histograms are over A_n. If a table's QE was measured in air it also holds the air-glass
Fresnel loss (about 4 %), which is not removed.
**Where.** the families' `sensor_values/<set>.json` and `tools/transcribe.py` (lumen-wc, lumen-tpc), `surfaces/types.py` (`per_normal`), `rules/optics.py` (`sensor`), `build/lookup.py` (`detection_margins`), `build/values.py`, `build/library.py`,
`transport/step.py` (the DETECT deposit).

## 12. The per-sensor χ²/ndf is tested against its own null (the 5 % floor is gone)

**Decision.** The charge check's per-sensor χ²/ndf passes below null + 3·sqrt(Var/ndf), the term's null mean and
variance those of a term whose variance is known; the reference's Poisson variance is the two samples' mean. It
replaced a floor, 1 + max(3·sqrt(2/ndf), 0.05). Lumen's variance was first estimated from 8 replicas, with a null
above 1 computed for it; it is now each sensor's per-photon second moment (N photons: Pearson's 1 and 2, decision 28).
**Why.** The floor was set so that SK's 1.042 (ndf 11,096; 3σ 1.040) passed. That excess is the statistic's own null:
lumen's variance is estimated from 8 replicas, and the estimate's noise in the denominator lifts the mean of a term
to about 1.03 (and lumen's own count in the denominator, correlated with the numerator, lifted it further at low
counts). The moment's own noise over N photons is negligible. Measured by Monte Carlo in
`tests/unit/test_validate.py`.
**Where.** `tools/stats.py`, `compare/charge.py`; `docs/explanation/validation.md`.

## 13. The gradient check's gates (replaced: the bands)

**Decision.** The gradient check runs `simulate` and gates three things per family on the same seeds: exactness, AD
against the fixed-reference Richardson difference per seed and output (`simulate(reference=)` holds every draw, so
the light at a seed is smooth); the value, the reweighted light at a moved value against a run there on disjoint
seeds; and production, AD at the default ε against AD at a tiny ε. Reverse mode is gated by the same exactness rule.
The edge floor still proposes an edge row's closed outcomes with a fixed 1 % share.
**Why.** The earlier check had 26 thresholds (the edge h-scan, the kurtosis-widened band, a median rule, a truncation
scan), each added for a case that failed, because a fixed-seed difference through `simulate` was not the derivative's
function (the roulette moved with the live values: 30 to 1800 times off; review R3). With the reference held, AD is
exact per seed and one rule replaces them.
**Where.** `compare/gradients.py`, `tools/stats.py`, `transport/estimator.py`.

## 14. Sibling holes are lowered out of the subtraction

**Decision.** A hole of a subtraction (A − B) that is also a sibling placement (the same solid at the same pose in
the same mother) is left out of A, and A is placed before those siblings, which own the holes (23).
**Why.** WCSim's black sheets subtract the PMTs that sit in them. The rewrite is exact: every point of the hole lies
in the sibling, which owns it whatever the volumes; a hole matching no sibling stays subtracted.
**Where.** `build/lowering.py` (`_Lowering.lowering`; always on).

## 15. A sensor group's value set is its sensor model

**Decision.** A sensor group's detecting surface behaves during tracking as stock Geant4 reads it (a `border_into`
group; an `any_entry` group reads none), and a group with a value set (`values`) is read after tracking by the sensor
model, `lumen:sensor`. There is no surface-reader or model name to give: each had one legal value. The efficiency on
entry of a group without a value set is its setting `entry_efficiency` (`sensors/<group>/entry_efficiency`), apart
from the value set's per-sensor efficiency after tracking (`sensors/<group>/efficiency`).
**Why.** Fields with one legal value, and one key with two meanings decided by another field, are removed.
**Where.** `format/sensorsets.py`, `rules/sensors.py`, `sensors/__init__.py`.

## 16. A GROUPVEL table times the photons

**Decision.** A material's GROUPVEL table times the photons in that material when the file has one: n_g = c /
GROUPVEL(E), linear in energy and clamped, as G4Track reads it, a parameter as any table. Without one, the photons are
timed by RINDEX's group index (Geant4's CalculateGROUPVEL). A constant GROUPVEL is inert, as in Geant4. (A table
within 0.2 % of RINDEX's used to be taken for an export and replaced by RINDEX's: removed, no tolerance.)
**Why.** Geant4 does it (0.1 kept the table inert, with a warning).
**Where.** `rules/optics.py` (`user_groupvel`), `media/laws.py` (`geant4_rindex_groupvel`), `build/library.py`.

## 17. The GDML reader follows Geant4; a repair is one explicit step

**Decision.** What stock Geant4 refuses (non-finite or denormal values, matrix tails, identical re-definitions, a
property naming no matrix) the reader refuses, naming the repair. `python -m lumen.gdml.repair` is the one repair:
its copy is converted (the provenance records its name and sha256) and given to Geant4. A property keeps the form
Geant4 stores (coldim 1 a constant), on materials and surfaces alike. (0.2 consolidation; it replaced repairs on
import with a warning.)
**Why.** A repair inside the reader made lumen read files Geant4 refuses, and invented values (inf as 1e27 m); a
separate, recorded copy keeps lumen and Geant4 reading the same bytes.
**Where.** `gdml/repair.py`, `gdml/reader.py`, `gdml/importer.py`; the repaired copies the families ship (each package's `gdml/SOURCES.json`).

## 18. Only `_env.py` reads the environment; no switches in the environment

**Decision.** The environment holds paths, caches and the device expectation, never a physics or behaviour switch.
**Why.** A result must not depend on a variable nobody recorded.
**Where.** `_env.py`; style rule 8 (ruff's banned API).

## 19. One opaque medium for every material without a refractive index

**Decision.** Every material the build reads as opaque (no RINDEX, or bound `lumen:opaque`) shares one medium,
"opaque"; the outside keeps its own. No recipe binds opaque materials itself.
**Why.** Geant4 kills a photon at any material without RINDEX, so which opaque material it is never changes the light;
separate media only split the surface lookup's classes. The SBND and MicroBooNE recipes bound their opaque materials
to one medium by hand; the general rule does it for every detector.
**Where.** `build/library.py` (`OPAQUE_MEDIUM`).

## 20. One detector structure; GDML and YAML are sources of it

**Decision.** `lumen.format`'s records are the detector, independent of where it came from, and `lumen.format`
imports nothing above it. The structural rules live with the records (`format/check.py`) and every input meets
them. YAML maps the records one to one, may be split across files and need not hold everything (defaults, partial
files combined); it is read at conversion only, and `load` keeps reading the JSON + npy directory. Rotations stay
Geant4's angles, a matrix accepted as input only.
**Why.** A detector written by hand or handed over should be checked as a GDML one is and give the same detector file,
so calibrations transfer; GDML specifics (pointer-suffixed names, source text) should not decide what a detector is.
YAML reads 25-30x slower than the JSON, so it is not a load format. Angles keep the GDML round trip exact.
**Where.** `format/check.py`, `format/yaml.py`, `tests/unit/builder.py`, `recipe.import_structure`; names without
Geant4's pointer suffix (`gdml/importer.py`); `convert` for GDML, YAML and a builder (`api.py`). (The GDML source block
that kept the source text for an ulp-exact round trip was removed in the 0.2 consolidation: the export writes the
stored doubles as bare literals.)

## 21. GDML names are stored without Geant4's pointer suffix where unique

**Decision.** A GDML name is stored without its `0x...` suffix when no other name of its kind (solids, volumes,
placements, materials with elements and isotopes, surfaces, skins, borders) strips to the same text; otherwise whole.
The export writes the stored names (Geant4 strips the suffix itself).
**Why.** Every Geant4 re-export changes the pointers, so parameter keys and calibrations would not survive one. Keeping
the full name on a collision keeps every name, and every border's physvol reference, unique.
**Where.** `gdml/importer.py` (`canonical_names`), `gdml/exporter.py`.
**Revisit.** Placement names repeat across WCSim's PMTs, so sensor paths keep the suffix; a per-mother rule with the
sibling `#k` segments would strip them (a border would then need its own exception).

## 22. Geant4's Rayleigh rule, a material named Water included

**Decision.** A material without RAYLEIGH gets the table G4OpRayleigh computes, derived at load like every other
derived value (`rules.optics.geant4_rayleigh`): a material named Water (its GDML pointer suffix stripped, as Geant4
strips it) uses Geant4's compressibility of water at 283.15 K whatever its own compressibility and temperature; any
other uses its ISOTHERMAL_COMPRESSIBILITY at its temperature; an explicit RAYLEIGH table wins over both.
**Why.** Geant4 is the reference (G4OpRayleigh.cc, 10.7.4 and 11.2: the Water branch and its 283.15 K). The earlier
rule wrote the table at import at the material's temperature (293.15 K): 3.4 % short of Geant4's (measured against a
Geant4 10.7.4 probe), and frozen, so a RINDEX calibration did not move it. Users who want another table give RAYLEIGH,
or ISOTHERMAL_COMPRESSIBILITY on a material not named Water.
**Where.** `rules/optics.py` (`geant4_rayleigh`, `rayleigh_table`).

## 23. A point has one owner, level by level: a solid proved inside its sibling, else the one placed first

**Decision.** A point's owner is found by descending from the world: at each level it belongs to the first sibling
containing it in the rule's order -- the placement order, each solid proved inside a sibling moved ahead of it. So a
solid lying inside its sibling owns the region they share (the more specific description), and where neither lies
inside the other the one placed first does; a daughter holds only what lies inside its mother. A tessellated solid
takes part like any other (nothing is proved inside it); a solid whose holes the import lowers out of a subtraction
(14) ranks after the siblings filling them, so the holes are theirs. "Proved" has one meaning
(`geometry/ownership.Proofs`): interval bounds of the CSG over bisected boxes, a convex leaf holding a box when it holds
its corners -- never a sample. The navigator is given no list of overlapping pairs: per volume, every sibling (of it
or of an ancestor) ahead of it in the rule's order whose box meets its box deeper than the contact tolerance and that
is not proved apart from it is a candidate, and every ancestor it is not proved inside (its box shrunk by the
tolerance, or the proof) is a candidate whose face is an exit; the containment tests decide every point at run time.
The rule's order is one integer per volume (the depth-first order with each mother's daughters in that order), and it
decides every tie: an entry at coincident faces, a relocation. The pieces of a split union are one volume (a crossing
between them is none).
**Why.** Geant4's own behaviour on an overlap (a photon in one sibling does not see the other; at its exit the
higher-index sibling takes the point) depends on the declaration order and on where the photon came from:
MicroBooNE's wire planes, 99.98 % inside their sibling TPCActive, are never seen from it, so 8,254 wires cast no
shadow. Descending from the world is Geant4's own locate (LocateGlobalPointAndSetup), so the rule is Geant4's wherever
placements neither overlap nor protrude, and Geant4 agrees with it on the GDML that writes it out
(`lumen.compare.ownership`, from the navigator's own lists). An earlier version ranked by volume, estimated for a
boolean from 65,536 Halton points: a 0.1 mm shell came out 8 % small and a rotated rod 3 % large (review R1), so
congruent booleans tied by noise; containment is decided exactly or not at all. On the five public detectors every
pair whose owner this changed (SK 11,096, WCTE 9,455, ANNIE 132, SBND 48, MicroBooNE 2) shares no point (20,000
points each), so no region changes hands.
**Cost.** A detector with overlaps or protrusions no longer matches Geant4 run on its raw GDML there; the conversion
says so (`PlacementWarning`, the placement report). Candidates that never overlap cost run time; the proofs cost build
time. A holed solid ranks after its fillers even where it
overlaps a sibling of a volume between theirs (none on the public detectors is known).
**Where.** `geometry/ownership.py`, `geometry/navigator_build.py`, `geometry/navigate.py`, `rules/navigation.py`,
`compare/oracle.py`, `build/placements.py`, `compare/ownership.py`.

## 24. A photon born inside a sensitive volume is counted there

**Decision.** An `any_entry` group declares a sensitive volume, and by default counts it as a Geant4 sensitive
detector does: every step in the volume, the first step of a photon emitted there included, so such a photon deposits
its entry's detection at its emission point and time and ends (`rules/sensors.counts_born`, `Optics.born_pair`, the
step's `_born`). The group's setting `count: "entry"` keeps the border convention (only crossings into the volume
count). A `border_into` group counts at its surfaces only (its detection is the surface's).
**Why.** lumen counted at borders only, so light emitted inside a sensitive volume (scintillation in a liquid-argon
sensitive volume) left uncounted where Geant4 and LArSoft count it (LArSoft's OpDetSensitiveDetector records any
optical step in the volume); another team measured Geant4/lumen = 1.253 on SBND's coated PMTs. One rule from the
declaration, no detector case.
**Where.** `format/sensorsets.py`, `rules/sensors.py`, `rules/entries.py`, `build/library.py`, `build/lookup.py`,
`transport/step.py`.

## 25. The roulette decides on the reference; one ε, a run knob; no time cut

**Decision.** A photon carries its weight at the reference values (`Photon.wr`, stop-gradient) beside its live weight;
the roulette reads only `wr` (kept with probability wr / ε). There is no time cut: every photon is followed and every
output counts all its light. Deposits carry the live weight. `simulate(reference=params0)` holds
every random choice at `params0`. ε is `Controls.roulette` (default 0.01 for every detector; 0.1 before 0.2), not a detector property.
The edge rows are the detector's (every row of a parameter with a domain), so `wrt` never changes the photons.
**Why.** A decision read from the live values moves with them, so a fixed-seed difference was not the derivative's
function, and a run with `wrt` traced other photons than one without (lumen-compare #3, #4, #6; review R3 C1, C2).
On the reference, the run is one function of the live values at a seed and its derivative is exact; ε sets the run
time and the noise, never the expectation, so it belongs to the run, outside the detector's digest (review A5).
**Cost.** A reference of its own evaluates each event twice on one query (+6 to +12 % time, transport_p3 study); the
always-on edge rows cost up to +5 % on value runs (WCTE).
**Where.** `transport/step.py` (`_event`, `_after`), `transport/state.py`, `api.py` (`simulate`, `_edge_rows`).

## 26. The charge check counts what the reference counts

**Decision.** A reference hit is an absorbed photon (`response` "absorbed", the default): lumen's deposit is the
physical absorbed share (11), so the check counts it as it is. With `response` "qe" the reference also applied its
sensors' QE, read from the detector's value sets. `compare/event.py` counts a deposit by the same function
(`charge.response`): one rule for every comparison with a reference's hits.
**Why.** WCSim's and g4ref's hits are absorptions, as lumen's deposit is; ANNIE's WCSim applies its QE after
absorption. (Until 0.2's deposit change the check multiplied by A_n, and `compare.event` kept doing so after it: SK's
g4ref events came out at 0.686 and 0.678 of Geant4's hits, A_n = 0.68.) One declared field replaces a
per-detector hook ("module:function") and the WCSim C++ parse it read.
**Where.** `compare/charge.py` (`response`), `compare/event.py`, `compare/references.json`.

## 27. The detector volume selects one placement

**Decision.** A recipe's `detector_volume` is a logical volume placed once, a physvol name, or a physvol path (names
from the world down, joined by "/"); a logical volume placed more than once is refused, naming its placements.
**Why.** The first placement was taken silently; which of several identical volumes is simulated is a decision.
**Where.** `format/schema.py` (`placements_of`), `build/lowering.py` (`find_detector`), `recipe.py`.

## 28. Errors from per-photon second moments, not replicas

**Decision.** The readout builds beside each charge cell and each sensor's arrival a per-photon second moment,
sum_i x_i^2 with x_i photon i's adds to the cell summed over its records before the square, in the same exact sums
(`readout.fill.Readout.moments`, `run.rebuild`); and each sensor's pe at the run's values ("pe2"). `arrivals_error` and
`readout.pe_error` are N / (N - 1) (sum x^2 - S^2 / N) under the square root (`grid.moment_error`). `simulate` has no
`replicas`; the charge histogram has no replica axis. The pe error at other values is not kept, nor a derivative's
error (seeds answer both). The checks read a diagnostic's moments (`compare.photons.Detected`), the totals from a
total's own cell.
**Why.** Photons are independent (a photon's weight, roulette and reference ratio are functions of its own key), so
the estimate is unbiased for i.i.d. rows; squaring each record instead of each photon's sum biases it low by 1-5 %.
On 64 seeds of 65,536 photons (SK, SBND) its scatter was 0.14-0.18 on bright cells against 0.41 for 4 replicas, at no
measured cost. A moment is diagonal (a sum of cells' moments under-states the sum's variance: SK's total 0.93 of it),
and for fixed rows (`FromArrays`) it includes the spread between the rows (SK's gate rows: 7.5 times the seed spread).
Launches still add in float32: `chunk` changes results at that rounding only.
**Where.** `readout/fill.py`, `readout/grid.py` (`moment_error`), `readout/detection.py` (`pe_error`), `run.py`,
`api.py`, `compare/photons.py`, `compare/charge.py`, `compare/overlaps.py`, `compare/event.py`, `tools/stats.py`.

## 29. The navigator's precision is a load option

**Decided (0.2.2; the user confirmed it with the rule below).**
`lumen.load(..., precision="float64")` runs the navigator in float64: its coordinates and frames, CSG tables, roots
and intervals, its tolerances (the band, 8 eps64 |x| plus the 1 nm floor: the floor at any detector scale) and the
photon's position. The physics stays float32. float32 is the default. float64 needs JAX's 64-bit mode, on before any
array is made; `load` refuses it otherwise. **The rule (0.2.2):** a WLS or sensor volume whose wall (a float64 chord
census of its solid, `geometry/walls.py`) is below float32's contact tolerance where it is placed makes its detector
float64 at conversion (`build/import_rules.thin_layers`), stored in the detector file as content (in its digest); it
replaces decision 9's refusal of thin WLS boxes and the float32 patch that met a face more than one band away at its
own distance (4e7cff6). float32 stays the default: float64 changed no validated observable of the released detectors
(0.2 sigma in total charge at most, 2^22 photons) and costs 1.96 to 4.1 times their time on an A100.
A recipe states the precision its detector needs (`Recipe(..., precision="float64")`), which is stored in the detector
file and is what `load` uses when the caller passes none, so a detector that needs float64 is not loaded wrong by
default; float32 asked for on such a detector is refused (0.2.3; it warned once, `PrecisionWarning`, and ran the
layers untracked), and so is a float64 navigator without JAX's 64-bit mode (decision 9).
**Why.** float32's band at a decision is that of the photon's ray, its start's largest coordinate plus the distance
travelled (`geometry/navigate.py`, `geometry/csg.py`), so a coating a few bands thick where it sits is tracked or not
depending on where each photon came from. Measured on a coating under a gas volume against exact float64 geometry,
coatings of 2.5 to 8 bands at 0.5 to 5 m were entered in 65 % of the configurations whose rays started 1.5 to 5 m
away; tightening the on-face tolerances moved that threshold, did not remove the path dependence, and stepped over
more coatings at grazing angles. NEXT-100's TPB left its S2 light low at the PMTs and the SiPMs against nexus. In
float64 every configuration is right and NEXT-100 agrees with nexus (stage 3); on 0.2.2 with tallymap 0.9.0 an A100
takes 1.96 to 4.1 times float32's time. JAX's 64-bit mode alone leaves a float32 run bit for bit.
**Why the navigator and not only the position.** Measured on the same geometry at 5 m: float32's band there is
4.8 um and the on-face tolerance 19 um, while a 3 um TPB coating is 0.63 band thick, and rays from 5 m away at 0 and
45 deg to its face are located in the backing (in float64, in the coating). The float32 crossing distance itself is
accurate to 0 ulps of the coordinate at normal incidence and 1 ulp at 75 deg, but its error grows with the ray's
length to the face: 15 ulps (7.2 um) at 89 deg and 54 (26 um, 8.6 coatings) at 89.9 deg. So no float32 tolerance both
resolves such a coating and still recognises the photon's own face at a grazing angle, and a float64 position with
float32 roots would not help: the roots, the intervals and the tolerances are what must be float64. Keeping the
position relative to a nearby frame would shrink the band with the local coordinates, but not the 1 / sin(theta)
growth, and it would have to reach every frame, source and deposit.
**Where.** `rules/navigation.py` (`Precision`, `band`), `geometry/navigator_build.py`, `geometry/csg_build.py`,
`geometry/ownership.py`, `geometry/cache.py`, `geometry/navigate.py`, `geometry/csg.py`, `transport/step.py`,
`transport/state.py`, `api.py` (`load`); `tests/unit/test_precision.py`.
**Revisit.** If a float32 navigator re-solves each crossing on its face, so that its band no longer depends on the
photon's path: float32 could then track such coatings on GPUs without fast float64.

## 30. A length of 0 is a value: the infinite rate Geant4 reads

**Decision.** The range of a length (`domains.LENGTH`, so `ABSLENGTH`, `RAYLEIGH`, `MIEHG`, `WLSABSLENGTH`) is
[0, inf), not (0, inf). A length of 0 is the infinite rate Geant4 gets from it, so a file's 0 knot is a value at the
load, in `Params.set` and in every run alike, and the gradient family multiplies such a table as any other (a 0 knot
scaled stays 0; the derivative comes from the other knots). A negative length is still refused.
**Why.** Geant4 reads `ABSLENGTH` as a mean free path (`G4OpAbsorption::GetMeanFreePath`) and
`G4VDiscreteProcess::PostStepGetPhysicalInteractionLength` makes the step `n_left * mfp`, which is 0 for a mean free
path of 0: the photon is absorbed where it stands. `G4PhysicsVector::Value` holds a table's end value beyond its
knots, so a 0 at an end knot means that at every energy past it. Real files have such tables: Hyper-K's and IWCD's
mPMT gel (`materials/SilGel/ABSLENGTH`, WCSim e2dc7a4) is 0 at both ends. Measured on a toy box of a material whose
`ABSLENGTH` is 0 at 2 and 7 eV, 10^6 pencil photons over 500 mm: Geant4 detects 0 of 10^6 at a 0 knot and at both
energies outside the table, and lumen's detected fraction is 0 there too, with no non-finite value; at the seven
energies in between the ratio Geant4 / lumen is 0.998 to 1.018, every one within 1.5 sigma, which also shows both
interpolate the length and not the rate (at 2.1 eV, one tenth of the way from the 0 knot, the length is 100 mm and
0.69 % of the photons arrive, not none). The range excluding 0 refused that table in three different places and
agreed with Geant4 in none: the load admitted it only because its zeros fell outside that detector's light, a 0
inside the light refused the detector outright, and `Params.set` refused it always, which crashed the gradient check.
In a run the rate of a length of 0 is 1 / (the smallest normal float32), about 8.5e37 per metre (`bulk.rate`), not
1 / 0: it absorbs every path longer than about 1e-37 m, as Geant4's at-once absorption does, but a path of 0 still
attenuates by 1 and the derivative of a scaled 0 is 0, where inf gave inf * 0 = NaN (measured on that toy: the
table's forward derivative was NaN at 1.5, 2 and 8 eV with 1 / 0, and 0 with the finite rate).
One exception: a scattering length (`RAYLEIGH`, `MIEHG`) of 0 where the light evaluates the table is refused at the
load (`bulk.validate`). Geant4 has no answer there to follow: it scatters the photon where it stands, step after step
of length 0 (`G4VDiscreteProcess` makes the step n_left x 0), and never ends it. Measured with g4ref on the same box
with `RAYLEIGH` (or `MIEHG`) 0 at 2 and 7 eV: at 1.5, 2, 7 and 8 eV every photon, under Geant4 10.7.4 and 11.3 alike,
ran to g4ref's cap of 10^6 steps, and no Geant4 exception was raised. lumen scattered it until its vertex guard
stopped it and reported it truncated: with the guard at 10^6 vertices, 93 s for 64 photons on an RTX 2080 Ti (the
default guard is 2^22). A WLS length of 0 stays a value: the photon is shifted at once, and lumen's detected fraction
on that box with `WLSABSLENGTH` 0 at 2 and 7 eV agrees with Geant4 at every energy (0.999 to 1.009, each within 1
sigma), at the zeros and beyond the table too.
**Where.** `_core/domains.py` (`LENGTH`), `media/bulk.py` (`rate`, `validate`), `media/laws.py`, `tools/space.py`;
`tests/unit/test_laws.py`, `tests/unit/test_validate.py`.

## 31. A complex-index reflector keeps its own Fresnel state

**Decision (0.2.3).** A complex-index reflector (`PHOTOCATHODE`: dielectric_metal with REALRINDEX and
IMAGINARYRINDEX, no REFLECTIVITY) reflects the photon's Jones state with its complex amplitudes r_s and r_p. Geant4's
polished DielectricMetal (`DoReflection`) applies the perfect mirror map to the state instead. This is a stated
departure from matching Geant4 in distribution.
**Why.** The reflectance is the same: lumen's against Geant4's GetReflectivity agrees to 5.5e-7 (float32) over 300
random incidences, indices and states. The state differs: at n1 = 1.47 onto 2.9 + 1.6i at 50 deg the s share of the
reflected light is 0.802 in lumen against 0.651 in Geant4. Averaged over the orientation of the next interface the two
give the same light; at a parallel next interface (a cathode on a window) the next reflection is 23 to 29 % higher
(relative). lumen's state is the one Fresnel's equations give for a metal, and Geant4 is not uniform itself (its unified
non-polished branch projects the state onto TE or TM). No shipped detector has a complex-index surface. The strict
alternative is one line (`types._complex` returning the mirror's amplitudes).
**Where.** `surfaces/types.py` (`_complex`), `surfaces/polar.py` (conventions).
**Revisit.** If a detector with a complex-index cathode behind a parallel window is validated against Geant4.

## 32. Memory: one plan from the free bytes and each part's statement

**Decision (unreleased).** Every count a run decides (photons per launch, record slots, readout blocks of sensors, a
readout stage's blocks of rows) comes from one plan (`_memory.Plan`): the bytes free on the run's device, read once
per run, and the bytes each part states, counted once per copy the run holds (a derivative's tangents, every
jax.vmap member). One launch may take all of the free bytes beside what the run keeps on the host, and half of them
in a GPU's pool (`_memory.SHARE`, `split`). A readout stage states its rows for a derivative (`detection.DERIVATIVE`,
2: each array with its tangent or cotangent), since it cannot know whether one follows. The record slots a launch of
a shape needed are kept between runs (`api._SLOTS`) as the next run's first guess. tallymap's statements are used as
they are (0.9.3).
**Why.** Measured with forced small limits (a Slurm memory request on the CPU, `XLA_PYTHON_CLIENT_MEM_FRACTION` on an
A100), Super-K, SBND and the example tank, values, gradients and two vmap members, launches and readout blocks
several each:
- The host needs no half. CPU runs planned at all of their free bytes (6 GB job) ran within them, measured peak over
  planned bytes 0.99 at most (Super-K gated to 9 us, four readout blocks), 0.90 for 2^20 photons, 0.41 to 0.47 for
  gradients. The CPU's buffers come from the operating system page by page; there is no pool to split.
- A GPU's pool can be split: Hyper-K's outer detector on an A100 (memory fraction 0.8) asked for a 25.31 GB readout
  buffer with 28.48 GB free whose largest piece was 25.22 GB. Super-K gated to 9 us (2^18 photons, a launch past
  its first slots run again) on an A100 limited to 1.98 GB: planned at all of the free bytes, its plan of 1.89 GB ran
  out of device memory allocating 0.93 GB; planned at half, it ran (32 readout blocks, peak 1.92 GB). JAX states no
  largest free piece, so the plan cannot ask for it; half the free bytes leaves room for the split that one kept
  array between freed buffers makes.
- Stages under a derivative hold more than their value's rows: XLA's compiled temp bytes over the rows the value
  states reach 1.06 for a jvp and 1.69 (hits_nll) and 1.54 (expected_hits) for a gradient on the CPU (50 sensors);
  stated for a derivative, all are within (`tests/unit/test_memory.py`).
- vmap members were not counted for the readout's cells, the held records or the readout blocks: Super-K with two
  vmap members was killed at a 6 GB limit; counted, it ran with a peak of 3.93 of 5.76 GB.
- A relaunch is not cheap: a run whose first launch overflows its slots runs that launch again. Super-K on an A100,
  with the slots kept vs without: 2^16 photons 0.072 vs 0.10 to 0.12 s, 2^18 0.154 vs 0.287 s, 2^20 0.518 vs 1.005 s,
  gradient 2^18 0.50 vs 0.64 s; on the CPU 2^16 1.2 to 1.4 vs 2.7 to 5.4 s. So `_SLOTS` stays.
- The counted mode of `run.trace` (slots from the count, retraced per launch) was slower than the loop at room: Super-K
  2^16 3.0 vs 1.3 s, gradient 2^18 21.9 vs 5.7 s on the CPU. It is removed; a trace always takes its capacity.
- Records and the readout were planned apart: a run could give its records the readout's bytes and then not fit one
  readout launch (RecordsUnknown at 34 MB in 0.2.3 for a run that fits). The slots now leave the readout's least
  launch its share (`Plan.slots`).
- The run's end was the one allocation sized outside the share: its histograms (a copy of the groups' cells, in
  their shapes; donating the cells does not help, XLA aliases only buffers of one shape) beside the kept cells were
  checked as "twice the cells". On an A100 limited to 1.98 GB, Super-K gated to 9 us held exactly the cells (0.947 GB)
  before them and 0.970 GB more after them, for 0.946 GB of arrays (XLA's GPU memory analysis: 528 B of temp), a
  peak of 1.924 GB over the 1.893 GB stated: the pool gave the 0.93 GB time histogram a larger free piece. The end is
  now stated from its shapes (`fill.histogram_cells`) and within its share (`Plan.start`): that run is refused with
  a MemoryError, and runs from 2.96 GB, peak 1.898 GB.
**Known cost.** Under jax.jit or jax.vmap a launch's slots are its room (the count cannot reach the host first); on a
large host that is many slots (Super-K, two vmap members, CPU: 2^27 slots, 18.8 GB peak, 19 s). A readout stage does
not see vmap members (it plans per member from JAX's default device's free bytes).
**Where.** `_memory.py`; `api.py` (`run`, `_least_readout`), `run.py` (`run`, `records_room`, `readout_bytes`),
`readout/detection.py` (`rows_map`, `DERIVATIVE`), `readout/fill.py` (`plan`), `readout/hits.py` (`_hit_row_bytes`);
`tests/unit/test_memory.py`, `tests/unit/test_api.py`, `tests/physics/test_memory_gpu.py`.
**Revisit.** If JAX states its pool's largest free piece (plan from it instead of the half), or a GPU run planned at
the half is measured to fail or to run far below it.

## 33. The time split is the time spread's

**Decision (0.2.4).** Each time-spread form states the split whose error bound holds for it (`split`, a class
attribute; `lumen.readout.grid.SPLITS`), and the grid carries it (`Grid.split`) to the time histogram's cells
(`_time_weights`) and to a delay table's taps (`delay_taps`). A smooth spread (Gaussian, EMG) keeps the four-node
cubic Lagrange split at sigma / 4. A table spread (uniform within bins) takes the two-node linear split, at a sixteenth
of its narrowest bin (`TableTTS.min_width`). `sample` refuses a density negative beyond the readout's own
floating-point rounding (`detection.density_rounding`), not beyond a fixed share.
**Why.** The cubic split (bb44795, ported from lumen-b1; a linear option at sigma / 10 was dropped in 0.2.0) keeps a
deposit's moments to the third, so for a smooth spread its error is fourth order: the fewest nodes for an accuracy.
Its outer weights are negative, which a smooth spread folds away; a table's steps are not smooth at any spacing, so
the cubic overshoots them into negative node mass that the fold passes through: SBND's X-ARAPUCAs went 3e-3 of
their light negative and `sample` refused both groups. One non-negative split for every spread was measured and
rejected: at sigma / 4 it biases PMT and water Cherenkov timing fits by 0.3 to 1.4 statistical sigma (linear or cubic
B-spline) and needs at least four times the nodes to match the cubic. Table nodes at one per bin left the X-ARAPUCA
hit likelihood 15 to 550 off its value at a 64th of a bin; at a quarter bin 3.1 to 5.4, at a sixteenth within 0.8
(events of 6,000 to 20,000 hits; light within 0.02 ns of one instant, 7,000 hits: still 5.0). The hit likelihood reads the intensity at each hit's time; light arriving within a
fraction of a bin makes it step at each table edge, which any node grid moves by up to a node spacing, so the error
falls as dt (a toy: 0.0037, 0.0024, 0.0007, 0.0002 per hit at 1, 1/4, 1/16, 1/64 bin). A bin-integrated density
would be exact under the linear split with nodes on the table's edges, but a sensor's `t_offset` is a fitted value,
so no static grid stays aligned, and the hit likelihood is not binned. At a sixteenth SBND's X-ARAPUCA time
histograms are 0.081 GB; with the hit likelihood, its gradient and notebook 04's Fisher step the run peaks at
4.55 GB on a 2080 Ti. In float64 the leftover
negatives of every group are 1e-15 of the total (float32: about 1e-6), so they are rounding: the check compares them
with the rounding bound of the convolutions (Higham's FFT bound), which a split's genuine overshoot exceeds.
**Where.** `readout/grid.py` (`SPLITS`, `Grid.split`, `_time_weights`, `node_spacing`), `sensors/components.py`
(each form's `split`, `TableTTS.min_width`, `delay_taps`), `sensors/value_sets.py` (`grid`), `readout/detection.py`
(`density_rounding`, `fft_rounding`), `readout/events.py` (`sample`).
**Revisit.** If a derivative moves photon times through the split (none does in 0.2: the arrival-time derivatives are
pending), check the linear split's time derivative (exact for the discretised model, 0.8 % off the continuous one at
sigma / 4 on a smooth spread; on a table the continuous one is itself stepped).

## 34. Source-position derivatives by the moving-source method (replaces the 2026-11-20 removal)

**Decision.** A tangent on a field that moves where the light starts (`Source.MOVING`) runs the moving-source method for a
source whose photons are isotropic (`Source.isotropic`) or on a sharp cone about a segment (`Source.cone`). One rule:
every sampled density is read on the variables it was drawn on, at a point held where it was drawn. Three parts: the
chain and its pinned ends (`transport/moving_source.py`, `pin.py`), the drawn outcomes read at them (`surface_event.py`,
`medium.py`), and, for a source along segments, the emission layer (`emission.py`). First derivatives only.

**Why each piece stays.** Each was switched off and measured:

| piece | without it |
|---|---|
| the pin (ends held, not moved with the source) | biased: a rim inside the co-moving ball z 24-49 |
| the taper near the chain's origin | no finite variance (Hill index 1.0-1.2) |
| letting a focused direction go (`FOCUS`) | ANNIE's sd x 1000, IWCD's x 5e4; no finite variance in a mirror sphere |
| the bound on stretched beams (`MAGNIFICATION`) | non-finite derivatives in WCTE, IWCD and ANNIE (Super-K's stay the same) |
| grazing incidence without cancellation (`refract`, `amplitudes`) | an index-matched sphere's columns x 5e4 too large |
| the wall factor (a free path's end near the next wall) | a film toy off by z 90; SBND's cathode x 1 % low, z 5.8 |
| the free path's end in its start surface's frame | per-sensor derivatives of 1e6 in a 25 um film |
| the facet hold near the apex | the score has no mean |
| the anchors, and their divergence | noise x 2600-4500 on Super-K; a toy 6.8 % off |
| the chain's coordinates made orthonormal at each vertex (`regauge`) | overflow after many bounces between convex windows; x 20 errors |
| the live surface re-evaluation | noise and non-finite values |
| the polarisation's and a scatter's own sensitivities | 1-3 % shifts, z 10-17; 0.1 % |
| the pin's guards, scaled inverses | non-finite derivatives on SBND |
| the zero-length rule in opaque films | one run's x derivative off by more than itself |
| the photons' places moving with the crossings | the cathode's film: 0.13 of the true x derivative |
| the chain's place columns times that move's stretch (`Rows.stretch`) | a track through a glass shell: x + 14 %; one that crosses it twice: the wrong sign |
| beam widths summed along the chain's first variables (`pin.spread`) | a track through a 10 um film: d/dbeta 8 % low, 18 % at 1 um |
| no slope at a crossing in the face to sqrt(eps) (`surface_id.live_t`) | NaN for a joint on a glass face met at 3 degrees |
| nothing held at such a crossing, its anchors' divergence still paid (`surface_id.in_face`) | a point 50 um under a sensor: a slope of 1800 +- 130 for -3e-4; SBND's tracks through the cathode: noise variance x 1e6 to 3e7 |

**The taper's radius** is a share of the geometry's size, not a length: 1/1000 for a surface end, 1/100 for a free-path
end (SBND 1 and 10 cm, Super-K 7 and 70 cm). It was 5 cm for both. In a black cube with a flush sensor, slope against
the exact one: 0.18-0.44 in a 5 cm cube, 0.01-0.02 in a 1 cm cube (a point near the middle), and 0.73 in a 1 m cube 2 cm
from the wall and the sensor's rim; with the shares 1.00 at every size from 1 cm to 40 m. The two radii differ because
their costs do. A surface end's ball leaves out the edges inside it, and only a track that crosses a surface needs it
(SBND's cathode, noise variance at 1 mm / 1 cm / 5 cm: 5-12 / 1.2-2 / 1). A free-path end's meets no edge the wall factor
does not hold, and its noise variance falls as 1 / radius: 5 cm to 70 cm takes a factor 8 to 10 off a Super-K point's
in the bulk, and 14 to 15 off a Cherenkov track's across its axis, the slopes unchanged. Not kept: the distance to the nearest
surface (it switches the surface taper off, and a crossing track has no finite variance); a radius from the distance
along the ray (it jumps where the ray passes a structure's outline: a term of its own); the end's distance to the edges
of the face it is on (a sensor flush in a wall is an edge its face does not have).

**A sharp cone** has one direction variable, so its first vertex is held through (place on the segment, azimuth). That
moves the place, so the segments' ends, crossings and joints all carry a flux; half of the photon pairs are rows there
(`CONE_BOUNDARY_SHARE`). The best share and the best draw among the boundaries depend on the derivative's own moments,
which no value of the run carries: both are the minimax choice (at most twice the best one's variance). The two sides
of a joint are a photon pair at common random numbers, so they cancel photon by photon where the steps agree. No joint
is taken as agreeing from its axes: steps of one axis and different speeds have different cones, and a shortcut that
skipped them had 25 times the noise; without it collinear steps are as good as their one segment (0.8-1.1 in noise).

**Crossings in float64.** Whether a joint lies on a face, and on which side, is decided by the float64 navigator, in its
own 64-bit scope, on the host; the photons stay float32. Float32 margins (up to 6 um) placed joints on the wrong side of
SBND's cathode films (x -0.9 %). A face at a joint is told by the volumes on its two sides, not by its code: two
touching bodies' common face has two codes, and comparing codes lost the crossing and its whole term. A row at a face is
its own side's limit, and starts on it as a photon that has just met it does, with the face's code and normal
(`EdgeRow.srf`, `sn`): its float32 place is on either side of the face, and read by its distance alone a row one ulp past
it crossed the face unrefracted (a track through a glass shell: d/dbeta -26 %).

**Focus and stretching.** Both are measured against straight light's width (1 in empty space at any detector size), and
both constants trade bias for noise: nothing derives them. The order of acceptance was Super-K and SBND no worse than
without the rules, the toys exact, everything finite, and only then WCTE, IWCD and ANNIE; so the rules make those finite
and leave WCTE and IWCD noisy (docs/explanation/position-derivatives.md has the numbers). Without the bound Super-K,
WCTE, IWCD and ANNIE give non-finite derivatives.

**Tried and not kept.** A focus measured against the beam's own mean width in all directions: WCTE's sd fell to 15 (from
660) and its slope was 0.933 +- 0.005, but a convex PMT that stretches a beam in one direction then looks like a focus in
the other, and Super-K's sd near the wall rose from 0.7 to 44. A bound on the turn of the ray instead of the width: it
depends on the detector's size (one PMT 15 m away passes 100). Letting stretched paths co-move instead of dropping them:
WCTE's total came out at 1e19. One curved source for a whole track: a track that bends towards its own light focuses it, and
there the pin has no finite variance (8 of 12 SBND muons drawn through 1 mm points fold); straight pieces never do. A different draw among a list's joints: the noise is the number of joints whose sides disagree (it saturates by a
turn of 1e-4 rad), not their allocation.

**Revisit.** The shadow term (an edge passed between two vertices): a design exists outside this tree. Positions under
`jax.jit`: the walk's output has a data-dependent size, so it needs a fixed room per segment and a host callback.

# Known limits

Measured limits of lumen: where a value or a derivative is less accurate than float32 suggests, with the toy that
shows it and the reason it is accepted.

## The absorbing Fresnel reflectance's derivative in the absorption index, at small index

**What.** The reflectance R of a surface into an absorbing medium nr + i nk (a complex-index photocathode, a metal
read from REALRINDEX and IMAGINARYRINDEX) has a float32 derivative dR/dnk that is off by up to a few per cent where
nk is below about 1e-5, near the critical angle (n1 > nr), and at grazing incidence onto an index-matched absorber.
The value R itself is accurate to float32 there.

**Why.** The transmitted cosine squared, 1 - (n1 / n2)^2 (1 - cos_i^2), cancels from order 1 to order nk in those
regions, and the derivative goes as one over its square root. In complex64 its real part keeps an absolute rounding
error of about 1e-7, so at nk = 1e-6 its relative error is a few per cent. No rearrangement of the formula helps:
(nr^2 - n1^2) + n1^2 cos_i^2 cancels at the critical angle from the float32 inputs themselves. Away from those
regions the derivative is accurate to 1e-3 for every nk. At grazing incidence the derivative also goes to 0 as R goes
to 1, so its float32 value is an absolute ~1e-7 against a float64 ~1e-16: harmless.

**How large.** Away from grazing incidence, at nk = 1e-6 the largest error is 6 %, at 1e-5 0.4 %, and from 1e-4 up
below 1e-3. The measurement is in [the developer notes on validation](../dev/validation.md#the-absorbing-fresnel-derivative).

**Who is affected.** None of the public detectors (SK, WCTE, ANNIE, SBND, MicroBooNE) has a complex-index surface. A
detector with a photocathode or metal of nk below 1e-4 should not differentiate nk near the critical angle.

## A full detector on the CPU

Without a GPU, lumen compiles the photon loop for the CPU with the system C++ compiler and OpenMP (tallymap's CPU
target). A full detector is usable there; it needs a C++ compiler with OpenMP (g++), and its speed depends on the
number of cores. Measured on SBND (312 sensors), a 128 nm point source and 2^18 photons, forward only, lumen with
tallymap 0.9.3 (the detector converted in the same cache beforehand):

| | 48 cores of an AMD EPYC 7713 | one NVIDIA A100-SXM4-40GB |
|---|---|---|
| first process, empty compile caches: load + first `simulate` | 4 s + 54 s | 6 s + 49 s |
| a later process, caches kept: load + first `simulate` | 4 s + 15 s | 7 s + 17 s |
| each further `simulate` | 0.7-1.2 s | 0.26-0.32 s |

The CPU's results agree with the GPU's within the Monte Carlo error, not bit for bit (the physics tier's
`test_cpu_target.py` checks it on a toy, forward and jvp, on every GPU run). Measured with tallymap 0.7.0 on SBND and Super-Kamiokande, 16
independent seeds of 65,536 photons on each side, the totals of the arrivals and of three derivatives differ by at most
1.1 standard errors, and 20 sensor groups give chi2/ndf at most 21.5/20. Larger photon counts, reverse-mode
derivatives and detectors with tens of thousands of sensors were not timed on the CPU.

`backend="xla"` is tallymap's plain-JAX backend, which needs no compiler: on it, building and compiling SBND's loop
took over 30 minutes before the first photon ran. Use it for toys and tests only.

## A NaN in the exact sums

The photon loop's sums are exact: each cell is the correctly rounded float32 of the exact sum of what was added to it,
in the value, every tangent and the reverse cotangents, whatever the order. A cell is exact or NaN: a non-finite value
added to it (a quantity singular at the point, its derivative first), or a sum beyond the accumulator's top (about
2^166), makes it NaN, and `Light.health.nonfinite` counts such cells (under `jax.jit` too). On the `jax.grad` /
`jax.linearize` path the derivative's sums run after `simulate` returns, so their NaN cells show only in the
derivative: check a gradient with `jnp.isfinite`. The chunks' results are still added in float32 (several chunks:
`samples` above `chunk`), so a run of several chunks differs from one launch by up to about 3e-7 of a cell.
The default `chunk` is sized from the device's memory, so the same run on devices of different memory differs at that
level (pass `chunk` to fix it).

**Who is affected.** A derivative at a point where the quantity is singular; a comparison of runs with different chunk
sizes, or with the default chunk on devices of different memory, at the 1e-7 level.

## jax_enable_x64

Every result is bitwise reproducible for a given `jax_enable_x64` setting, and turning it on changes no photon: the
photon loop and the exact sums are float32 either way. Measured on SK and SBND (2048 photons, the CUDA backend, x64
off vs on): every histogram, the arrivals and their errors, the forward and reverse derivatives in ABSLENGTH and
RAYLEIGH are bit for bit the same. The one difference is a group's `pe_error`, which follows the dtype of the sensor
values it is weighted by: float64 under x64 (the value sets' tables are float64), equal to the float32 one within 1.4e-7
relative (its rounding).

**Who is affected.** Code comparing `pe_error` arrays across the two settings bit for bit, or expecting float32. A
detector loaded with `precision="float64"` needs the setting on (`lumen.load` refuses it otherwise); with it on, a
float32 detector's photons are unchanged (NEXT-100, measured).

## The roulette's ε

A photon's weight is the number of real photons it stands for: its source's photons over the Monte Carlo samples, 1
when each sample is one real photon. As it reflects and is absorbed in part, lumen carries that weight down rather than
ending the photon. Below weight ε it stops carrying a fractional weight and plays Geant4's survive-or-absorb lottery:
it survives with probability (its weight) / ε and then carries weight ε, else it is absorbed (`Controls.roulette`;
the only way a weight ends a photon). With photons of weight 1, ε = 1 is analog transport, as Geant4 does it, and
ε → 0 is fully weighted. The test reads the weight itself, not its share of the start weight: a photon that starts
above 1 (more real photons than samples) is weighted until its weight falls below ε, whatever ε. The weight the
lottery reads is the reference weight (the weight had the live values been the reference: `simulate(reference=)`, by
default the run's own values). The result is unbiased at any ε > 0, for the light and its derivatives; ε trades run
time against noise. The default is 0.01. Deciding on the reference weight keeps the decision out of
the live values: with the reference fixed, the light at a seed is a smooth function of them, so a fixed-reference
finite difference is the derivative `simulate` gives, at the same ε. One ε then serves values, derivatives, fits and
checks.

Among rules that look at the weight alone, p = w / ε is the most efficient form (variance × time), and the best ε for
a quantity q satisfies ε² = v / (τ ȳ): v is q's variance per photon, τ the mean vertices per photon, and ȳ the second
moment per unit weight² of the steps the roulette acts on. In words: at the best ε, the share of q's second moment
made below ε equals the share of the vertices spent there. That depends on the detector and on the quantity, so no
constant is best everywhere. ε is a run knob, not a detector property: the default, 0.01 (`lumen.Controls().roulette`),
is the same for every detector, at or below every detector's best ε for derivatives in the table below. Measured
with lumen 0.2 (2^21 photons drawn from each detector's validation photons, 2^22 for SK; efficiency the worst of the
per-sensor median, 10th percentile, lowest-occupancy decile and total), the best ε per detector:

| detector | value: best ε | derivatives: best ε | the derivative that binds |
|---|---|---|---|
| SK | 0.5 | 0.05 | the black sheet's REFLECTIVITY |
| WCTE | 0.5 | 0.03 | the black sheet's REFLECTIVITY |
| ANNIE | 1 | 0.15-0.2 | the cathode glass's REFLECTIVITY |
| SBND | 0.3 | 0.02 | a steel surface's REFLECTIVITY |
| MicroBooNE | 0.5 | 0.3 | LAr ABSLENGTH (no surface key) |

A surface-reflectivity derivative wants a lower ε where its light is carried at low weight (the reflection off a
mostly absorbing surface: SK, WCTE, SBND); the value wants a higher one. Where a run is long and far from its best, set
`controls=lumen.Controls(roulette=...)`; keep the same value for the runs you compare (a finite difference, a fit's
values and its gradient).

**Who is affected.** Run time and noise only.

## Derivatives in the source position

A derivative that moves where the light starts (a source's position or direction, a photon list's positions,
directions or wavelengths, a source function's parameter declared `method="moving_paths"`) is not available in this
version: a tangent on one raises `GradientNotAvailable` (`... moves where the light starts: a source-position derivative
is not available in this version`). Moving the source with the random numbers fixed moves every light path, and the
plain derivative of a Monte Carlo sample misses the terms where a sliding path crosses an edge (a sensor's rim, a
shadow, the switch between scattering first and reaching a wall first). Use a finite difference of runs at the two
positions with the same seed. A wavelength derivative (`source/lam` of a `Point`, and RINDEX) is refused for the same
reason: a refraction vertex slides as the index changes (in a slab toy a pathwise derivative missed 19 % of the
wavelength derivative, from paths carrying 4 % of the light).

## A reference far from the live values

Every random choice is drawn at the reference values and weighted to the live ones (`simulate(reference=)`; by
default the reference is the run's own values, where none of this applies). The weight is unbiased wherever the
reference draw can reach every outcome the live values can. Where a parameter can zero a probability, lumen's one
defensive mixture covers it (`DEFENSIVE_SHARE` of the draws from a covering density). Three cases are covered only
near the reference, so a run whose live values move far from a held reference needs a reference closer to them:

- **GLISUR polish moved down (a wider facet ball).** The facet is drawn from the reference ball, mixed with its shell
  (radius 1 - polish at the reference). That covers the derivative at the reference, but not facets outside the
  reference ball that a smaller live polish reaches.
- **A photocathode's straight share with only its complex index keyed.** Where the reflectance from (nr, nk) reaches
  1 (no absorption, total reflection), the straight share is 0 at the reference and not covered. It is covered
  whenever TRANSMITTANCE or the efficiency is keyed too.
- **A unified facet width much larger than the reference's.** The float32 tilt draw reaches at most about 5.8 times
  the reference width, so a much wider live lobe is not reached.

A fit that moves such a value far should redraw at the new values (a reference per iteration, the default).

A `@lumen.source` function with parameters draws its photons at their live values, never at a reference's, so its
draw cannot be held fixed: `simulate(..., reference=)` with such a source is refused (`ValueError: source <name>: a
function source draws its photons at its parameters' live values, so a reference= would not hold its draw fixed`).
Run it without `reference=`. A function source without parameters, and every built-in source, takes a reference.

## A step dump's derivative in a step's own deposit

A step dump (`ScintillationSteps`, `CherenkovSteps`, an event's steps) chooses the step each photon comes from in
proportion to the steps' light at the reference. A step of reference light 0 because its `edep`, charge or length is 0
is never drawn, so the derivative of the light at it is 0. That is right for a derivative in a light yield, a Birks
parameter or a charge (q^2 has slope 0 at q = 0), but a tangent on that step's own `edep` has a slope that is not 0,
and lumen gives 0 for it. Steps dark only because they are below the Cherenkov threshold are covered (a share of the
draws is kept for them). To differentiate in a step's deposit, give it a small positive `edep` at the reference.

## A complex-index reflector's polarisation

**What.** A complex-index reflector (dielectric_metal with REALRINDEX and IMAGINARYRINDEX and no REFLECTIVITY, a
photocathode) reflects as much light as Geant4's (lumen's reflectance against Geant4's GetReflectivity: within 5.5e-7,
in float32, over 300 random incidences, indices and states), but leaves the photon in another polarisation: lumen
applies Fresnel's complex amplitudes r_s and r_p to the photon's state, Geant4's polished DielectricMetal the perfect
mirror's. At n1 = 1.47 onto 2.9 + 1.6i at 50 deg the s share of the reflected light is 0.802 in lumen against 0.651
in Geant4.

**Why.** lumen's state is the one Fresnel's equations give for a metal, and Geant4 does not apply one rule itself (its
unified non-polished branch projects the state onto TE or TM). This is a deliberate departure from Geant4
([decision 31](../dev/decisions.md)).

**How large.** Averaged over the orientation of the next surface the light is the same. At a next surface parallel
to the reflector (a cathode behind a window) the next reflection is 23 to 29 % (relative) higher in lumen.

**Who is affected.** None of the shipped detectors has a complex-index surface.

## Light lost where an opaque volume overlaps a transparent one

**What.** Where a volume of a medium without RINDEX (steel, say) overlaps a transparent one, a photon leaving the
transparent volume at a point the opaque one holds is located in the opaque one, as Geant4's navigator does, and its
skin surface reflects or absorbs it. A reflected photon is then inside the opaque volume (Geant4 keeps a reflected
photon in the volume it was located in), travels through it and leaves it with no surface between a medium without
RINDEX and the next: lumen counts its weight as `lost` in `Light.health`. Stock Geant4 kills the same photon there
(G4OpBoundaryProcess, NoRINDEX: 10.7.4 `G4OpBoundaryProcess.cc` lines 260-286), so the light is the same as
Geant4's; the cause is the detector's overlap. Where the two volumes only touch, the step back has zero length:
Geant4 continues the photon (StepTooSmall, lines 189-195, tested before NoRINDEX), and so does lumen.

**Measured** (toys against Geant4 10.7.4, 2e5 photons each: glass with a polished R = 1 steel reflector touching or
overlapping it): touching plane, cylinder and sphere faces and a 1 um water gap lose nothing in either code
(lumen / Geant4 0.9993-1.0009); a 0.1 mm and a 1 um overlap lose 0.63 of the light in both (lumen / Geant4
1.0011-1.0048, |z| < 1.1).

**The limit.** An overlap thinner than lumen's float32 band (about 1e-6 of the coordinates: 0.1 um at 0.1 m; 1 nm in
float64, `lumen.load(..., precision="float64")`) reads as touching: lumen continues the photon where stock Geant4 kills it (a 1 nm overlap: lumen 1.78 times Geant4 on the toy).
Such an overlap is a geometry defect; `lumen.compare.geometry` and Geant4's overlap check find it.

**Who is affected.** Overlapping siblings no longer lose light this way: the region they share has one owner (the
next section), so MicroBooNE's end caps, which overlap its TPC, are entered at their own face (65,536 photons from
its active volume: a lost weight of 1.5 before, 0 since). What remains is a volume protruding from its mother, or a
mesh. Measured on 2^18 of the shipped detectors' test photons (one seed, before ownership): 3.2 on ANNIE (its LAPPDs overlap the tessellated frame: a photon leaving an LAPPD is inside the frame, which
holds no point, so the next crossing leaves the frame's medium). On a collaboration detector with 43,212 PMTs (a point
at the centre, 420 nm, 2^20 samples) 1.0e-4 of the emitted weight is lost this way, on steps of 1e-5 to 1e-1 m inside
the opaque volume: real overlaps, which stock Geant4 kills too. `lumen.diagnostics.Trace` shows the pair of volumes
for a lost photon (docs/reference/errors.md, Health).

## Light started inside a mesh

A tessellated solid is tracked as an opaque surface and holds no point. A photon a source starts inside one (`Point`,
`FromArrays`, a custom source) is placed in the volume around it and meets the mesh's faces from inside; Geant4 absorbs
it in the solid. Start no light there. A step source in the mesh's material is refused when the material is bound
opaque.

## Thin layers

**What.** The navigator decides at a face within its band, 8 ulps of its precision at a coordinate scale
(`lumen.rules.navigation.band`). In float32, the default, the band at a decision is that of the photon's ray: its
start's largest coordinate plus the distance travelled, 9.5e-7 per metre. A face within the on-face tolerance (`K_ON`,
4 bands) of the photon is taken for the face it sits on, so a layer thinner than that where it sits can be stepped
over: the photon is located past it, or bounces between its faces in zero-length steps until the stuck rule pushes it
through, and nothing in it (a WLS shift, its absorption) happens. Whether a given photon steps over it depends on its
path. In float64 the band is its 1 nm floor at any detector scale, so layers down to tens of nm are tracked.

**The rule.** A detector whose light matters inside a layer float32 cannot resolve is float64 by default. At
conversion, each WLS (WLSABSLENGTH) or sensor volume's solid, whatever its type, gets a float64 chord census
(`lumen.geometry.walls`: the median over fixed-seed chords of the wall crossed perpendicular to the entry face). A wall
below float32's contact tolerance where the volume is placed (`K_ON` bands at its largest coordinate) writes the
detector file with precision "float64" and a report line naming the volumes (`lumen.build.import_rules.thin_layers`).
`lumen.load` uses it and refuses `precision="float32"`. A recipe may state float64 too
(`Recipe(..., precision="float64")`).

**Measured.** No released family detector is switched (thinnest WLS or sensor wall over the contact tolerance: SBND's
CPA TPB 1.27, MicroBooNE 51.8, Hyper-K OD's WLS plate 54.4, the WC PMTs' interiors 70 and up); NEXT-100 is (its
TPB coatings). NEXT-100 in float64 agrees with Geant4 11.3.0 (its own GDML) per source and sensor group.
The NEXT toy (1 um shifting TPB, 1.7 to 2.1 float32 bands where it sits) in float64: 0.994 +- 0.007 at the
PMT, 0.999 +- 0.024 at the SiPMs; forced to float32 it is 1.89 and 2.07 (the light of the coating is lost). The
toy's other cases, which shift nothing, agree at both precisions. Sub-band layers that are not WLS or sensors (the
43 nm SilGel of IWCD's mPMTs on blacksheet, WCTE's 61 nm plastic, SBND's 0.5 um field-cage gaps, a 1.2 nm water gap in
Hyper-K) change no validated observable: float64 against float32 at 2^22 photons, at most 0.2 sigma in total charge
and 1.3 sigma on any sensor, and the family charge checks agree to 3e-5.

**The cost of float64.** 1.96 to 4.1 times float32's time on an A100 (2^20 photons: Super-K 1.96, Hyper-K 2.28, WCTE
2.2, IWCD 2.1, SBND 2.5, MicroBooNE 4.1), most of it the navigator (2.3 to 3.0 times on its own, its registers and local
memory lowering the occupancy). ANNIE in float64 is far slower at large runs (1.3 s at 2^16 photons, 80 s at 2^18, 570 s
at 2^20, against 0.5 and 3.1 s in float32): a defect, not the cost of the precision; ANNIE is float32.

**The origin.** The band is relative to the absolute coordinate, so whether two volumes touch (the contact tolerance of
`lumen.geometry.ownership`) and whether a layer is resolved depend on where the world's origin is: the band at a volume grows in proportion to its
distance from the origin. The conversion's rule reads the volumes'
own coordinates, so a detector far from its origin is switched to float64 sooner. In float64 the 1 nm floor dominates
below 5.6e5 m: no detector depends on its origin.

**The stuck push's residual.** `light.health.pushed` is the weight the stuck rule pushed past two faces closer than the
navigator resolves; it counts only the photons that bounce in such a layer, not those located past it, so it
understates what the layer misses. In float32 the released detectors push, per photon of a centre source at 2^20
photons: IWCD 7.8e-6, ANNIE 8.5e-6, WCTE 5.4e-7, Hyper-K 2.8e-7 (and loses 2.7e-7), Super-K, SBND and MicroBooNE 0; all
are layers that are not WLS or sensors. A push of 8 bands then a fresh locate can step
over a layer thinner than 8 bands; where light matters in such a layer the detector is float64.

## A time readout at values other than the run's

A run weights each deposit of its time histogram by the acceptance of the values it is given
(`Histograms.acceptance`), and the readout scales each sensor's time histogram by efficiency x R,
R = 1 + sum_c Q_c (a_c - b_c) / sum_c Q_c b_c (`lumen.readout.detection.time_scale`: Q the charge histogram, a the
acceptance per charge cell at the readout's values, b the run's). At the run's own values R is 1: the masses are
efficiency x the time histogram, exact at a sensor of zero light too.

**The limit.** Reading the same light at other acceptance tables is exact for an efficiency change, for one table scaled
uniformly, or where every charge cell's time shape is the sensor's; otherwise the time shape is off by its covariance
with a / b over the sensor's charge cells (each sensor's total stays exact). At a sensor of zero light, and in an
overflow cell of zero light, a derivative taken there is 0. Simulate at the values read for an exact time readout.

## The hit likelihood's windows that are not recorded

Between hits, `hits_nll` takes the probability that no window is recorded, a window below threshold still holding its
length (`lumen.readout.hits`, the module docstring): exact in the light and the dark counts, a trapezoid rule on the
gate's bins in the windows not recorded.

**Measured** (SK, sensors of 0.07 to 24 photoelectrons over the 1200 ns gate, against the delay equation solved on a
grid 4 and 8 times finer): -log P within 4e-6 up to 1 photoelectron, 2e-4 up to 5, 2e-3 at 24 (where P is 1e-8). One
photoelectron's probability of not being recorded is the integral of its own charge density: within 3e-8 of a float64
quadrature on SK, SBND and toy sets.

**The limits.** A window of two or more photoelectrons takes their charges on the lattice, an error of second order in
`charge_step_pe`: 3-5e-5 for two photoelectrons on SK (step 0.022 pe). A derivative in the charge noise at noise 0 is
taken as 0. The gate opens with no window open: light and dark counts before it hold none. A window length far below
the node spacing (but not 0, which is exact) is not resolved.

## The hit likelihood's charge density

**What.** `hits_nll`'s charge density f(q | m) is v0.2's lattice model (the SPE's masses on the charge lattice of
`charge_step_pe` cells and length L, the threshold, the noise, a linear read) evaluated at each hit's q: the window
of one photoelectron from the SPE's masses at q, the windows of 2 or more as one float32 transform per hit,
exponentially tilted to q and read at q mod L. `hits_charge_error` returns each hit's log f and a bound on its error
(the lattice's other images, the transforms' round-off, the read's rounding). Four limits remain:

- **The bound is a worst case.** It is rigorous (Chernoff on the images, the FFT's norm bound) but far above the error
  in the tails, where the tilted window is wide: measured against a float64 direct sum, SK (L = 179 pe) is within
  6e-5 nats where the bound is below 0.01; the bound passes 0.01 from 40 to 60 pe at m = 0.001 to 100 and is inf
  from 77 to 104 pe at m <= 10 (236 pe at m = 100), where the error is up to 0.09 nats at q = 300 pe. WCTE and
  Hyper-K R14374 (the same L) are within 3.2e-4 nats to q = 300 pe for m <= 500 (WCTE 1.4e-3 at m = 1000), with the
  bound at 0.01 from 40 to 110 pe and inf from 271 to 381 pe at m <= 10 (WCTE; Hyper-K none to 600 pe). A hit whose
  bound is inf needs a larger `charge_max_pe`.
- **float32 rounding inside the threshold is not in the bound.** A threshold polynomial with large cancelling
  coefficients (the water Cherenkov sets': up to 2.5e3) is 1e-5 to 2e-4 off in float32 near its limit, and log f
  there by up to 5e-5 nats. Without noise the window of one is the SPE's density at q: SBND X-ARAPUCA is within
  3.5e-6 nats of the float64 density over its peak and 9.4e-5 at 4 pe (log f = -450), ANNIE R7081 within 6.7e-7.
- **The noise is the discrete Gaussian to its float32 eps point.** Its reach in cells comes from the value set's
  `charge_noise_pe` (sqrt(2 ln(1 / eps32)) widths, normalised there): past a window of one's support and that reach
  (a sensor without a window, m = 0) f is 0 and log f -inf; a fitted noise well above the value set's is cut at
  fewer widths, and a value set without noise has none (its window of one the SPE's density, not the lattice's).
- **The derivative in a gauss_exp SPE's fraction at 0 can pass float32's range.** It is e^(le - lg) - 1 (the
  exponential part's density over the Gaussian's): e^178 at 3 pe on SBND's SPE. lumen gives float32's largest there.
- **An SPE form without bounded support (gauss_exp) is cut at the lattice's ends** in the windows of 2 or more, and
  the bound does not count the cut (the window of one is its masses at q, however far). No shipped set has one with a
  window: SBND's gauss_exp sets have none (m = 0). A table is held whole: a table past `charge_max_pe` is refused.
- **Cross-talk is one extra SPE charge at most, and a table's is the lattice's.** With `crosstalk` p a
  photoelectron's charge is S + S with probability p, never three or more. On the lattice a table's S * S is its cell
  masses convolved (as a window of two photoelectrons is), not the masses of the continuous S * S on the cells; without
  noise, at q itself, it is the continuous density. gauss_exp's S * S is in closed form in both.

**The limit.** A hit whose bound is inf, or a gauss_exp SPE in a window, can carry an error of up to about 0.1 nats
in log f; elsewhere the measured error is below 3e-4 nats.

## The comparisons' test at a loose level with fewer seeds than outputs

**What.** `stats.mean_test` refers the largest |score| over its outputs to the largest |N(0, R)|, R the outputs'
correlation estimated from the seeds. With K seeds R has rank at most K - 1: when the outputs are more than that and
nearly independent, the simulated null is the largest of fewer effective normals than the outputs hold, so the test
rejects slightly more often than its level.

**Measured** (paired; size over the level, 6000 runs at 0.05, 40000 at 0.00135): independent outputs, 16 seeds x 42
outputs: 1.16 (+-0.06) at 0.05, 0.72 (+-0.14) at 0.00135; 64 x 42: 1.07 and 0.76. The unit test's layout (20 groups' Q
and Tw, nearly the same light, and the totals), 16 x 42: 1.04 and 0.96; 64 x 42: 0.96 and 0.67.

**The limit.** Only at loose levels: at the gates' levels (ALPHA / tests, at most 0.00135) the measured size is at
most the level. Sidak's bound, valid for any correlation, needs no estimate of R but
counts a group's Q and Tw twice (0.33 to 0.50 of the level on that layout); refusing seeds <= outputs would refuse the
gradient check's value test (16 seeds x 42 outputs) and the MC gate (16 x 21). Neither is taken.

## Overlapping or protruding placements: a point has one owner

**What.** Geant4 takes sibling volumes as disjoint and daughters as inside their mothers; where a detector's geometry
breaks either, Geant4's result depends on the order of the placements and on where the photon came from (a photon in
one sibling never sees the other). lumen gives every point one owner instead: descending from the world, at each level
a sibling proved to lie inside the other (from the solids' parameters) owns the region they share, else the one placed
first, with its daughters, and a daughter ends at its mother's boundary. A tessellated solid follows
the same rule. A contact (a face shared within the float32 tolerance) is neither an overlap nor a protrusion. The
conversion's report names each overlapping family with its owner and each daughter kept inside its mother, and warns
(`PlacementWarning`); the geometry is kept as written. There lumen differs from Geant4 run on that GDML, and agrees
with Geant4 run on the GDML `lumen.compare.ownership.export` writes, which says the same in Geant4's terms (a
non-owner less its owners, a protruding daughter within its mother).

**Who is affected.** MicroBooNE's public GDML places its three wire planes as siblings of `volTPCActive`, inside it
but for 1 mm at each end in z: the planes own that region, so their 8,254 wires are seen from the active volume. Of
100,000 rays uniform in `volTPCActive`, isotropic, 4,501 meet a wire first (a wire solid lies before Geant4's first
opaque volume on 4,503 of the same rays), and the light reaching the PMTs from the charge check's five 128 nm sources
falls by 21 %. So lumen differs from Geant4 on MicroBooNE's own GDML (`microboonev12.gdml`) by 0.792 in charge; the
charge check gates against Geant4 on the overlap-free GDML, where it agrees, and reports Geant4 on the two files, which
differ by the same 0.792 (validation.md, References). The geometry check likewise gates on the export (every point in
the detector volume agrees) and reports the original, where the planes' points are Titanium for lumen and LAr for
Geant4. The PMT lens owns the coincident underside, and each PMT's volume its overlap with a light-guide paddle.
(The ray counts and Geant4 10.7.4's CheckOverlaps, which found nothing on the overlap-free GDML, with lumen's first
volume on 99,994 of 100,000 rays from the TPC's box, were measured on `microboone.gdml`, the file lumen-tpc shipped
before 0.2.4, whose TPC is the same.) SBND's ullage owns its overlap with the field cage. ANNIE's holders, LAPPDs and two black sheets
own their overlaps with the tessellated frame (CheckOverlaps: nothing on the export; 99,995 of 100,000 rays through
the frame region agree).

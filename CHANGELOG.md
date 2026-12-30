# Changelog

Changes a user of lumen can see, newest first. Each entry says what changed, what an old file, key or script does
now, and what to do.

## Unreleased

### Added

- **Source-position derivatives, back** (docs/explanation/position-derivatives.md; docs/dev/decisions.md, 34). A tangent
  on a value that moves where the light starts is a derivative for the isotropic `Point`, the scintillation sources and
  the Cherenkov sources (position, direction, length, speeds). It was `GradientNotAvailable`, which a beam, `FromArrays`
  and source functions still raise. First derivatives only, and for a source along segments not under `jax.jit`. The
  shadow of a structure on a sensor is left out: that page gives its measured size. A value run's light
  moves only as the next section says; the light returned by a run with a position tangent has a value run's
  expectation, not its bits.
- **`lumen.sources.StoppingTrack`**, with its `RangeTable`: the Cherenkov light of a charge that slows down and stops, its
  speed, cone angle and light changing continuously along it; straight, or bent (one direction per equal piece);
  differentiable in start, direction (each piece's) and energy.
- `health.unheld`: the detected light whose position derivative is not followed to its end, because curved surfaces
  stretched its beam. It is 0 to 5 % in Super-K, where it is harmless, and 5 % in WCTE and IWCD, whose position
  derivatives are finite but too noisy to fit with: use differences of runs there.

### Results that change

- **`CherenkovSteps` with `reference=` draws a photon's place along its step at the reference speeds**, as every other
  random choice, and weights it to the live ones: a difference of runs at one reference keeps its photons. Without a
  reference the photons are the same (on a GPU to the last bits).
- **Refraction and Fresnel shares at grazing incidence** are formed without a cancellation in float32, and two indices
  within `INDEX_MATCH` of each other count as equal. The light is not the same bit for bit: with 2^20 photons of point
  sources, the summed light moves by up to 1e-4 of itself in SBND, 8e-5 in Hyper-K's outer detector, 6e-5 in WCTE, 4e-5
  in IWCD, 1e-5 in ANNIE, 3e-6 in Hyper-K's inner detector and 1e-6 in Super-K, either way, where a run's own error is
  7e-4 to 3e-3; MicroBooNE, ICARUS and the DUNE detectors do not move. A photon that takes another path changes single
  sensors by up to 1.5 % of the brightest one's light (IWCD). Derivatives of light that enters an index-matched surface
  at grazing incidence were wrong by up to 5e4.

- **`hits_nll` and `expected_hits.p_hit`: a window that is not recorded holds its length.** The probability of no
  recorded hit in an interval is exact (`lumen.readout.hits`, the module docstring); it was exp(-Lambda_r), which took
  the time of a window below threshold as free. Super-K (window 200 ns, 26 % of single photoelectrons not recorded)
  moves: hit likelihoods, `p_hit` and fits on them (the old law puts a fitted energy 0.4 to 0.5 standard errors low).
  Its derivatives are finite at a hit just before a light onset, where the old recorded share was a ratio of cancelling
  node masses (curvatures to -5e11 from one hit; 26 to 94 % of toy fits did not converge, now none of 3000). Unchanged
  where every window is recorded or the window is 0. `lumen.readout.hits.record_probability` is gone.

- **`expected_hits.recorded`, `p_hit` and `hits_nll`: the exact probability that one photoelectron is recorded.** It was
  read from the charge lattice, which dropped the whole cell centred on charge 0 instead of its negative half: SBND's
  PMTs 0.9818 for 0.9916, so the likelihood expected 1 % too few hits and a fitted energy came out 0.8 to 1.1 % high. It
  is now the integral of the photoelectron's own charge density. Super-K moves by 6e-5. The density of a measured
  charge between 0 and one lattice step no longer falls to 0.

- **`lumen.readout.sample` places a photoelectron in its time bin by the expected light inside the bin.** It placed it
  uniformly, so pseudo-data disagreed with the likelihood within a bin (Super-K, 0.44 ns bins: a fitted start time moved
  by -0.05 of its error). Only sampled data changes. A seed can give another event than 0.2.5 did, of the same expected
  light: the density's rounding changed too (the time scale, below), which moves the random stream where bins are empty
  and there are no dark counts. An event takes 15 more evaluations of the density.

- **A rough (GLISUR) facet keeps the light its support test dropped.** The facet is carried with the variables it was
  drawn on (`lumen.surfaces.facets.Drawn`); a test on rounded directions gave some facets inside the support the weight
  0. Values rise by about 1e-5 where light meets such a surface (SBND's steel). A detector without a GLISUR surface
  keeps its values. A facet path's `visit` takes the drawn facet as a fourth argument.

- **A timed group's expected light is linear in the run's tallies.** The time histogram's scale is efficiency x a ratio
  that is 1 at the run's values (`lumen.readout.detection.time_scale`, `Histograms.acceptance`); it was a ratio of two
  tallies, 0 / 0 at an unlit sensor, which biased a derivative at few photons. Values at the run's own parameters agree
  to float32 rounding; at tables changed after the run the time shape is approximate, as it was (known limits, "A time
  readout at values other than the run's").

### Fixed

- **A derivative of many columns at once (`jax.jacfwd`) is planned within the memory.** The run counted the values, not
  the tangents' columns, and asked for several times the device's memory (Super-K's timed hits, 13 columns: 21 GB of an
  11 GB card). It now holds the values once and each column's arrays beside them, in launches that fit (those 13
  columns: a peak of 4.3 GB), or raises `MemoryError` naming the bytes when the columns' own arrays do not: then take
  fewer columns at a time.
- **A NaN derivative of a timed group's expected light.** An overflow cell (light past the last time node) holding only
  a cubic split's tiny signed share (about 1e-35 of a photoelectron) made the derivative of its mean time infinite
  (the quotient rule squared it to 0 in float32) and every bin of that sensor NaN: 83 of 192 SBND runs, on which
  `lumen.tools.fit` stopped with a `ValueError`. The derivative is now formed without the division
  (`lumen.readout.detection.at_mean_time`), for the density and the expected hits; `Light.mean_arrival_time`'s too.
  Values are unchanged.

## 0.2.5 - 2026-12-07

Every change marked **Breaking** removes or changes public API: code, environments or manifests that use it stop
working and must change as each entry says.

### Removed

- **Downloaded reference data.** lumen and its detector packages download nothing: every Geant4 and WCSim reference
  is built locally from its recipe in the lumen-sim image (`python -m lumen.compare reference build`,
  docs/howto/references.md), and the one reference no recipe makes is a product marked `"user_supplied"`, which its
  user makes into `<store>/<id>/`. Removed with the download path:
  - **Breaking:** `lumen.compare.references.fetch` (a product's release asset fetched into the store) and the sha256
    check of a product's files in the store. `references.product` stays: it now returns a recipe's build or a
    user-supplied product's directory, raising `ReferenceUnavailableError` when it is not there. Build the reference
    instead of fetching it;
  - **Breaking:** the `LUMEN_ASSETS` environment variable and `lumen._env.assets_url` (a mirror of the release
    assets). Setting `LUMEN_ASSETS` now does nothing; unset it;
  - **Breaking:** `tools/release_assets.py` (packed a manifest's products into release assets);
  - **Breaking:** the `references` argument of `lumen.inputs.package`: a conversion's inputs are the files a package
    ships or records, never a file of a reference product. Write `inputs.package(GDML_DIR)` (was
    `inputs.package(REFERENCES, GDML_DIR)`); lumen-wc and lumen-tpc 0.2.4 call the old form, so they need their own
    release that follows this one;
  - **Breaking:** a geometry check entry's `reference` and `gdml` keys (the GDML of a product): the check probes the
    GDML the package converts.

- **Breaking: a manifest product with a `url`, or not marked `"user_supplied"`, is refused at load**
  (`ReferenceStoreError`), not ignored. Build that reference from a recipe instead, or mark it user-supplied and make
  it yourself. lumen-wc and lumen-tpc 0.2.4's manifests carry such products, so this lumen refuses them.

### Documentation

- docs/explanation/validation.md and docs/dev/architecture.md no longer describe ANNIE's WCSim cross-check as run:
  lumen-wc dropped it (lumen-sim holds no Geant4 10.1.3). The measurement it rested on (WCSim on Geant4 10.1.3 loses
  7 to 8 % of the light at ANNIE's inner-structure frame) stands.

## 0.2.4 - 2026-12-04

### Results that change

- **A table time spread is split linearly, on nodes at a sixteenth of its bin; `sample` reads SBND's X-ARAPUCAs.**
  Each time-spread form now states the split whose error bound holds for it (`Grid.split`): Gaussian and EMG keep
  the four-node cubic Lagrange split at sigma / 4 (unchanged: PMT and water Cherenkov groups give the same bits); a
  `table` spread (uniform within bins) takes the two-node linear split, whose shares are never negative, in the time
  histogram and in its group's delay taps alike, on nodes at a sixteenth of its narrowest bin (`TableTTS.min_width`;
  it was one node per bin). The cubic split overshot a table's steps into negative node mass: SBND's X-ARAPUCA
  expected densities went up to 3.6e-3 of their light negative, and `lumen.readout.sample` refused both groups.
  Their hit likelihood moves: at one node per bin it was 15 to 550 off its value on a grid 64 times finer (events of
  6,000 to 20,000 hits), now within 0.8; their time histograms are 16 times longer (0.081 GB for SBND's flash). Only
  SBND's X-ARAPUCA sets ship a table spread; a value set of your own with one changes the same way.
  (docs/dev/decisions.md, 33.)

- **A run's memory has one plan.** Photons per launch, record slots, readout blocks and a readout stage's blocks of
  rows now come from one read of the free bytes per run (`lumen._memory`). A CPU run's launch may take all of the
  host's free bytes (it took half): CPU runs near their limit run in fewer, larger launches. A GPU run is planned at
  half its pool's free bytes as before, but a readout stage now states its rows for a derivative, so its blocks can
  be half as large. A run that fits one launch gives the same bits as 0.2.3; a run split differently into launches or
  blocks sums its float32 records in a different order (differences at float32 rounding).
- **`hits_nll`'s charge density is the lattice model at each hit's charge, without a grid top, a Gaussian switch or
  a floor.** v0.2.3 read f(q | m) from one float32 FFT per hit on the value set's charge grid: below about 1e-8 of a
  window's peak it was round-off (log f -17 to -24, or the 1e-30 floor, -69.1: WCTE at m = 0.5, q = 100 pe gave
  -18.3 against -174.4), a charge above the grid's top was read at the top, and at 1 + m = charge_max_pe / 2 the
  window became one Gaussian (log f stepped by up to 0.17 nats near the mean, tens in the tails). Now the window of
  one photoelectron is the SPE's masses at q and the windows of 2 or more one transform per hit, exponentially
  tilted to q and read at q mod L: measured against a float64 direct sum, within 3.2e-4 nats to q = 300 pe on WCTE
  and Hyper-K R14374 and 6e-5 on SK where its bound is below 0.01 (docs/explanation/known-limits.md, "The hit
  likelihood's charge density"); the tail falls everywhere. Every hits likelihood value moves, by v0.2.3's error: up to
  0.05 nats where log f was above -15, more below it, above the grid's top and past the switch.
- **With no charge noise the window of one photoelectron is the SPE's own density at q** (the noise's convolution
  is then the identity), not a linear read between lattice masses. That read smeared SBND X-ARAPUCA's 0.099 pe
  Gaussian SPE on its 0.25 pe lattice to an effective 0.159 pe (-0.24 nats at the peak, 8.8 at 2 pe; a fitted SPE
  width 45 % low) and ANNIE's table SPE by up to 0.66 nats (the sbnd-spe measurements). Now, against the float64
  density: SBND within 3.5e-6 nats over the peak's 5 widths and 9.4e-5 at 4 pe, ANNIE R7081 within 6.7e-7. Sets with noise (the water Cherenkov PMTs) keep the lattice.
- **The SPE's masses keep their relative precision in the tails.** `GaussExpCharge.pmf` forms each bin on its own
  side of the peak and weighs its two parts in the log (at fraction 0 the Gaussian's far masses were -inf above
  about 2.4 pe on SBND's lattice), and `TableCharge.pmf` is the bin's overlaps with the table's bins, not a
  difference of CDFs.
- **A hit beyond a window of one's reach has f = 0.** On a sensor without a window (m = 0) a charge outside the SPE
  table (ANNIE), or with noise past the table and the noise's reach (sqrt(2 ln(1 / eps32)) widths of
  `charge_noise_pe`), has log f = -inf (v0.2.3: the floor, -69.1, or the grid top's value), so `hits_nll` is inf.
- **A factor in `lumen.tools.Space` stays inside the range its key implies.** A key in `factors=` entered in log
  whatever its key's range, so a REFLECTIVITY factor could step past 1 and `fit` raised a ValueError mid-fit (the
  SBND calibration toys at 1e6 photons: 5 of 8 jobs). A factor's range is now the one its key's declared range implies
  at the space's values b (`lumen.tools.space.factor_range`: f > 0 with every f b inside [lo, hi]; an entry b > 0
  bounds f to [lo / b, hi / b], b < 0 to [hi / b, lo / b], b = 0 not at all; `Space.range(key)` returns it), and the
  factor follows the rule of any key: logit for two finite ends (a REFLECTIVITY or efficiency table), the log of the
  distance from one end, the log for [0, inf) (ABSLENGTH, RAYLEIGH: unchanged). What a factor means is unchanged (the
  table's values times f; `Space.values` and `FitResult.sigma` give f); its entry in the vector changes for a bounded
  key: a script that wrote a factor's vector entry as `np.log(f)` now asks for another factor there. Build vectors
  with `space.entry(key, f)` or `space.vector(params)`. A factor whose key's values already touch an end (a
  REFLECTIVITY table with an entry of 1) has 1 at the end of its range and is refused, as a key at an end is.
- **A one-sided range is varied in the log of the distance from its end.** [lo, inf) enters as log(v - lo) and
  (-inf, hi] as log(hi - v) (a RINDEX, [1, inf), was varied as its value, so a fit could step it below 1 and raise);
  [0, inf) stays in log and (-inf, inf) its value. Such a key's vector entries change meaning, and a value at its end
  is refused.
- **`tools.coverage` starts each toy's fit where a fit of data starts and counts only fits that converged.** Each
  fit started at the truth, and a toy whose error was infinite (an undetermined direction: pull 0) counted as covered,
  so coverage read near 100 % exactly when the fit was weakest (ICARUS: pull width 0.24 from the truth in 3 steps
  against 0.94 from the detector's values in 10). Fits now start at the space's vector (`Space.vector`: the values it
  was made from; `x0=` among the fit settings still chooses another), and `CoverageResult.converged` (T,) says which
  toys converged with every error finite; `pulls` (C, P) and `covered` are of those only, and `fits` / `sigma` keep
  every toy. Coverage numbers change; a script reading `len(cov.pulls)` as the number of toys reads the converged ones.
- **lumen-tpc: MicroBooNE is the geometry its simulation loads, `microboonev12.gdml`, with its 32 PMTs.** lumen-tpc
  shipped ubcore's `microboone.gdml`, the MCC5 geometry (MicroBooNE's default until 2015: 30 PMTs on an idealised
  grid); ubcore's `geometry_microboone.fcl` has loaded `microboonev12.gdml` since 2018 (through v11_01_00). The
  detector file now has 32 sensors, at the PMTs' surveyed places; the 4 light-guide paddles hold no optical detector
  (LArSoft's are the `volOpDetSensitive` volumes) and are opaque acrylic. Light at `microboone.cfg`'s five sources
  moves by -11 % to +7 % per source (-2.7 % in all); lumen against Geant4 on the new export 0.99991 ± 0.00088, Geant4
  export / original 0.792 (0.784 before). Convert `lumen_tpc:microboone` again; build the MicroBooNE g4ref references
  again (new keys).
- **lumen-tpc: ICARUS is the geometry its Geant4 stage loads, `icarus_refactored_nounderscore_20230918.gdml`.**
  icaruscode's `larg4_icarus.fcl` reaches icarusalg's `geometry_icarus.fcl`, which names the 2023 file; lumen-tpc
  shipped `icarus_complete_20220518_overburden.gdml`, which only the detector-simulation stages still name. The two
  files differ in names only (the CRT volumes lose their underscores; the 6220 polystyrene volumes become 11); every
  volume inside the cryostats and all 360 PMTs are the same. Light per sensor at `icarus.cfg`'s five sources, the
  three ICARUS parameters' bounds and their closure fits are bit for bit the same. Convert `lumen_tpc:icarus` again;
  build the ICARUS g4ref references again (new keys).
- **The geometry check counts the points in the detector volume.** `lumen.compare.geometry` probes the detector
  volume's bounding box; points of the box outside the detector volume (the room around a detector's cryostat, the
  vacuum around a water tank) are now reported (`mismatch_outside_detector`), not failed: lumen transports no light
  there and the export resolves overlaps only inside it. Of the 13 lumen-tpc and lumen-wc detectors, only
  MicroBooNE's verdict changes (the export: 4 mismatches, all outside its detector volume, failed; now passes). No
  excluded point lies in lumen's scene, and none is in a material with a refractive index but ANNIE's air around its
  tank. A report's rate is now over the points in the detector volume (MicroBooNE's original: 0.852, was 0.934 over
  the box).

### Fixed

- **A report's quantity with a `|` stays one table cell.** `lumen.compare.report` wrote a quantity's name into its
  Markdown table as is; "sensors agree source N (largest |z|)" split the row into extra columns. Cells now escape
  `|`.
- **`sample` refuses a density negative beyond its floating-point rounding, not beyond a fixed 1e-6 of it.** The
  check compares the l2 norm of a sensor's negative bins with a bound on the rounding of the readout's convolutions,
  formed from their own lengths, precision and node masses (`lumen.readout.detection.density_rounding`; Higham's FFT
  bound). In float64 the leftover negatives of every shipped group are 1e-15 of the total, in float32 about 1e-6:
  rounding, which the fixed share sat on (bright SBND light tripped it with the linear split too); on SBND's flashes
  the negatives are at most 0.0014 of the bound. A split's genuine overshoot is still refused.

- **The diffusion jump's clearance table holds pass A's pieces a part at a time.** A detector's first run with the
  jump built every (box, block of nodes) piece of the bound's pass A on the host before evaluating any: DUNE FD1's
  1x2x6 workspace (its wires) peaked at 36.8 GB of host memory in its first `simulate` (0.2.3 the same), and a 19 GB
  job was killed. They are now evaluated about `PIECES` (2^22) at a time: 3.6 GB in a 19 GB job on an RTX 2080 Ti.
  The table is bitwise the same (a node's value is the minimum of its terms).
- **`tools.fit` runs its last vector's model once.** The fit ran the two seeds' Jacobian at its final vector a second
  time for the result: with three keys, 6 of a notebook 04 toy's 36 runs. Nothing changes but the time.
- **jax.vmap members are counted.** The readout's cells, a launch's held records and the readout's blocks were planned
  for one member: Super-K with two vmap members was killed at a 6 GB limit. They are now counted per member.
- **A readout stage's derivative fits its plan.** A gradient of `hits_nll` or `expected_hits` held up to 1.69x the
  rows its blocks were planned for (XLA's compiled memory, CPU); stages are now planned for a derivative.
- **Records leave the readout room.** A run could give its records the bytes its readout needed and then stop with
  `RecordsUnknown` (0.2.3: at 34 MB, for a run that fits in two launches); the slots now leave the readout's least
  launch its share.
- **A run's end is planned as a launch is.** The histograms built from the readout's cells at a run's end (a copy of
  the groups' cells: XLA cannot reuse the cells' buffers for arrays of another shape) were checked only against the
  free bytes as "the cells twice"; in a GPU's pool that one 0.9 GB allocation took more than its bytes (Super-K gated
  to 9 us on an A100 limited to 1.98 GB: 1.924 GB peak over the 1.893 GB stated), so near the limit a run could fail
  with the device's out-of-memory error. The histograms are now stated from their shapes (`fill.histogram_cells`) and
  must fit their share beside the cells, as every launch does: that run is refused with a MemoryError before it
  starts, and runs within its plan from 2.96 GB (peak 1.898 GB). On the host the check is the cells and their
  histograms (it was the cells twice): a CPU run needs slightly less.
- **`lumen.run.trace` takes `capacity`.** Its counted mode (slots from a count, retraced per launch) is removed: it was
  slower than the loop (Super-K, CPU: 2.3x for 2^16 photons, 3.8x for a gradient). A script calling `trace` without
  `capacity` fails: pass the slots (`lumen.run.run` does).
- **A CPU run inside a container under Slurm sees the job's memory limit.** `apptainer exec` mounts its own `/sys`
  without the cgroup filesystem, so lumen found no cgroup limit and planned a CPU run against the whole machine's
  available memory (an 8 GB job read 1579 GB). A run whose plan followed that (the readout in one block, the record
  slots of a run under `jax.jit`) was killed by the job's limit instead of running in smaller launches. Where no
  limited cgroup is visible, the limit is now Slurm's memory request for the node (`SLURM_MEM_PER_NODE`, or
  `SLURM_MEM_PER_CPU` / `SLURM_MEM_PER_GPU` times the CPUs / GPUs on the node) less the process's resident memory;
  a visible cgroup limit is used as before, and without either nothing is capped. `apptainer exec --cleanenv` removes
  Slurm's variables: bind `-B /sys/fs/cgroup` there (docs/howto/install.md, "Host memory").
- **A check whose reference is not built is skipped, as one whose user-supplied product is missing.** `python -m
  lumen.compare events|charge NAME` on a recipe not built ended with two tracebacks; it now prints `skipped: reference
  NAME is not built in STORE: python -m lumen.compare reference build NAME ...` (a `ReferenceUnavailableError`).
- **The gradient check tests a support-edge family's AD against a finite difference.** A family that moves a lobe's
  support edge (GLISUR's polish) was gated only on the value and production tests, which never compare AD with a
  difference, so a row passed with AD and the printed FD of opposite signs (ICARUS STEEL polish). Its FD tends to AD
  like h^1/2; AD is now tested against the ladder extrapolated at that order from its two smallest steps, paired over
  the seeds, and that extrapolation is the row's `fd` (SBND Steel_5 polish: AD 5.9e-4, FD 1.3e-3 at the last step,
  6.6e-4 extrapolated, z -0.43).
- **The MC gate outside a git clone of lumen says so in one line**, naming lumen's directory and the remedy (run it
  from a clone: `pip install -e`, or `PYTHONPATH` at its `src`); the gate's own refusals print their message, not a
  traceback.

### Changed

- **`lumen.MadeRecipe(base, make)`: one type for a recipe made at conversion.** A detector package's recipe that
  depends on its files (lumen-wc's readout gates, from each GDML's detector volume; lumen-tpc's ICARUS, whose PMT value
  set is one of its inputs) is a `MadeRecipe`: it reads as its `base` recipe (`name`, `detector_volume`, `groups`,
  `inputs`) and the package's `prepare` makes it, `make(base, gdml, inputs)`, from the files as converted. It replaces
  `lumen_wc.wcsim.Gated` and `lumen_tpc.icarus.InputRecipe` (removed, with `lumen_tpc.icarus.recipe`: call
  `lumen_tpc.icarus.ICARUS(gdml, inputs)`). A package's `DETECTORS[name].recipe.groups` is now the base recipe's
  groups in both families (lumen-wc's was `.recipe.recipe.groups`).
- **`lumen_wc.inputs` and `lumen_tpc.inputs` are gone**: they were the same wrappers of `lumen.inputs`. Use
  `lumen.inputs` with the package's `GDML_DIR` (`lumen_wc.GDML_DIR`, `lumen_tpc.GDML_DIR`):
  `inputs.gdml_file(path, GDML_DIR)`, `inputs.shipped(GDML_DIR)`, `inputs.require(...)`.
- **`lumen.testing.check_value_set` checks that each number of a value set is transcribed (`provenance.fields`) or a
  stated choice (`provenance.choices`)**, never both and never neither: the rule both families' tests held. DUNE's
  three value sets (lumen-tpc) now follow it: their provenance names each record (`fields`: `qe`, `delay`,
  `frontend/sampling_ns`, `dark_rate_hz`; `choices`: the rest); their numbers are unchanged.
- **`lumen.sensors.value_sets.skeleton(name, source, status, readout, **provenance)`** (new): the start of a value set
  a package's transcription tool writes. The families' three tools (lumen-wc and lumen-tpc `tools/transcribe.py`,
  lumen-tpc `tools/dune_values.py`) use it in place of their own copies.
- **`lumen.compare.references.build_commands(recipes, package, chunks)`** (new): the commands that build a package's
  reference recipes in the lumen-sim image, which both families' notebook 02 print when a reference is not built (each
  had its own copy). Notebooks 02 to 04 load the detector file notebook 00 converted instead of converting it again.

- **SPE cross-talk: a `crosstalk` value on every charge form** (`charge/crosstalk`, differentiable; a value set
  that omits it has it fixed at 0, its range [0, 0] unless it declares one; given, its range is [0, 1]): with that
  probability a photoelectron counts as two (one extra SPE charge, never more), the SPE
  then (1 - p) S + p (S * S). It holds in `hits_nll` (the lattice and the no-noise density at q; gauss_exp's S * S in
  closed form, a table's its lattice masses convolved), in `lumen.readout.sample` and in the waveform's moments
  ((1 + p) m1, (1 + p) m2 + 2 p m1^2). At 0 every result is the one without it, bit for bit (no extra random draws).
  Where the cross-talk's range reaches above 0 a table's static support is S * S's (twice its ends), and the charge
  lattice reaches below 0 as far as it does (-4 pe at least, as before); the shipped sets omit it and are unchanged.
- **`hits_charge_error(expected, hits)`** (new, `lumen.readout`) returns each hit's charge log f and a bound on its
  error in nats; inf flags a charge whose tilted window the lattice does not hold (raise `charge_max_pe`).
- **`ExpectedHits.charge_grid` is gone** (the charge grid's points; `hits.charge_grid(model)` still gives them).
  A script reading it fails: call `lumen.readout.hits.charge_grid(model)[2]`.
- **A fit's step outside a declared range is halved, not refused.** In `fit`'s halving loop a trial vector outside a
  key's range (a value the transforms round onto an end the range excludes) fails as a rising decrement does;
  `descend` halves such a step likewise. A start vector outside a range is still refused.
- **A fit at an end of a range says so.** A key whose fitted value is at an end of its range, or whose 1 sigma interval
  reaches one, is named in the new `FitResult.at_bound` and the `reason`; its `sigma` is NaN (no symmetric error:
  profile it), the other keys' `sigma` hold it at its value, and `cov` (the vector's units) is unchanged. A direction
  the transform stretches past the information's resolution near an end is judged by its error with the others held.
- **`lumen.readout.sample(...).hits` is a `lumen.readout.Hits`**, the hit list `hits_nll` takes: `hits_nll(e,
  ev.hits)` works as it comes. It was a dict that `hits_nll` refused (an AttributeError). Read `ev.hits.sensor`,
  `.t`, `.q` (sorted by sensor, then time) where a script read `ev.hits["sensor"]`; the dict's `n_pe` and `t_first`
  (truth no likelihood reads) are gone: `simulate(..., truth=lumen.readout.Truth())` gives each detected photon.
- **`lumen.Table`** (was only `lumen.format.calibrations.Table`) is exported at the top level and listed in api.md.
  `Params.set` with a number for a table property now says what to give: `lumen.Table(params[key].energy, values)`,
  or `Params.scale(key, factor)`.
- **`python -m lumen.compare charge|events|gradients|geometry|overlaps` runs the entries named, or every one with
  `--all`.** Without either it exits 2 asking for them; it ran every entry of every manifest given (each a detector's
  run). Add `--all` to a script that relied on that.
- **A value set warns at load only when its status is `unverified`**, as docs/reference/value-sets.md says. A
  transcribed set's `provenance.warning` (what it does not take from its source) warned at every `lumen.load`: four
  warnings on SBND, one on Super-K. It stays in the model's `provenance`, and the families' detector pages list it.
- **The charge check's "sensors agree" and "arrival times agree" rows name their statistic and its limit**: the
  quantities are now "sensors agree source N (largest |z|)" and "arrival times agree source N (KS distance)", each
  row's extra holds `limit`, the value at which it would fail (its p-value at the level), and the report's and
  `report.table`'s value column prints it, "3.45 (limit 4.05)". Records from before keep their old names.
- **lumen-tpc: SBND's reference run `"gdml"` is `"g4ref"`**: `lumen_tpc.runs.config("sbnd", "g4ref")`, the settings
  lumen's Geant4 references ran SBND's GDML with (its scintillation, 720 /MeV and fast share 0.27, and Cherenkov
  light). The values are unchanged; `config("sbnd", "gdml")` now raises naming the runs. SBND's own full simulation
  has Cherenkov light off: emit only the scintillation to compare with it (lumen-tpc docs/detectors.md).
- Docs: install.md says where pip's cache and build directory go and why `LUMEN_CACHE` matters on a cluster;
  images.md runs the families' notebooks in the lumen image; `lumen.tools.fit` says when its error is Monte Carlo
  noise and that the model's `samples` shrink it.

### Removed

A pass over lumen's own code for a new reader (fewer names, fewer knobs, one way to do a thing); results are bitwise
unchanged. Each name below had no caller outside lumen's tests (the families' tests and notebooks included).

- **`lumen.DetectorEntry.of`** (an entry from a `(recipe, gdml, inputs)` tuple): a package's `DETECTORS` holds
  `lumen.DetectorEntry` values; anything else is refused with a TypeError.
- `lumen.tools.stats.t_null` and `t_var`, `richardson(one_sided=)`; `lumen.tools.layout.under` and `containers`.
- `lumen.compare.recipes.sha256` (use `lumen.inputs.sha256`); `lumen.compare.oracle.Oracle`'s `cell`,
  `global_frac` and `max_cells` and `Oracle.label_among(with_instance=)` (none was set).
- Geometry: `lumen.geometry.navigate.surface_at`, `TrackedGeometry.surface` and the `win` entry of its query;
  `lumen.build.lookup.normal_absorptance` (`detection_margins` gives the detection share); `lumen.format.io.equal`,
  `lumen.format.apply.sensor_set`, `lumen.format.sensorsets.from_json` (`read` reads a set), `Optics.signatures`,
  `schema.COMPONENT_KINDS`, `tolerances.HOLE_KEY_DECIMALS`. `placements.check` and `check_meshes` take `n_pts` and
  `backend` only (the rest were never set); `bvh.frame_groups_all` and `solids.merge_affine` lose their unset knobs.
  `rules.keys.geant4_11_scintillation` and `geant4_10_scintillation` moved to their one caller each
  (`build.import_rules.geant4_11_keys`, the GDML exporter); `solids._leaf_inside` is `solids.leaf_inside`.
- Sensors and readout: the TTS forms' and `DelayTable`'s `sample` and `moments`; the charge forms' `cdf`, `log_pmf`
  and `log_pdf` (`hits_charge_error` gives a hit's charge log f); `component_cdf` / `component_sf` lose `tau_r`
  (always 0); `lumen.readout.hits.window_charge`; `value_sets.SUFFIXES`, `GRID_RANGES` and `WIDTHS`;
  `SensorValuesModel`'s field defaults (its loader gives every field).
- Surfaces and media: `fresnel.unpolarised_absorbing_reflectance`, `outcomes.DELTA`, `facets.UNIFIED` / `GLISUR`
  (`facets.FACET_LOBES["unified"]`), `media.bulk.CHANNEL_ORDER`.
- Internal: `lumen.run.pow2` (`sources._base.bucket`), `_env.host_memory`, `run.VECTORS`,
  `transport.item.HEALTH_OUTPUTS`; `Detector` no longer holds a second copy of the sensor ids (`_columns`).
- Added, replacing seven copies of the computation: `lumen.tools.Space.slice(key)`, the key's entries in the vector.
- ruff ignores D205 and D209 in `pyproject.toml` (the house docstring style) instead of on 443 lines.

### Refused

- **A charge table past `charge_max_pe` is refused at load** (`SensorValuesError`): the windows of 2 or more
  photoelectrons are the SPE's masses on the lattice, which would cut it. Raise `charge_max_pe` to the table's top
  (twice the top where the cross-talk may be above 0: S * S lies on the lattice too). Below 0 the lattice reaches
  as far as the table does.
- **`expected_hits` of a value set with readout `pe` is refused by name** (`ValueError`: the set has photoelectrons
  only, no hits), as `pe_density` and `expected_waveform` were. It raised a bare `KeyError` on ICARUS's PMTs. Use
  `lumen.readout.pe`, or a value set with readout `hits` or `waveform`.

### Docs

- **Limit JAX to the GPU with `JAX_PLATFORMS=cuda,cpu`** (docs/howto/install.md): under `JAX_PLATFORMS=cuda` alone, a
  traced run's overflow check (`lumen.run.guard`, a host callback) fails inside `jax.jit` or `jax.vmap`, because JAX
  0.6.2 places a host callback's inputs on a CPU device.
- **A newcomer's path, one place per fact.** The README points water Cherenkov users to lumen-wc and LAr users to
  lumen-tpc, whose READMEs now simulate a Geant4 event (Super-K, SBND) and compare it with Geant4, and check WCTE or
  ICARUS against a reference built in lumen-sim. install.md holds the install details with a table of install
  failures and their fixes; docs/index.md is the one page list; docs/reference/cli.md lists every command of the
  three repositories with an example; AGENTS.md in each repository gives a coding agent the layout, the tests and
  the rules.
- **`python -m lumen.compare` errors name the fix**: a `--package` that is not installed, a check without
  `--detector-file` (the `lumen.convert` line that makes it) and a reference not built (its check's "skipped" line, with
  the build command; the next entry still runs) print one line, not a traceback. `geometry-file` uses the lumen-sim
  image's g4ref without `--g4ref`, as `geometry` does.
- **lumen-tpc says what SBND's and ICARUS's values are.** docs/detectors.md lists where SBND's detector file is not
  SBND's own simulation: the cathode foil's `Surface_vm2000` has the GDML's stainless-steel reflectivity (sbndcode's
  vm2000 0.93 gives 27 % more light on the visible X-ARAPUCAs and uncoated PMTs), every particle takes the muon's
  fast share (the one yield is within 3 % of SBND's LArSoft for muons and electrons), the X-ARAPUCA efficiencies
  carry sbndcode's 0.79 CPA-TPB area factor over a geometry that places the TPB, the PMT pulse is sbndcode's "ideal"
  model, not its default "data". docs/icarus.md says what ICARUS has (photoelectrons, no channel numbers, an
  empirical efficiency) and how to calibrate RAYLEIGH, ABSLENGTH and the steel reflector together (correlated -0.97
  over five flashes, not degenerate: the errors fall with photons and positions).
- **lumen-tpc: ICARUS has no aluminium reflector parameter.** The recipe skins a reflector material's volumes only
  where a photon can reach them (mother or a daughter with RINDEX); ICARUS's aluminium (thermal shield, CRT modules)
  lies outside the cryostats in Air, so `surfaces/reflector:ALUMINUM_Al/*`, whose derivative was exactly 0, is gone.
  Every output is bitwise unchanged.

### Tools

- **`tools/validation/reports.sh`** regenerates the families' validation reports from clean trees in one command
  (docs/explanation/validation.md, "How to regenerate the reports"), and `tools/ci/local.sh` gates lumen-wc and
  lumen-tpc too (run it from a family's clone).

## 0.2.3 - 2026-12-02

### Results that change

- **`hits_nll`'s hit time term is the time spread's density.** It was the light in a 1 ns box about each hit
  (`t_window`, default 1 ns), which narrows any fitted time spread by the box: fitted to hits drawn from the shipped
  value sets' own spreads (infinite-data limit), the TTS width came back -12.4 % (Hyper-K mPMT and OD tubes, sigma
  0.6 ns), -11.0 % (WCTE), -6.1 % (IWCD), -5.0 % (Hyper-K 20" emg), -1.0 % (ANNIE R7081), -0.5 % (SK), and SBND
  X-ARAPUCA's table spread 0.063 ns late; now -0.11 % on each (the finite quantile sample), -0.012 ns. Every hits
  likelihood value moves: by a constant log(1 ns) and by the bias. `hits_nll` loses its `t_window` argument (a
  script passing it fails: drop it); the three time-spread forms have a `pdf`.
- **The comparisons' test counts the seeds that carry an output, not Kish's count over their values.**
  `lumen.tools.stats.mean_test` (the gradient gates' value and production tests, `check_gradient` and `python -m
  lumen.compare mc agree`) took an output's seeds as Kish's effective count of its per-seed values, which for a
  derivative scattering about 0 is about 2/pi of the seeds and less for heavy tails: the t degrees of freedom and the
  power cut were the values' spread's, and the gates rejected at 0.08x to 0.32x their stated level on zero-mean
  outputs. `stats.seed_count` is now the number of seeds where the output is not 0; Kish stays for photon-level
  `counts`. An output can gain power, and a test can now reject where it did not; the samples (seeds, photons) and
  the run time are unchanged.
- **g4ref: a photon that a glisur reflection leaves beyond the surface crosses the medium it is in at that medium's
  speed.** g4ref's speed reset gave a reflected photon whose post-step point lies on the post-step volume's own surface
  the pre-step medium's GROUPVEL. Geant4's ground (glisur) dielectric_dielectric facet loop can refract, swap the media
  and then reflect, ending beyond the surface with a reflection status; such a photon crossed the next medium at the
  other one's speed (the NEXT toy's `wls` case: 4.3 % of the PMT hits late by a median 1.28 ns, TPB's c/1.67 across the
  gas). The medium is now the side the photon's final direction leaves to. It changes g4ref.cc's sha256, so every
  g4ref reference has a new key: rebuilt in lumen-sim 0.2.2, every one has the same hits as before, bit for bit (the
  SBND and MicroBooNE ones too, at their old energy), except the NEXT toy's `wls` reference. Its Geant4 PMT mean time
  goes from 9.996 to 9.939 ns (SiPMs 9.428 to 9.331 ns), counts within errors, and lumen against it is at z -0.36,
  -0.77, -1.33 (seeds 11, 101, 202; was -2.8 to -3.8). This was 0.2.2's known limit.
- **lumen-sim's WCSim: the same speed rule.** `tools/images/wcsim/wcsim_photon_velocity.patch` ports g4ref's speed
  reset into WCSim, and carried the old rule: on g4ref's glisur toy, 162 of 12,331 hits crossed the gas at the coat's
  speed. It now carries the new one (0 of them). The patch's sha256 is part of lumen-sim's tool chain
  (`/opt/lumen-sim/toolchain.json`), so the image built from it has a new tool-chain hash and the six `wcsim-*`
  references have new keys: rebuilt with the patched WCSim, every one has the same hits as before, bit for bit.
- **lumen-tpc: SBND's and MicroBooNE's sources at 9.686 eV.** `sbnd.cfg` and `microboone.cfg` ran 128 nm at 9.69 eV,
  0.0037 eV past LArSoft's table knot (9.68626 eV); every config now runs h c / 128 nm, 9.686 eV. Their four g4ref
  references (`sbnd-` and `microboone-g4ref-original`/`-export`) have new keys: counts within errors (-0.10 % to
  +0.04 %), mean arrival times 0.05 to 0.07 ns earlier. The charge check runs
  lumen at the reference's own energy, so it moves with them. The optional LArSoft cross-check
  (`larsoft-sbnd-v10_26_00`) runs `sbnd-g4ref-original`'s sources: a product made before 0.2.3 must be made again.
- **lumen-wc: WCSim's Hyper-K ID reference runs the tuning its GDML was exported with.** `hkid.mac` named the Hyper-K
  FD tuning (OD Tyvek 0.95 and 0.87) while `hk_id.gdml` holds the IWCD tuning's (0.90); it names the IWCD tuning now.
  `wcsim-hk-id` has a new key; rebuilt, its hits are the same bit for bit (no ID source's light reaches the OD).
- **A mesh volume is tracked as Geant4 tracks it.** The mesh absorbed-at-entry rule (a mesh volume's material bound
  opaque when it absorbs within the band) is deleted: it dropped the Fresnel share at the mesh's face, bound every
  other volume of that material opaque too, and depended on the recipe's detector volume. ANNIE's converted file has a
  new content digest (StainlessSteel's optics are `geant4`, were `lumen:opaque`); its light is the same bit for bit
  (arrivals and three derivatives, 16 seeds). The other 13 shipped detectors' digests do not change.
- **Geometry lowering.** Two cousin volumes sharing a face are crossed together in a detector without any border
  surface (the rule was gated on one existing anywhere); a photon leaving a detector volume placed in an assembly
  enters the assembly's mother (Geant4 does not place an assembly; that skin was dropped); a small face of a solid far
  from the origin is no longer dropped as collapsed (it is judged against its own longest chord), and a solid left
  with fewer than four planes is refused; a sibling-order cycle is broken inside the cycle only; a float64 detector's
  placement check runs at float64 (an overlap between the two contact tolerances was taken for a contact). No shipped
  detector's digest changes.
- **`lumen.tools.plot.pulls`** reads each key's own column (a scalar key after a vector key read the vector's), and
  **`check_source`** is Pearson's chi2 with weighted-draw variances and pooled sparse cells: a cell the source never
  draws into made the old (Neyman) check pass.

### Changed

- **g4ref: `--iscalc` takes every setting explicitly.** It took SBND's ScintPreScale, proton quenching and temperature
  when none was given, and always SBND's recombination model. It now needs `--iscalc-prescale`, `--iscalc-qproton`,
  `--iscalc-temperature` and `--iscalc-recombination ellipsmodbox_larql`, and exits 2 without them. No recipe uses it.
- **g4ref: no `--split-ev`.** It split only `<out>_totals.csv`, which no check reads; that file's columns are now
  `src,sensor,n,n_wls`. A script passing `--split-ev` gets "unknown option": drop it. The charge check splits bands at
  its manifest's `split_ev`, as before.
- **lumen-tpc: `recipe_defaults` is the seed only.** Each g4ref recipe names its `sensors` and `flags`; the keys did not
  change (each recipe as merged is the same bytes).
- **docs/howto/references.md lists what g4ref changes from Geant4 10.7.4**: its five defaults and the flags that
  restore Geant4's own. g4ref.cc names no internal labels.
- **lumen-sim builds in minutes: Geant4, ROOT and WCSim are compiled in their own image, `lumen-sim-toolchain`.**
  `tools/images/lumen-sim-toolchain/Dockerfile` compiles them (build.sh, moved there from `tools/images/lumen-sim/`)
  on the same pinned Ubuntu, snapshot and packages as lumen; `.github/workflows/images.yml` tags it by a hash of its
  inputs and builds it only when they change, and lumen-sim copies its `/opt` directories onto lumen (built with
  `docker buildx bake` on lumen's cached build steps, `tools/images/docker-bake.hcl`, so its own steps are cached). The move
  changes no image content, `toolchain.json` or reference key. Layers are cached in the registry for every
  branch and tag (they were cached per branch, and lumen-sim never hit), and a release tag's run no longer waits for
  its commit's branch run. Building lumen-sim yourself now takes `--build-arg TOOLCHAIN=...` (docs/howto/images.md).
- **GDML expressions know the names Geant4's evaluator defines** (10.7.4's or 11.2's, CLHEP's setStdMath and
  setSystemOfUnits; a file valid in either reads the same). 114 names lumen refused are read (volt, tesla, barn, ohm,
  lux, metre, micron, year, ...). 19 names that neither Geant4 defines are now refused, as Geant4 refuses them:
  c_light, dL, foot, ft, h_Planck, halfpi, hbar_Planck, hbarc, in, inch, l, meV, perCent, perMillion, perThousand,
  percent, pi2, twopi, universe_mean_density; write their values out. No shipped GDML uses one. Every name lumen read
  before keeps its value bit for bit.
- **A GDML unit is Geant4's units table's, of the element's category**: matched exactly (no stripped spaces), and a
  length in degrees or a density in mm is refused, as Geant4's reader refuses it (inline transform positions and
  rotations stay unchecked, as in Geant4).
- **A complex index's real part (`REALRINDEX`, G4_COMPLEX `nr`) is any n > 0**: a metal's n < 1 (aluminium, silver,
  gold) was refused although Geant4 reads it. Its range is `(Open(0), inf)` (`lumen._core.domains.Open`).
- **A float64 detector file is loaded in float64 only.** `lumen.load(..., precision="float32")` on a float64 file (a layer
  float32 cannot resolve) warned and then stepped over the layer; it is refused, and `PrecisionWarning` is removed.
  A float64 navigator needs JAX's 64-bit mode (`jax.config.update("jax_enable_x64", True)`); without it the arrays
  were truncated to float32 silently.
- **The exporter writes a YAML detector whose placements GDML numbers differently** (it refused it): the file is
  written in GDML's order and reads back to the same volumes. A world-only detector file saves and reads back.

### Refused

- **A readout of an event-split light.** `pe`, `expected_hits`, `expected_waveform`, `pe_density` and `sample` on a
  light of `simulate(..., events=E)` failed in an einsum; they now say to read one event's, `light.event(e)`.
  `pe_error` reads every event, as before.
- **A waveform readout with no noise.** `frontend/noise` of a waveform readout is now > 0 (at load and at
  `Params.set`): at 0 the variance where no light arrives was 0 or the FFT's round-off below it, and `waveform_nll`
  NaN; the pulse folds are now held at 0 (a fold of non-negative density and kernel; below 0 only by round-off).
- **A QE above the cathode's absorptance off axis.** The run's check D <= A_n read the detection at normal incidence
  only; it now reads the largest over every axis but the wavelength (a CE rising off axis counts). No shipped set
  changes (each is largest on axis).
- **A group velocity of 0 and a negative scintillation time, share or spectrum.** GROUPVEL's range is now (0, c]
  (`lumen._core.domains.Open`: an end not admitted), one domain for the detector file and `Params.set`: a calibration
  reaching 0 was accepted and timed its photons NaN. `SCINTILLATIONTIMECONSTANTi`, `SCINTILLATIONYIELDi` and
  `SCINTILLATIONCOMPONENTi` are declared non-negative (times in ns), refused at load and at `Params.set`: a negative
  decay time loaded and emitted before the deposit. Geant4 accepts both; no shipped detector has either.
- **A run of no photons or a fractional count.** `simulate(samples=0)` returned an empty result and a fractional
  `samples`, `chunk` or `events` was truncated; each is now a positive whole number, and a source with no rows is
  refused.
- **A reference draw for a function source with parameters** (`emit(..., reference=)`): the function draws at its
  parameters' live values, so the weights were wrong.
- **A complex index on a dielectric_dielectric surface without REFLECTIVITY**: Geant4 takes the cut reflectance from
  the complex index, lumen took the plain Fresnel. No shipped detector has one; give REFLECTIVITY.
- **A detector volume where no material has RINDEX** (e.g. RINDEX as a coldim-1 constant), at convert: Geant4 kills
  every optical photon there. The error names the RINDEX lines left out.
- **A tallymap count report that disagrees with itself** raises (it was retried with a bigger buffer); a wrapped
  count still asks for one.

### Faster

- **A first run of a water Cherenkov detector**: the diffusion jump built its clearance grid for every medium whose
  only channel is Rayleigh scattering, whatever its absorption, so SK, WCTE, Hyper-K and IWCD each built a 16.7M-node
  grid for Air (WCSim's Air: Rayleigh 1 mm, absorption 1e-11 m), where light is absorbed on entry and never scatters.
  A medium whose longest absorption length is shorter than the smallest jump's R_0^2 = 16 Rayleigh lengths now gets
  no grid (``fastpath.prepare`` records why). SK's cold model build takes 5.2 s (was 163.3 s); WCTE, HK and IWCD
  compile no jump at all (no medium left for it), HK ID and HK OD keep only their water grid. The results are the same bit for bit (SK and
  WCTE, two seeds, on an H200); water and liquid argon keep their grids.

### Fixes

- **No kernel lands in HOME.** The kernels compiled outside the photon loop (the placement check of a conversion, the
  health sums) went to tallymap's default `~/.cache/tallymap` although `LUMEN_CACHE` was set: lumen set
  `TALLYMAP_CACHE` only in the photon loop. It now sets it when it loads tallymap, so every kernel is under
  `$LUMEN_CACHE/tallymap` (or your `TALLYMAP_CACHE`). The kernels already in `~/.cache/tallymap` can be deleted.
- **No CUDA traceback on a machine without a GPU.** With `lumen[cuda]` installed there, JAX's CUDA plugin logged an
  11-line "Jax plugin configuration error ... cuInit" traceback before every run. `import lumen` now drops that one
  message (every other JAX message is kept; a run that expects a GPU still raises `DeviceError`).
- **`Params.explain` says "traced" for every key of a Params made inside a JAX transformation**: on a jit cache hit
  the Params of a step's output carried the first call's layers and could be refused as a calibration.

### Docs

- Corrected where the guides disagreed with lumen: a YAML `RINDEX` (and the other spectrum keys) must be a table
  (a constant converts, then `lumen.load` refuses it); GDML names are stored without Geant4's `0x...` suffix; a
  source's `source/<field>` keys exist after `source.parameters(det.params())`; references.json holds recipes,
  not sha256 (a reference's key and MANIFEST.json record its inputs); the tutorial's times as measured on an A100.
  docs/dev/README.md installs the families with `--no-deps`, so pip keeps your editable lumen.

### Pinned

- tallymap v0.9.3 (0.2.2 pinned v0.9.2), a patch release of fixes: three silent wrong results now raise (a 64-bit
  output without x64, an uneven sharded item split, an input table past 2^31 elements), the xla backend's CPU
  accumulator copies are gone, and `tm.clear_caches()` is added. A program that ran correctly on 0.9.2 gives the
  same results (tallymap's CHANGELOG).

## 0.2.2 - 2026-12-01

### Results that change

- **lumen-tpc: DUNE's X-ARAPUCA readout delay keeps only its published decays.** `dune_fd1_xarapuca` and
  `dune_fd2_xarapuca` (DUNE FD1, FD1 1x2x6, FD2) convolved a third exponential, a box transport time no public source
  gives; it is gone (the sets' warning names it as not published). The delay is the pTP and EJ-286 decays of
  arXiv:2406.07514: its mean goes from 4.520 ns to 2.335 ns, which moves the readout's photoelectron and waveform
  times of those detectors. No validation check reads a delay table.

- **The references are rebuilt in lumen-sim (Geant4 10.7.4, the current g4ref).** Every charge, geometry and overlap
  check passes against them as against the 0.2.x products: charge 21 of 21 entries (the same rows pass), overlap toys
  34 of 34, geometry 12 of 12. The g4ref references' hit totals agree with the products' within 0.2 %, and lumen's
  ratios to them move within their errors (largest change 2.4 sigma over 21 entries). WCSim now runs on Geant4 10.7.4
  (it ran on 10.3.3), with g4ref's correction of Geant4 10.7's photon speed after a boundary step (a fourth patch,
  `tools/images/wcsim/wcsim_photon_velocity.patch`; without it WCSim's times on Hyper-K's OD sources were 22 % short):
  its hit totals agree within 0.1 %, and lumen's mean times against it are as they were on 10.3.3 (Hyper-K OD -0.5 to
  0.0 ns, within errors of 0.2 to 0.9 ns; WCTE 0.00 to +0.03 ns). WCSim's median times stay 0.2 % short of g4ref's on
  WCTE (0.9977 to 0.9984): WCSim times a hit where the photon enters the PMT glass, g4ref and lumen where it reaches
  the photocathode, 10 to 24 ps later on WCTE's 2 mm glass (lumen-wc refs/README.md). WCSim's entries are reported
  cross-checks; g4ref's gate. The overlap toys now run on each toy's overlap-free export, as the 0.2.0 product's runs
  did (its archive held the toys' original GDMLs).
- **`lumen.tools.Space` keeps a key with two finite range ends inside them.** A fraction (REFLECTIVITY, an efficiency),
  sigma_alpha or a declared (lo, hi) now enters the vector as log((v - lo) / (hi - v)); it entered in log (a range
  starting at 0) or as its value, so one Newton step of 0.2 from a REFLECTIVITY of 0.9 asked for 1.1, which a run
  counts in `health.invalid` and the fit went on from. A fit's vector entries for such keys change meaning (scan and
  profile values are still the key's own); [0, inf) keys stay in log and the others their value, unchanged. A space
  whose starting value is at an end (an efficiency of 1, a REFLECTIVITY of 1) is refused: start inside, or vary the key
  as a factor (`factors=`). `Space.transform(key)` says which transform a key has.
- **A fit refuses a vector outside a key's range and counts that are not finite.** `jacobian`, and so `fit`, `descend`,
  `fisher` and `coverage`, raise a ValueError naming the keys (or the vector and seed) instead of going on with values
  a run counts as invalid or with NaN derivatives.
- **An event's Monte Carlo error counts its own rows** for a source of one photon per row with labels
  (`simulate(..., events=E)` over `Point` or `FromArrays` rows): `arrivals_error` and `pe_error` used the whole run's
  photons, so an event of 48 of 64 rows had an error 0.6 % high on the toy. A source that draws its photons (the step
  sources) draws each photon's event too, and keeps the run's count, which is right there. Runs without events are
  unchanged.
- **A Monte Carlo error of fewer than two photons is NaN** (`lumen.readout.grid.moment_error`, so `arrivals_error` and
  `pe_error` at `samples=1`): it was |s|, an estimate from no spread.
- **A medium model of your own is in the detector's digest by its code.** Two functions under one `dist:name` gave one
  digest, so a calibration saved with one loaded with the other; now the calibration is refused
  (`CalibrationMismatch`). A calibration saved with a model of your own before this version is refused too: save it
  again. Detectors without models of your own, the released ones included, keep their digests and calibrations.
- **A detector with a WLS or sensor volume thinner than float32 resolves is float64; NEXT-100 is.** At conversion,
  a float64 chord census of every WLS or sensor volume's solid, whatever its type, gives its wall; a wall below
  float32's contact tolerance where the volume sits (4 bands: closer than that the navigator takes two faces for one)
  writes the detector file in float64, its report naming the volumes, and `lumen.load` uses it (float32 asked for
  warns, `PrecisionWarning`). NEXT-100 is float64 so (its TPB), with no setting in its recipe; no released family
  detector is (the nearest, SBND's split CPA TPB, at 1.27). NEXT-100 in float64 agrees with Geant4 11.3.0 per source
  and group. This replaces the float32 rule of the 0.2.2 development that met
  a face more than one band away at its own distance, which is gone: the seven released detectors' float32 arrays
  move by at most 9e-5 in total charge (IWCD) and 0.28 of any sensor's error, and their pushed weight returns to
  0.2.1's (IWCD 0.78, WCTE 0.054, Hyper-K 0.028 per 1e5 photons; Super-K, SBND, MicroBooNE 0). The NEXT toy's `wls`
  case, its coatings shifting the light, is float64 by the rule (Geant4 / lumen 0.994 at the PMT, 0.999 at the
  SiPMs); loaded in float32 it loses the coating's light (1.89, 2.07). A detector file must be converted again
  (`lumen-detector/7`, below).

- **Total internal reflection reflects all of the light.** Past the critical angle the dielectric's Fresnel
  reflectance was |r|^2 as complex64 rounds it, up to 3e-7 below 1, and a refraction drawn from the rest put the photon
  on the far side heading back; the GLISUR facet path alike. The released detectors move in the last bits (total
  charge by at most 1e-9, any sensor by 2e-6 of its error; SBND and MicroBooNE bit for bit).
- **`CherenkovSteps` draws the steps the reference leaves dark.** A step below threshold at the reference's RINDEX
  but above it at a live one was never drawn, so its light was missing (12.5 % on the unit toy); the step choice now
  keeps the one defensive share for such steps. A dump without them is unchanged bit for bit; one with a step below
  threshold at its own index pays 1 % of its draws there.

- **A unified ground surface's sigma_alpha reads up to 1 rad** (was 0.707 rad), G4OpticalSurface's default value
  (nexus's SiPM board mask, for one): four more rows of the unified tables, at their stated accuracy. Above 1 rad the
  surface is still refused: there Geant4's own facet draw departs from the distribution it states and lumen draws
  (`lumen.rules.choices`, `SIGMA_MAX`), by at most 8.5e-4 of the facets at 1 rad and 0.15 at 2 rad.
- **Light born in an opaque mesh is no longer emitted.** A tessellated solid holds no point, so a photon born inside one
  bound opaque (its material absorbs within the band) started in the volume around it and reflected off its face into
  the detector; Geant4 absorbs it where it is born. The emission properties (RINDEX, the scintillation keys) of a
  material bound opaque are no parameters now: a Cherenkov or scintillation source in it is refused as an unknown key,
  and `lumen.compare.event` leaves its steps out (counted in `Event.outside`). On ANNIE, whose steel frame is such a
  mesh, lumen's light was 0.2 % high on 600 MeV muons and 0.1 % on 300 MeV electrons. A calibration that sets such a key
  is refused: remove the key.
- **A parameter's table is read-only.** `params[key].value[:] = x` raises; it changed the detector's own table. Use
  `params.set` or `params.scale`.

- **`lumen.tools`' fits take a model of (params, seed) and run it at two seeds.** `fit`, `descend`, `fisher`,
  `coverage` and `profile` used one Monte Carlo run for both factors of every product, so the run's noise counted as
  information: on Super-K with data from other seeds, 2^21 samples and an off-centre flash of 1e6 photons, the fit of
  absorption, scattering and reflectivity stopped at ln factors -1.08, +0.08 and +0.88 from the truth (quoted 0.10,
  0.07, 0.08) and reported convergence. They use the products of two independent runs now, so such fits are unbiased
  within their errors, the covariance includes the Monte Carlo error, and a direction the runs do not determine is
  reported (`rank`, infinite variance, not converged). Give `model = lambda p, seed: ...`; `seeds=(a, b)` picks the two.
  `fit`'s `ridge` and `refresh` are gone, `jacobian` takes `seed=`, and `tol` is the Newton decrement. `fisher` may have
  a negative eigenvalue where the data say less than the noise.
- **A WLS film placed flush in its holder now shifts the light it should.** Where a film's outer face is coincident
  with its holder's own face, the crossing into the film is the crossing into the holder, so light re-emitted inside
  the film within the float32 band of that face was read on the holder's face (its surface, often a paint) or with no
  face at all (no refraction, so nothing held by total internal reflection), and a crossing grazing that face could
  stop in the holder. The same film placed as the holder's sibling was already right. A 1 mm film of absorption
  length 0.5 um, 0.2 m from its source, detected 0.1004 per photon against Geant4's 0.1305, and 0.3045 against
  0.1322 at an absorption length of 0.1 nm; both are now 0.1302. A pencil 0.5 degrees off the film's plane detected
  0.715 against Geant4's 0.030; it is now 0.0301. Films 2 um to 120 um thick, 0.2 m to 10 m from the source, at 0 to
  89.5 degrees, and absorption lengths from 0.1 nm to 50 um, agree with Geant4 to 0.5% (1.5% at 0.1 nm, where a film
  placed as a sibling is equally far); they were up to 24 times out. Light born within a micron of the film's faces
  no longer depends on how the film is placed.
- The experiments' own light does not move: SBND, MicroBooNE, WCTE and SK charge counts change by at most 8e-5
  relative, far inside their Monte Carlo error (SBND's and MicroBooNE's TPB films sit in a holder of the liquid argon
  around them, which carries no surface of its own, so reading the light on the holder's face gave the same answer).
  SK's lost weight, light that reached a surface with no row, goes to 0.
- The LAr detectors new in 0.2.2, measured with the MC gate against 0.2.1 (the same photons and seeds, 16 x 65536
  per detector, arrivals): DUNE FD1 1x2x6 moves by -1.4e-4 in total (the flush film's relocation -1.5e-3, the step
  just past the crossed face +1.4e-3; 61 of 7680 sensor-source cells), ICARUS by +8e-8 (2 of 5760 cells, from the
  step past the crossed face); SBND by -5.6e-5 (487 of 4992 cells, the flush film); MicroBooNE, DUNE FD1, FD2 and
  ND-LAr are unchanged bit for bit.
- A run costs 1% to 6% more time (median 3%): a relocation past a face now reads that face's normal and the point's
  distance from it.
- **A zero surface value past a full cut has no derivative.** Geant4's draw against REFLECTIVITY, then REFLECTIVITY +
  TRANSMITTANCE never passes 1, so at REFLECTIVITY 1 a TRANSMITTANCE of 0 can grow without changing anything; its
  derivative was the linear one (straight share +1, absorbed share -1) although the light did not change. NEXT-100's
  ground dielectric_dielectric surfaces (REFLECTIVITY and TRANSMITTANCE at Geant4's defaults) gave a
  TRANSMITTANCE derivative where a finite difference gave none; it is 0 now. The same
  holds for any chained Geant4 cut (the unified reflection constants too). No released detector's other surface is
  at such a point; values do not change.

### Removed (breaking)

Each name below is gone in 0.2.2. Nothing else in the public surface changed, and no result moves: every removal is a
knob with one legal value, a duplicate of another way in, or an internal detail that was reachable by accident. The
seven detectors' float32 arrays and the NEXT toy's fractions are unchanged, bit for bit.

- **Reference products as release assets for the Geant4 and WCSim runs, and the scripts that made them.** The
  products a recipe now makes (lumen's overlap toys, every g4ref and WCSim run of lumen-wc and lumen-tpc) are no longer
  fetched: you build them (`python -m lumen.compare reference build`, below). `tools/g4ref/references.sh`, `run.sh`,
  `runs.py`, `make_store.sh` and `overlap_toys.sh` are gone with their variables (`LUMEN_SITE_DATA`, `JOBSUB`,
  `SLURM_ARGS`, `G4REF_TOOLS`, `G4REF_SRC`, `IMAGE`); g4ref's source moved to `src/lumen/compare/g4ref.cc`
  (`tools/g4ref/build.sh` still builds it on its own). An overlaps entry names its toys' recipe (`"recipe":
  "toy-{toy}"`) instead of a product. Fixed inputs no recipe can make (a few GDMLs, ANNIE's WCSim on Geant4 10.1.3,
  the MC gate's records, the notebooks' events) stay products, fetched and sha256-checked as before.

- **User-supplied reference products.** A manifest's product marked `"user_supplied"` (its value says how to make it)
  has no release asset and no sha256: its user makes it into `<store>/<id>/`, and a check whose product is missing is
  reported as skipped (`lumen.compare.references.ReferenceUnavailableError`), not failed; `tools/release_assets.py` never
  packs one. lumen-tpc's LArSoft cross-check is one: nothing of LArSoft's run ships.

- **`simulate(speed=)` and the module `lumen.speed`.** "fast" and "exact" were the same estimator in law, so the
  choice could only change which random numbers a run drew, never what it estimates; "fast" was the default. The
  diffusion jump is now an internal flag on the step's configuration (`StepConfig.jump`), on for every run, and a
  probe diagnostic still compiles the exact loop by itself. `Light.provenance` still records `("speed", "fast")` or
  `"exact (diagnostics)"`. **To compare the two loops bit for bit** keep using `python -m lumen.compare gate --speed exact|fast` and
  `python -m lumen.compare mc run --speed exact|fast`, which are unchanged.
- **`simulate(backend="cuda")`.** It ran exactly what `"auto"` runs, and only forced the refusal that `"auto"`
  already makes wherever the environment says a GPU is there. `BACKENDS` is now `("auto", "cpu", "xla")`. **Use**
  `JAX_PLATFORMS=cuda` with the default `backend="auto"` — which is what the `DeviceError` message already names.
- **`Detector.with_responses`.** **Use `lumen.load(path, responses=(...))`**, which does the same thing and is the
  only form a calibration saved with those keys loads under. The two error messages say `load(responses=):` now.
- **`Detector.scene`, `Detector.tree`, `Detector.pack`.** One-line aliases with no user outside lumen itself.
  **Use** `det.parts.scene`, `det.parts.tree` and `lumen.build.pack.checked(det, params)` (the same body: the
  engine's packed arrays, the value checks run first).
- **`descend(tol=, betas=)`.** The Adam loop has no stopping rule, so `tol` stopped nothing: it only chose the
  verdict, against the *Newton* decrement, at another default than `fit`'s. `descend` now reports `converged`
  against `fit`'s own tolerance (`lumen.tools.fit.TOL`), and Adam's decay rates are the module constant `BETAS`.
  **Use** `steps` to say how long the run is.
- **`Space(scales=)`.** A scale changed only the step cap and the eigenvalue floor (Newton is affine invariant) and
  no notebook, doc or example set one. **Use `factors=[key]`** for a key whose own value has no natural scale: one
  number on its whole value, in log.
- **`jacobian(entries=)`.** A J whose unlisted columns are 0 is not that subspace's J: fed to an information matrix
  or an eigendecomposition it is silently rank deficient. `jacobian(model, space, x, seed=0)` differentiates every
  entry; the fit's own partial form is private.
- **The reference manifest's `precision` key** (`charge` and `gradients` entries). Nothing set it, it bypassed the
  `DEFAULTS` merge, and no flag reached it. **Use** the detector's own precision — `Recipe(precision=)`, stored in
  the detector file — or a second manifest entry for the other precision.
- **`fisher`'s `per_sensor` is keyword-only**, like every other setting in `lumen.tools`: a 0.2.1 call
  `fisher(model, space, x, seed)` landed on it. **Use** `fisher(model, space, x, per_sensor=keys)`.
- **`convert`'s `out` is the second positional argument and `recipe` is keyword-only**:
  `convert(source, out, *, recipe=None, ...)`. `out` was a third positional defaulting to None and then raising, and
  `convert("package:name", out=...)` had to spell the keyword. **Change** `convert(gdml, recipe, out)` to
  `convert(gdml, out, recipe=recipe)`, and `convert(yaml, None, out)` to `convert(yaml, out)`.
- **`python -m lumen.compare`: one sub-parser per check.** Every check's flags were declared on one parser, so
  `compare overlaps --g4ref X --only y` was accepted and ignored both. Each check now takes its own flags only
  (`compare <check> --help`). The `geometry` check no longer picks its flag set by testing whether its first
  argument exists on disk: `compare geometry ENTRY [--g4ref BIN]` is the manifest entry and
  **`compare geometry-file DET.lumen --gdml FILE ...`** is the check on a detector file.
- Dead internals, named here only because a reader of the source will notice them: `gp` and `cls` left the geometry
  contract (`query`, `surface`) and `accepts_s_free` with them (the free path is always passed);
  `StepConfig.moving_source` and `Photon.moving`; `lumen.rules.navigation.BAND` and `FLOAT32_EPS` (use
  `BAND_ULPS * FLOAT32.eps`); `Navigator`'s four one-line `surface_id` wrappers (call
  `lumen.geometry.surface_id.X(nav, ...)`, as the same file already did for the other two); the viewer's own `TWOPI`
  (`lumen.units.TWO_PI`); `simulate`'s inner `launch`'s unused `free`. The memos of the checks a medium model's lobes
  and a source function passed hold their objects weakly (`weakref`), so a model or source a caller drops is freed.

### Changed

- **The tutorial detector is converted into lumen's cache, not the working directory.** `example_tank.detector()`
  (examples/example_tank.py) wrote `./lumen-examples/example_tank-<digest>.lumen` wherever it ran, so the tests that
  load it (the physics tier's error and hook tests) left that directory in the checkout. Its default is now
  `examples` under lumen's per-user cache root (`LUMEN_CACHE`, as lumen's own conversions); `LUMEN_EXAMPLES_OUT` still
  sets it. `tests/unit/test_example_output.py` checks that the working directory is unchanged.
- **The geometry check fails on a material or an optical surface that differs, not on a placement name alone.** A
  point passes when lumen and Geant4 agree on its material and on the surfaces there (the skin surfaces of its logical
  volume and the border surfaces naming its placement, `geometry.surfaces`); different placement names with the same
  material and surfaces are counted (`placement_name_only`) and reported with an example
  (`placement_name_example`). Such points lie where siblings of one material overlap by less than the contact
  tolerance, which lumen treats as touching and the export writes as it is: 3 of 40,000 of ICARUS's, in its race
  tracks' 0.5 and 2.5 um overlaps of the active volumes, failed the check before.

- **The charge check runs as many photons as its reference, for every entry.** `photons_factor` defaulted to 2 and
  lumen-tpc's manifest set 1 on each of its entries: one choice with two values. The default is 1 and no manifest sets
  it; the argument (`charge.check(photons_factor=...)`, `--photons-factor`) stays for a quick run (the notebooks take
  0.1, lumen's noise then in the errors). lumen-wc's checks run half the photons they did.

- **The MC gate compares the working tree with a base ref, on the same GPU; nothing is stored.** `python -m
  lumen.compare gate --package PKG [--base REF]` installs lumen at the base ref (default: the latest release tag) with
  its own pinned dependencies (its own tallymap) into an isolated environment (`--envs`, `LUMEN_GATE_ENVS`, else
  lumen's cache root; kept per commit), writes each `mc` entry's photons once from the gradients entry of the same
  name, and runs both sides (each converting the detector with its own lumen) in one job on one device, compared bit
  for bit as before. An `mc` entry names its detector and `keys`; the photon files, reference records and their
  products, `--against`, `--roulette` and `--speed` of `gate`, and `tools/g4ref/mc_store.sh` are gone, and so is the
  GPU-model pin. A change meant to alter outputs fails the gate by design, and its message says so and points at the
  Geant4 charge and gradient checks. `tools/ci/gpu.sh` takes the base from `GATE_BASE`.

- **Geant4 on an overlap-free export gates without a run on the original GDML.** A g4ref product's producer carries
  the export's record whenever its GDML is `python -m lumen.compare export`'s output (`tools/g4ref/make_store.sh`);
  `references.gated` gates on that record (`references.export`), with or without the original run, which an export
  that rewrote nothing does not need.

- **The charge check gates the arrival times.** Each source and band gets two timing rows, each at the ratio's level
  (ALPHA over the check's sources and bands) and gated by the same rule as the ratio (Geant4 on the export gates; another simulation gates only where
  there is none): "mean time lumen - reference" (lumen's mean over every arrival, with its Monte Carlo error from its photons'
  moments, against the reference hits' mean; was reported with the reference's error only, over the time window) and
  "arrival times agree" (Kolmogorov-Smirnov on the check's time nodes, lumen's sample its effective photons, Kish; was
  reported with its detected weight as the sample size). On the 0.2.2 records' detectors every entry gated on Geant4
  passes both. IWCD, gated on WCSim, failed the shape test on one source when WCSim ran on Geant4 10.3.3, whose light
  speed in water differed from Geant4 10.7.4's (its times a uniform scale of g4ref's on the same sources): a reference
  difference, not lumen's; WCSim now runs on 10.7.4 (above). `photons.detected` returns the total's second moment ("total_Q2"). A
  comparison's summary (`charge.compare_band`, `event.compare(...)["summary"]`) holds the times as "mean_time" (its
  `dt`, `dt_err`, `z`, `passed`) and "times" (the means, widths and KS); its top-level `dt`, `dt_err`, `ks_d` and `ks_p`
  are gone.

- **Detector files are `lumen-detector/7`: convert them again.** A detector's precision moved from `detector.json`'s
  labels into its content (`volumes.json`, written only when float64), so it is in the content digest and a lumen that
  does not know it refuses the file instead of loading a float64 detector in float32. A float32 detector converted
  again has the content digest it had, so its calibrations still load; a float64 one (NEXT-100) has a new digest. The
  sensor set keeps its own format line (`lumen-detector/6`), which is what keeps those digests. A WLS box thinner
  than the band is no longer refused (`ImportRuleError` is gone): it makes its detector float64.
- **float64's cost, measured:** 1.96 to 4.1 times float32's time on an A100 (it said about a quarter more)
  (`lumen.load`'s docstring, known-limits).
- **A GDML expression that fails in arithmetic is a `GDMLError` naming its attribute.** `1/0`, `exp(1000)`, `10^400`,
  `sin(1, 2)`, `log(-1)` and an expression (or chain of defines) nested past Python's recursion limit raised Python's
  own `ZeroDivisionError`, `OverflowError`, `TypeError`, `ValueError` or `RecursionError`, naming neither the element
  nor the attribute. The reader now raises `GDMLError`, e.g. `box 'wbox' attribute x: '1/0' does not evaluate: float
  division by zero`. Such a file was refused before too and still is; code that caught one of the Python errors from
  `lumen.convert` or `lumen.gdml.reader.read` catches `GDMLError` (a `ValueError`) now. Fix the expression.
- **A YAML detector file that gives one key twice in a mapping is refused.** PyYAML kept the last one silently, so
  `solids: {T: {type: box, ...}, T: {type: orb, ...}}` read as one orb, and a section written twice in one file
  (`solids:` ... `solids:`) lost the first. The YAML reader now raises `YAMLError` `<file>, line <n>: the key <key> is
  given twice in one mapping`; a `<<` merge's keys may still be overridden. A file that converted before may now be
  refused: keep one of the two entries (the one that was read is the last), or rename one.
- **A source function's or response's parameter declared without a default can be set.** `@lumen.source(params={"m":
  Param("", (0, 50))})` (or `@lumen.response`) gave a key that `parameters()` left out entirely, so `Params.set`
  refused it as unknown and no run could be given it. `parameters()` now keeps its declaration (`info` works, it is
  still not among the keys until set), `led.parameters(params).set("source/led/m", 4.0)` sets it, and `simulate` with
  it unset raises `KeyError` `source 'led': source/led/m is declared without a default and not set: set it with
  led.parameters(params).set('source/led/m', value)`; reading it from a `Params` unset raises `KeyError` `... is
  declared without a default and not set`. Under `jax.jit` the first-use check no longer refuses such a source (it
  draws its check at the first run with concrete values). Parameters with defaults, and every built-in source's, are
  unchanged. Nothing to do; a key you could not set before, set now.
- **`Detector.save_calibration` takes params with a source function's keys** (`FunctionSource.parameters`): it raised
  `UnknownParamKey`; it now writes the detector's keys and leaves the source's out.
- **One memory plan for a run (`lumen._memory`).** Every launch of a run is sized by one rule, from the bytes free on
  the device (a GPU's limit less what JAX holds, else the host's available memory) and the bytes each part states: a
  launch takes at most half of what is free beside the arrays the run keeps (its float32 cells, a launch's records).
  The arrays kept between launches split the free bytes, and XLA asks for a launch's buffers as one piece: Hyper-K's
  outer detector charge check on an A100 at `XLA_PYTHON_CLIENT_MEM_FRACTION=0.8` asked for 25.31 GB with 28.48 GB
  free, the largest piece 25.22 GB. The readout's blocks of sensors are planned within half of what the launch's
  records leave, so no block is tried and refused (a refusal took 10 s on an A100) and nothing is remembered between
  runs. A readout runs in a power of two of blocks, each 1/n of its cells, so the plan and the launches it compiles
  change only when the free memory changes by a factor of two (a plan that followed the free bytes compiled new
  launches at every call). The deposit records' slots come from tallymap's statement of a Records launch's memory (`tm.max_cells`, with
  `batch=` for the members of a `jax.vmap`), not from lumen's copy of tallymap's layout (a 2.4x factor measured on an
  older tallymap, a key size, an integer-copy count). Under `jax.jit` or `jax.vmap` a run without `records=` takes half
  the free memory for its records, not nearly all of it. The readout stages' blocks of sensors (`rows_map`) follow
  the same rule. The readout's float32 cells are counted once (they were counted twice, "for a copy XLA makes"): the
  run checks once that the free memory holds them twice, for the histograms built from them at its end. Results are
  unchanged bit for bit (every sensor's cells are the same adds into the same exact sums, whatever its block). Removed
  with it: `lumen.run.placeable`, `memory_limit`, `memory_statistics`, `slots_in`, `slot_bytes`, `record_bytes`,
  `PEAK`, `KEY_BYTES`, `MAX_RECORDS` (now `MAX_SLOTS`: 2^30, the largest power of two tallymap's Records take),
  `lumen.readout.fill.halve`, `lumen.readout.detection.free_memory` and `BLOCK_SHARE`.
- **A CPU run's free memory is the machine's available memory, under a limit's cap only.** Without a cgroup memory
  limit, the host's free memory was the RAM less the cgroup's usage, which counts page cache and every process of the
  job: on GitHub's 16 GB runners (the unit tier in four workers, after the installs) that left no room for one
  deposit record (`RecordsUnknown`). It is now the kernel's `MemAvailable` (page cache counted as available) and, under
  the nearest cgroup limit (the process's own or an ancestor's, as a Slurm job's), no more than that limit less what
  the cgroup holds and cannot reclaim (usage less inactive file cache).
- **Docs: the roulette's default ε is 0.01** (`docs/explanation/known-limits.md` said 0.1; 0.01 since 0.2.0).
- **Why the photon loop runs tallymap's step schedule, re-measured** on an A100 with tallymap 0.9.0 (the comment cited
  L40S numbers from tallymap 0.6): against the item schedule, forward within 5 %, value and gradient up to 2.18x
  faster (SK 2.18x, HK 1.89x, WCTE 1.56x). No result moves.
- **The overlap-free export no longer refuses a mesh whose mother is not proved inside its own mother.** The
  placement check's mesh test counted every candidate of the mesh's mother holding a point of the mesh as a volume the
  mesh passes through, and a mother not proved inside its own mother (a containment the proofs cannot decide) has that
  ancestor among its candidates: it holds the whole mesh, as it should. The pair (ancestor, mesh) has no link in the
  navigator, so `lumen.compare.ownership.export`, and with it the ANNIE geometry check, raised "the placement check
  finds overlaps the navigator does not link". An ancestor is no longer counted; the conversion report's mesh line
  drops the pair. Transport is unchanged.
- **A fit no longer refuses data a cell of the model cannot produce.** A cell with no light in either run and counts
  in the data has no Poisson likelihood; `lumen.tools.fit` and `descend` raised "the data are impossible at the start
  values" and stopped. The Newton step, the information and the covariance always left such a cell out (its 1 / mu is
  0), so only the reported `nll` was affected: it now leaves the cell out of its sum as well, and `FitResult.dropped`
  is how many cells were left out. A caller who masked the data by hand to get past the refusal (a dark-sensor floor)
  can drop the mask and read `dropped` instead.
- **A length of 0 is a value now** (`ABSLENGTH`, `RAYLEIGH`, `MIEHG`, `WLSABSLENGTH`: their range is [0, inf), was
  (0, inf)), the infinite rate Geant4 reads from it - a mean free path of 0, so the photon interacts where it stands,
  and a table's end value is held beyond its knots. Files really hold such tables: Hyper-K's and IWCD's mPMT gel
  (`materials/SilGel/ABSLENGTH`) is 0 at both ends. The old range refused them at the load if a zero fell inside the
  detector's light, refused them in `Params.set` always - which crashed `python -m lumen.compare gradients` on
  Hyper-K and IWCD - and admitted them in a run. A negative length is still refused. `lumen.tools.Space` still needs
  positive values for a key it varies in log, and says so. In a run that rate is 1 / (the smallest normal float32), finite, so a
  path of 0 is not attenuated and a scaled 0 has a derivative of 0 (1 / 0 made both NaN).
  A scattering length (`RAYLEIGH`, `MIEHG`) of 0 where the detector's light evaluates the table is refused at the
  load: Geant4 scatters such a photon where it stands, step after step of length 0, and never ends it (lumen ran it
  to its vertex guard, 2^22 vertices, and reported it truncated). Give it a positive length.
- **A gradient family whose run raises is a failing row** carrying the error's message, and the check goes on: the
  families already done keep their rows and the record (or the shard's record) is still written. One family used to
  take the whole run's record with it.
- The validation report's charge section prints every row (the per-source ratios, the per-sensor agreement and the
  arrival times were left out).
- `load`'s refusal of float64 without JAX's 64-bit mode says when the precision came from the detector's own recipe,
  rather than naming a `precision=` the caller did not pass. The warning about loading a float64 detector in float32
  is now said once per call site (Python's own warning filter) instead of once per process.
- Corrected documentation: decision 3 is about the physics' float32 and points at decision 29 for the navigator's
  precision; `docs/dev/architecture.md`'s `load` and `simulate` signatures and the name `lumen.sources.photon_uniforms`;
  `simulate`'s docstring no longer promises a `"exact (source-position derivative)"` provenance (a source-position
  derivative is refused in this version); `lumen.geometry.clearance`'s docstring no longer calls the navigator's
  coefficients and band float32-only; `python -m lumen.compare --g4ref`'s help no longer offers a probe CSV, which
  only `compare geometry DET.lumen --probe-csv` takes.

### Added

- **The NEXT toy's wavelength-shifting case compares arrival times.** Its Geant4 reference (`tests/data/next_toy`,
  `tools/g4ref/next_toy.py reduce`, counts unchanged bit for bit) records each sensor group's mean time and time
  histogram; the test gates both with the charge check's two time tests (`stats.mean_time_test`, `stats.times`).
  `photons.detected` returns each sensor's `Tw_var` and `cov` (its charge's with its time-weighted charge). The case
  is float64 by the rule above (its 1 um coating), and is gated so. Its reference's times were late
  (g4ref's speed rule, fixed in 0.2.3).

- **References you build: `python -m lumen.compare reference list|build`, and the lumen and lumen-sim images.**
  A manifest's `recipes` say how each Geant4 (g4ref) or WCSim reference is made: the tool, the detector, its original
  GDML or its overlap-free export, the source config, one seed per manifest. `reference build NAME` (in the lumen-sim
  image: `tools/images/`, docs/howto/images.md) writes the inputs, compiles g4ref on first use, runs chunks of 100
  events of 1000 photons (`--jobs`; `--chunks A-B` for a batch array) and reduces them into
  `<LUMEN_DATA>/references/<name>-<key>/`, read-only once complete; the checks then find it, in either image. The key
  hashes the recipe, its input files, the tool's source and the image's tool chain (`/opt/lumen-sim/toolchain.json`,
  never the image digest). All 42 references of lumen, lumen-wc and lumen-tpc took 49.1 CPU-hours on AMD EPYC 7713
  cores. A g4ref chunk is the same bit for bit when rerun, on another CPU model (EPYC 7713 and 7542), and however the
  run is cut into chunks (1, 2 or 7). docs/howto/references.md.

- **The lumen and lumen-sim images are published: `ghcr.io/omaralterkait/lumen` and `lumen-sim`, tagged with the
  commit (`sha-<12 hex digits>`) and, for a release, its version.** `tools/images/lumen/Dockerfile` and `tools/images/lumen-sim/Dockerfile` (lumen-sim on lumen)
  define them, in place of the Apptainer definitions `lumen.def` and `lumen-sim.def`, which are gone. Every input is
  pinned: the base image by digest, Ubuntu's packages by an archive snapshot, every Python package by version,
  tallymap and WCSim by commit, Geant4's and ROOT's tarballs by sha256. `.github/workflows/images.yml` builds
  and pushes both for every pushed commit, lumen-sim on that commit's lumen by digest, builds a release tag as its
  version (no `latest`; a published tag is never moved) and lists the digests in the run's summary. The OCI labels
  `org.opencontainers.image.version` (the tag), `.revision` (the commit), `.source` and `.licenses` are set by the
  image, not inherited from Ubuntu's. `/licenses` in each image holds the licenses of what it carries.
  Apptainer users: `apptainer pull docker://ghcr.io/omaralterkait/lumen-sim:0.2.2`. A reference's key hashes the
  tool chain the image records, not the image, so the pulled image, its SIF and a local build give the same keys.
  ANNIE's WCSim and LArSoft environments stay recipes only, never published. docs/howto/images.md.

- **Geant4 events as a gated check: `python -m lumen.compare events NAME`, and events recipes.** A recipe may name an
  `events` table (rows of particle, energy, vertex, direction and seed; `tools/g4ref/events.py table` writes one) in
  place of `sources`: `reference build` runs each row as one g4ref particle-gun event with the recipe's flags and
  extracts it (`lumen.compare.event.extract`), one chunk per row, keyed and stored as the photon references (a partial
  one is usable). A manifest's `checks.events` entries name the detector, the events recipe, the `lights` and lumen's
  `samples`; per light the check gates lumen / Geant4 pooled over the events, and per event the count, the mean arrival
  time and the arrival-time distribution, each family at ALPHA over its tests (events x lights), by the rule
  `references.gated` applies (g4ref on the export gates). docs/explanation/validation.md. `tools/g4ref/events.py run`
  is gone: the recipe runs the events. SBND, 100 muons of 800 MeV and 100 electrons of 30 MeV on its export (the
  detector file's LAr scintillation and Cherenkov light): lumen / Geant4 0.99996 +- 0.00047 in scintillation (late
  fraction beyond 100 ns 0.7367 against 0.7368) and 0.99993 +- 0.00089 in Cherenkov light, every per-event test passing
  (NVIDIA H200). A recipe's prepared inputs are written again when a file it names changes (its stamp held the names,
  not the contents: an edited source config or events table was run as it was before).

- **Validation of polarisation end to end, Mie scattering at detector scale and the CPU target's reverse mode.** A pile
  of glass plates at Brewster's angle against the exact transmission with the polarisation carried through ten faces
  (0.68274; 0.55595 if it were dropped at each); two 10 m Mie cubes (forward/backward Henyey-Greenstein, one
  water-like), each slab's detected fraction and mean time against Geant4 10.7.4 (`tests/data/g4ref_mie_cube`, made by
  `tools/g4ref/mie_cube.py`); `jax.grad` on the CPU target against its forward mode.

- **`lumen.tools.toy_counts(model, space, x, *, seed)`**: one Poisson draw of the model's counts at `x`, its mean from
  `TRUTH_SEEDS` runs at the seeds `seed` .. `seed + TRUTH_SEEDS - 1`. This is the recipe `coverage` fits its toys from,
  so toy data never come from a seed the fit itself runs at; `coverage` calls it now, once per toy (each toy's truth is
  the mean of its own eight other seeds, so a coverage's numbers move slightly).
- **`Light.health.pushed`: the light a run pushed through a layer it does not resolve.** A photon between two faces
  closer than the navigator's band (a coating thinner than a few bands at float32) takes zero-length steps between
  them until the stuck rule pushes it past both, so nothing in the layer (a WLS shift, an absorption) happens to it.
  The weight of the photons pushed, once per run of zero-length steps, is now counted (not a fate: the balance is
  unchanged). It is 0 where every layer is resolved; above 0 the detector needs `precision="float64"`. Measured: the
  NEXT toy's `wls` case pushes 0.33 in float32 and none in float64. The light itself, and every other output, is
  unchanged.

- **The GDML viewer**: `python -m lumen.viewer FILE.gdml` (or a package's `package:name`, or `--recipe FILE.py:NAME`)
  converts and loads the detector and serves a page with its geometry in 3D and what lumen built: the reading of
  every material, surface and sensor group, the surface of each crossing, what lumen refuses and why, the tables
  against wavelength (`--range` shades the light's). Every drawn solid is compared with the solid lumen traces. It
  needs the `view` extra (`manifold3d`); three.js r128 ships with it (docs/howto/viewer.md). The page is served only
  under a random token in its address (`--token` sets it), and a port in use is reported before the detector is read.
- **The navigator's precision**: `lumen.load(..., precision="float64")` runs the navigator in float64: its
  coordinates and frames, CSG tables, roots and intervals, its tolerances, and the photon's position. The physics stays
  float32, and float32 stays the default. float32's tolerance at a decision is the band of the photon's ray, its
  start's coordinates plus the distance travelled, so a coating a few um thick at metres from the origin was stepped
  over or mis-tracked by photons that came from far: NEXT-100's TPB left its S2 light low at the PMTs and the SiPMs
  against nexus. In float64 NEXT-100 agrees with nexus. Measured again against Geant4 11.3.0 on NEXT-100's own GDML
  (`tools/g4ref`): in float64 Geant4 agrees with lumen per sensor group, in float32 it does not, worst from the far
  end of the drift, where the photons' paths are longest; float64 costs 5.4 times float32's time on an RTX 2080 Ti
  (WCTE, both speeds).
  float64 needs
  JAX's 64-bit mode (`JAX_ENABLE_X64=1`), and `load` refuses it otherwise; with the mode on, float32 runs are unchanged.
  The build cache keys a navigator by its precision (docs/dev/decisions.md, 29).
- **Skin sensors**: a `border_into` group's volume that no border sensor enters and whose own skin detects has that
  skin as its sensor, met where Geant4 picks it (entering from the volume's mother, or from a volume without a skin);
  leaving through it the skin is the surface and detects nothing, as InvokeSD's. nexus's photocathodes and
  SiPMs read so (G4OpticalParameters::SetBoundaryInvokeSD). A `border_into` group that binds nothing, neither a border
  into its volumes nor a detecting skin, is refused (it converted with no sensors).
- **Border surfaces across coincident faces**: a border between volumes that never touch as mother and daughter or as
  siblings was refused; it now holds where they meet across coincident faces, as Geant4 crosses from one straight
  into the other (a coating inside a tube against the gas beside it; a coating inside a mask inside a board against
  the gas, the faces composing through opaque volumes). It is read on any crossing between its own physvols, as
  Geant4's G4LogicalBorderSurface is, and refused when the optics compile if no coincident face joins them.
  NEXT-100's TPB coatings read.
- **GLISUR facet refraction**: a glisur ground dielectric_dielectric surface reads (it was refused), as Geant4's
  DielectricDielectric draws it: after the REFLECTIVITY / TRANSMITTANCE cut, a facet path whose facets reflect or
  refract with the Fresnel shares of the photon's own state, ending on either side of the surface. Its polish and both
  indices are weighted as a path (`surfaces/<S>/polish` is a key). NEXT-100's TPB surfaces read. Between matched
  indices a facet refraction keeps the direction (`lumen.rules.choices.INDEX_MATCH`); a unified ground
  dielectric_dielectric surface is still refused. lumen keeps the sign of a state's part in the plane of incidence
  where Geant4's DielectricDielectric takes its magnitude (`lumen.surfaces.polar`): unpolarised light is reflected and
  refracted as Geant4 draws it; a definite linear state that meets several facets of one surface is not.
- **The facet paths against Geant4 on one interface**: `tools/g4ref/boundary.cc` (Geant4 11.3.0) and its histograms in
  `tests/data/g4_boundary`, which `tests/unit/test_g4_boundary.py` compares with the lobes' own draws.
- **A recipe states the precision its detector needs**: `Recipe(..., precision="float64")` is stored in the detector
  file, and `lumen.load` uses it when you pass no `precision`, so a detector whose coatings need float64 (NEXT-100's
  TPB) is loaded right by itself; a `precision=` you pass still wins, and loading such a detector in float32 warns
  once (`lumen.api.PrecisionWarning`). A recipe that says nothing, and every detector file written before this,
  loads in float32 as before. `lumen.compare`'s charge and gradient checks now load at the detector's own precision
  unless their manifest entry names one.
- **`lumen.api.package_detector("package:name")`**: a detector package's detector as `lumen.convert` converts it (its
  recipe, GDML file and inputs, through the package's `prepare`, while the context is open), and
  `lumen.api.is_package_detector`, for a tool that reads a package's detector the way lumen does.

### Known limits

- A layer thinner than float32's contact tolerance (4 bands where it sits) is not resolved in float32: a WLS or
  sensor one makes its detector float64 (above); any other is stepped over, which changed no validated observable of
  the released detectors (docs/explanation/known-limits.md, "Thin layers": the origin dependence and the stuck push's
  residual weight are there too).
- Light born within one band of a face is located on a side neither lumen nor Geant4 can agree on (it is on the
  boundary): up to 9% in detected light, however the film is placed.

### Faster

- **A first fast run on a CPU**: building the clearance grid did a search and a one-element update per node-to-box
  distance, which a CPU runs slowly (up to 5e9 of them); each box is now evaluated densely over the blocks of nodes it
  reaches, and a CSG kind whose leaves differ widely in plane count is evaluated plane by plane instead of padded to
  the largest. The same grid bit for bit. With empty caches, on 32 CPU cores, HK takes 310 s (was 4528 s), WCTE
  490 s (2306 s), SK 130 s (1143 s), SBND 77 s (445 s); on an RTX 2080 Ti, SK 56 s (65 s) and HK 55 s (139 s).
- **A first fast run of a detector**: the diffusion jump's clearance grid evaluated every volume's box distance at
  every grid node within reach of it (SK: 33k boxes at 16.7M nodes); a box is now evaluated only on the blocks of
  nodes where it may lower the bound the leaf bounds already gave, the same grid bit for bit. The navigator's
  ownership proved one pose at a time and swept every mother's daughters twice: the poses of every pair of solids
  are proved together and the sweep runs once, the same ownership bit for bit. A cold first call (empty caches, 2^20
  photons) on an A100 takes 79 s on SK (was 222 s), 69 s on IWCD (265 s) and 102 s on HK (341 s); on an RTX 2080
  Ti 128 s on SK (was 511 s). The clearance grid is cached by content as before, so
  a warm cache was already fast. `tools/ci/gpu.sh` sets JAX's persistent compilation cache unless set.
- **Loading a detector of many placements**: a block of cells, a placement in each and a border per cell (a SuperFGD:
  each cube's core inside its drilled coating, fibers through the cubes), loaded in a time quadratic in its cells.
  A border's touching instances were found by scanning every instance of its two physvols, for each border: they are
  now reached from the physvol with fewer instances, through the other's instances by mother. The sibling sweep met
  every box beside a box along its axis (a whole layer of cubes, and every cube for a fiber along it): it now runs
  within tiles across that axis. A drilled solid's hole plan was redone for each placement: it is found once per
  solid. Loading is linear in the placements, and builds the same detector files, parts and navigator arrays. The
  full SuperFGD (192 x 56 x 192 cubes and their 58k fibers, 4.5 million volumes) converts in 18 min, loads in 6 min
  and builds its navigator in 4 min, in 21 GB of memory; a 24 x 16 x 24 block loads in 5 s (was 230 s).
- **Holed solids in the ownership**: a large union with holes was placed as its pieces each minus every hole (the
  pieces of NEXT-100's energy-plane copper plate), and a containment proof evaluated every hole of a holed solid
  (NEXT-100's PMTs against the plate's disc). A piece now keeps only the holes whose box meets its own, and a proof
  only those meeting the other solid's box at that pose: the same solids and the same ownership.
- **Re-emission spectra**: a wavelength shift rebuilt its spectrum's sampler and densities from the spectrum table at
  every re-emission, inside the photon loop (NEXT-100's TPB: passes over its knot intervals, held in each thread's
  local memory). They are made once per run, outside the loop, with the step's other operands
  (`Operands.emission`), and a re-emission looks them up: the same draws and weights to float32 rounding (a
  normalisation's sum is rounded in another order). `lumen.media.spectra.density` still reads the two knots of
  one energy's interval, so a source's wavelength draw inside the loop keeps no table of its own.
- **The navigator's BVH walk**: a node's two children were each tested when the walk reached them, the farther pushed
  whether or not the ray met its box: many of the node visits of a query in a volume of many daughters were boxes
  the ray missed, each reading three boxes. The children are now tested at their parent and only those the
  ray meets within the best event so far go on, the stack keeping each entry's distance to drop it once a nearer
  event is found: the same candidates in the same order, the same outputs bit for bit (every query of the traced
  states of NEXT-100, SK, WCTE and a tank). Per query on an A100: SK 123 -> 113 ns, the tank 4.3 -> 3.4 ns.
- **The photon loop on tallymap v0.9.0**: its kernel's lanes in a warp take their steps together, and lumen no longer
  caps the kernel's registers (tallymap ignores the cap now). The same outputs bit for bit (the seven released detectors
  and NEXT-100, both loops). Per run on an A100, 2^20 photons: MicroBooNE 1.50x faster, ANNIE 1.39x, SBND 1.30x, SK
  1.23x, WCTE 1.23x, IWCD 1.20x, HK 1.20x.
- **Relocation after a crossing**: going down into the daughter it had just found holding the ray, the walk tested
  that daughter's solid again, and going up out of a volume it searched that volume's daughters first. Neither is
  done now: the same volumes, the same outputs bit for bit. Per query on an A100: SK 104 ns (was 112), WCTE 96 ns
  (was 105).
- **A solid's leaves along a ray**: the scan for a solid's next membership change computed every leaf's intervals
  along the ray again at each endpoint it passed, twice (for the next endpoint, then for the membership past it). It
  now computes those of its first 8 leaves once per scan and reads them where the window meets the leaf's box (a torus
  leaf, whose intervals depend on the window, is still solved per window): the same intervals, the same outputs bit
  for bit. Per query on an A100: SK 75 ns (was 104), WCTE 62 ns (was 96).
- **A run's health sums**: each photon added its fates to the health's exact sums as it ended, while the other photons
  of its warp, mid-path, waited for those adds. The loop now returns each photon's fates and a launch of their own
  adds them: the same exact sums. Per photon on an A100: SK -16 %, WCTE -2 %.
- **A run's first launch holds the records an earlier run of its shape needed**: a run with values sized its first
  launch at one deposit record slot per photon row, so a detector whose photons append more records than that (SK:
  1.17 per photon) overflowed it and ran the whole photon loop again at the count's power of two, in every run. A
  run's first launch now starts at the most slots a launch of the same detector, layout and launch size ran with
  without overflowing (kept with the detector's parts), a shape already compiled; `records=` still comes first and is
  that run's own, never a later run's guess. The outputs are the same bit for bit. Per photon on an A100 (2^20
  photons, after a first run): SK 0.57 us (was 0.99), the others unchanged; the first run of a shape still runs
  again.
- **The gradient check runs blocks of seeds per launch**: each seed ran its own `simulate`, so every seed paid the
  photon loop's tail and the call's host overhead. A seed is now a block of photons with its own keys, and as many
  blocks as fit one launch (`api.CHUNK` photons) run in one `simulate`: a central family's 288 calls become 14 (16
  seeds). Per family: SK 117 -> 82 s on an RTX 2080 Ti and 83 -> 38 s on an A100, IWCD 152 -> 98 s (2080 Ti). The
  statistics are those of independent seeds as before, but the random streams change, so a family's recorded values
  move within their noise: the verdicts are the same over the families compared (SK, IWCD, NEXT-100).

### Pinned

- tallymap v0.9.2 (0.2.1 pinned v0.8.1). 0.9.1's `tm.max_cells(batch=)` states the records' memory under
  `jax.vmap` (the one memory plan, above), so lumen needs it; 0.9.2 no longer overstates a Records launch's fixed
  memory on the CPU (xla backend: lumen's deposit record 876 MB stated, now 18 MB), which refused a run on a machine
  with 1 to 2 GB free.

## 0.2.1 (2026-11-23)

### Results that change

- **A photon in a closed cavity of absorbing walls now ends.** At a surface whose reflectivity is exactly 0, the
  covered outcome is proposed at a share of the whole distribution, so the photon's reference weight falls and the
  roulette ends it. In 0.2.0 such a photon (inside a PMT whose walls absorb everything) kept its reference weight and
  was followed until the vertex guard, which could take millions of steps. Values and derivatives are unchanged within
  the Monte Carlo error.
- **The detector volume grows to where Geant4 transports the light**: while a photon leaving it enters a volume with
  RINDEX; it stops at a volume that absorbs light on entry. This is decided at conversion: convert a detector again to
  get it. The conversion summary names the volume.
- **The Geant4 export writes Geant4 10.7's scintillation keys** beside Geant4 11's (10.7 ignores the 11 keys and
  produced no scintillation). A GDML that has both is read as its Geant4 11 keys, giving the same light.

### New

- **Event displays on the detector's own layout** (`lumen.tools.layout`, `lumen.tools.plot.display`): planes for a
  TPC's light detectors, an unrolled cylinder for a tank, an equal-area sphere otherwise.
- **Many Geant4 events against lumen** (`lumen.compare.event.compare_events`, `lumen.tools.plot.compare_events`):
  pulls per sensor and per event, by display surface and sensor type. A group's per-event pulls use only the events in
  which it expects light. `tools/g4ref/events.py` makes the Geant4 events.

### Faster

- The first `simulate` on a warm cache of a detector with 43,212 sensors went from 384 s to 43 s.

### Pinned

- tallymap v0.8.1 (was v0.8.0).

## 0.2.0 (2026-11-20)

lumen 0.2 is a rewrite of the photon loop's outputs, of how a detector is described and of where the experiments'
detectors live. A 0.1 detector file, value set or calibration does not load: convert the detector again and save the
calibration again. The git history keeps the detail of every step.

### Results that change

- **Exact sums.** Every histogram cell, tangent and reverse cotangent is the correctly rounded float32 of the exact sum
  of what was added to it (0.1's fixed point set a tangent below its quantum to 0). A cell is exact or NaN, counted in
  `light.health.nonfinite`. `backend="xla"` sums exactly too.
- **The roulette's ε is 0.01** (was 0.1), on the photon's weight relative to its emission row; one ε, in `Controls`.
  Values and derivatives move within the Monte Carlo error; derivatives of surface reflectivities get tighter.
- **`speed="fast"` is the default**: in a Rayleigh-only medium the photon walks its own scatterings inside a ball the
  geometry proves empty. Exact in law, other random numbers; `speed="exact"` is the plain loop. A probe diagnostic
  runs exact; `Light.provenance` says which ran.
- **Other random numbers, the same law**: the unpolarised linear state is drawn like every other draw, and one
  dielectric reflectance serves every Fresnel branch.
- **One meaning of "detected".** `arrivals`, the histograms and the checks count the same deposit; under a model that
  applies the QE after tracking, SK's, WCTE's and ANNIE's arrivals are 1/0.68 of 0.1's (photoelectrons unchanged).
- **As in Geant4**: facet loops uncapped (G4OpBoundaryProcess); Cherenkov light spans its medium's RINDEX table; a
  user GROUPVEL times the photons.
- **No time cut**: every photon is followed until the roulette, absorption, escape or the vertex guard ends it, and
  every output counts all the light (a readout's gate sets only the time histogram's extent; light before or after
  it is in the early / late cells). `Controls.t_end` and `health.retired` are gone.
- **A time spread's fit range is derived** ([1/2, 2] times the set's width): time grids change, charges do not.
- **Errors from per-photon moments; no replicas**: `simulate` has no `replicas` and the charge histogram no replica
  axis (charge is (S, *axes)). `arrivals_error` and `lumen.readout.pe_error(light)` (at the run's values only) come
  from each cell's per-photon second moment (`Histograms.charge2`, `lumen.readout.grid.moment_error`): unbiased for
  i.i.d. photons, its own scatter about 15 % on a cell of tens of photons (41 % from 4 replicas). Arrivals move by the
  replica sum's float32 rounding. The checks (`compare.charge`, `overlaps`, `event`) read the moments of a
  `photons.Detected`; the gradient check's `--replicas` is `--seeds`.
- **`chunk` is a memory lever**: by default at most 2^20, smaller when the rows or the records do not fit (a launch
  whose records do not fit runs again, smaller); a given chunk whose records do not fit is refused.

### Added

- **One run entry**: `lumen.simulate(det, source, params, *, ..., diagnostics=(), truth=None, records=None)` returns a
  `Light`: `arrivals` and their error, `health` (a `Health` record, a pytree: `lost`, `abandoned`, `escaped`,
  `truncated`, `records`, `records_dropped`, `records_mismatch`, `nonfinite`, `invalid`), each modelled group's
  histograms (`light.group(name)`), `diagnostics` and `truth` (one row per detected photon, `lumen.readout.Truth`); an
  event axis with `events=E` (`light.event(e)`), labels on sources.
- **Deposit records.** The photon loop emits one record per deposit and the readout builds every output from them.
  Under `jax.jit` or `jax.vmap` their number is given, `simulate(records=)`, bounded by `health.records` of the run
  with values (`RecordsUnknown` without it). The readout runs per block of sensors that fits the device: Hyper-K's and
  DUNE FD1's time profiles run on an 11 GB GPU. A value run and the primal of its derivative agree bit for bit.
- **`simulate(..., reference=params0)`**: every random choice at the reference values, the light at the values given,
  so a finite difference converges to the derivative at a fixed seed.
- **Sensors**: `lumen.SensorGroup` (keyword-only past its name); several `border_into` groups; groups selecting on the
  id map's columns (`where=`); a readout gate per timed group; `Detector.sensor_table()`, a `SensorTable` in the
  arrivals' order; `lumen.readout.pe(light, params)`.
- **Sources**: `CherenkovSteps` and `ScintillationSteps` (Geant4's steps, energies in MeV), `FromArrays`,
  `@lumen.source`, `Point` and the other built-ins.
- **Physics**: G4OpWLS's delta time profile and WLSMEANNUMBERPHOTONS, Geant4 11's third scintillation component. Every
  re-emission (bulk WLS, a surface's) samples one emission record; the WLS spectrum is a parameter with a derivative.
- **Parts are values, no registries**: passed at load by their path, `lumen.load(path, parts={...})`: a medium model
  (`@lumen.medium_model`, `"materials/<M>"`) or a channel's phase function (`lumen.media.phase_function`,
  `"materials/<M>/<channel>"`, its keys `materials/<M>/<channel>/<name>`; without the polarised pair it declares
  `unpolarised=True`). A detector file records a part's name, never code; a run records the parts it read
  (`Light.provenance`'s `"parts"`, with "unpolarised" and "fast walk off"). Geant4's surface models are interaction
  values (parameters, continuing shares, deposits) read by one kernel, not hooks in 0.2 (docs/howto/extending.md).
- **Inputs**: Geant4-10 scintillation keys are translated wherever they enter (GDML, recipe, YAML), checked against
  Geant4 10.7.4's reading and recorded in the provenance, or refused (`TranslationRefused`). Unchecked or
  unsupported inputs are refused at conversion, naming what to change; nothing falls back silently.
- **YAML detectors**, converted like a GDML (`lumen.convert` takes a GDML with its recipe, or YAML files).
- **`lumen.tools`**: `Space`, `jacobian`, `fisher`, `fit` (Fisher scoring on a Poisson likelihood), `descend`,
  `profile`, `coverage`, `scan`, `check_gradient`, `lumen.tools.plot` (extra `plot`).
- **`lumen.compare`**, one command: `python -m lumen.compare charge|geometry|gradients|overlaps|report|export|gate`.
  `gate --package PKG` is the bitwise Monte Carlo gate over a package's manifest. The Geant4 comparisons gate on the
  overlap-free export of the detector's GDML (`export`), the original GDML's run reported beside it.
- **Reference data is fetched** from its release asset into `LUMEN_DATA` (default under `LUMEN_CACHE`) on first use and
  checked by sha256; `LUMEN_ASSETS` names a mirror of the assets.
- **For detector packages**: `lumen.DetectorEntry` (a package's `DETECTORS`, `lumen.convert("package:name")`) and
  `lumen.testing` (value-set, readout-gate and manifest checks, the notebooks' runner).
- **The CPU target**: without a GPU the photon loop compiles to C++ with OpenMP (`backend="cpu"`).
- **Overlaps are resolved statically**: a point belongs to one owner, level by level; the conversion reports
  overlapping placements, and the GDML export writes the resolution out.

### Migrating a 0.1 script

- **Formats**: detector files `lumen-detector/5`, calibrations `lumen-calibration/1` (tied to their detector file by
  its digest), value sets `lumen-sensor-values/1`. Older ones are refused: convert again, save calibrations again.
- **No registries.** `lumen.plugins`, the detector registry and `lumen.load("sk")` are gone: a detector is its file
  (`lumen.convert(...)` once, `lumen.load(path)`); one sensor model, `lumen:sensor` (was `lumen:pmt`).
- **A GDML that Geant4 refuses is refused**: run `python -m lumen.gdml.repair SRC DST` and convert `DST`. A detector
  volume placed more than once is refused, naming the common mother of its placements.
- **`simulate` takes a `lumen.sources.Source` only**; `Geant4Steps` is `CherenkovSteps` or `ScintillationSteps`
  (`edep` in MeV); `simulate_truth` and `lumen.diagnostics.run` are `simulate(truth=)` and `simulate(diagnostics=)`.
- **Records by attribute**: `light.health.lost` (was `health["lost"]`; `out_of_range` is `invalid`),
  `det.sensor_table().name`; public records are built by keyword. `Light.histograms` is `light.group(name)`,
  `lumen.tools.pe` is `lumen.readout.pe`.
- **No source-position derivative**: the moving-source method is removed for 0.2. A tangent on a field that moves where
  the light starts (a position, a direction, a photon list's rows, a source function's `method="moving_paths"`
  parameter) raises `GradientNotAvailable`; use a finite difference. With it go `Photons.drawn` and `Photons.dlogp`,
  `Source.drawn_direction`, `FromArrays(drawn=, dlogp=)`, `lumen.source(density=)` and `lumen.sources.grad_logpdf`
  (drop them; a direction density that depends on a parameter enters by `reweight`), and `check_source`'s
  `dlogp_error`.
- **Gone**: layered surfaces and thin-film photocathodes (`lumen:wls_film`, `lumen:thin_film`, `lumen:complex_index`,
  ...), the weight scale and `SumOverflow`, `CallableSource`, `lumen.validate` (now `lumen.tools` and
  `lumen.compare`), YAML writing and the Python builder, `lumen.gdml.import_gdml` (use `lumen.convert`).
- **`import lumen` no longer turns on JAX's persistent compilation cache** (set `JAX_COMPILATION_CACHE_DIR` yourself);
  every cache lives under `LUMEN_CACHE` (never HOME).
- **Pinned**: JAX 0.6.2 and tallymap v0.8.0 (installed from its git tag).

### The detectors left lumen

The experiments' recipes, value sets, reference manifests and comparisons moved to
[lumen-wc](https://github.com/OmarAlterkait/lumen-wc) (Super-K, WCTE, ANNIE, Hyper-K, IWCD) and
[lumen-tpc](https://github.com/OmarAlterkait/lumen-tpc) (SBND, MicroBooNE, ICARUS, DUNE):
`lumen.convert("lumen_wc:sk", out=..., data=...)`; a value set is a path or `<package>:<set>` (`lumen_wc:sk_r3600`).
lumen ships none (`examples/data/toy_pmt.json` is the toy).

## 0.1.3 (2026-11-11)

- tallymap 0.6.0, the final release (rc1 plus four fixes in its CPU backend and process spawning), installed from
  its tag v0.6.0; lumen accepts tallymap 0.6.x. The photon loop's results on the GPU are unchanged bit for bit.

- The developer documentation moved to `docs/dev/` (entry page `docs/dev/README.md`); this file replaces
  `docs/dev/migration.md`.
- Removed, unused by lumen and undocumented: `lumen.readout.grid.window_end`; `lumen.readout.hits.window_mass`,
  `window_horizon`, `poisson_nll_dark` and `first_hit_terms(horizon=)`; `Navigator.query(counts=, max_rounds=)`;
  `lumen.rules.optics.key_report` and `rt_sensor`, `lumen.validate.oracle.oracle_first_visible` and `mismatch`,
  `lumen.build.scene.check_partition`, `lumen.surfaces.polar.jones`, `lumen._core.safe.safe_norm` and
  `Compiled.is_single_convex` (test helpers, now in `tests/unit/helpers.py`).
- The geometry lowering's `dissolve` and `keep` options are removed: no build used them. The geometry check
  (`python -m lumen.validate.geometry`) now checks the geometry as simulated instead of a dissolved one.

Changed:

- Every material without a refractive index shares one opaque medium, by a general rule; the SBND and MicroBooNE
  recipes no longer bind theirs. The light is unchanged bit for bit on the five shipped detectors and no parameter key
  changes. A detector file converted again from SBND's or MicroBooNE's GDML differs in `materials.json` (those
  materials name the `geant4` optics model, not `lumen:opaque`), so a calibration saved against an earlier conversion
  of them is refused as made for another detector file: convert again and recalibrate, or keep the earlier file.

Fixed:

- JAX's persistent compilation cache stayed empty: JAX writes only programs that took over 1 s to compile, and each of
  lumen's compiles faster than that (the photon loop's heavy part is tallymap's CUDA kernel, cached by tallymap). lumen
  now caches every program, unless `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` is set. On the toy tank a new
  process's first `simulate` goes from about 22 s to about 9 s.

- A surface type with a value fixed by its model kept only the outcomes it had with every other parameter at 0.5, so
  under Geant4's chained cuts a unified dielectric_metal surface with a fixed EFFICIENCY lost its backscatter and
  Lambertian outcomes (no shipped detector had such a surface).
- A source-position derivative on a very large detector (about 40,000 sensors) could run out of GPU memory in the
  clearance estimate about the source: its rays now run in batches sized to a memory budget
  (`lumen.geometry.clearance.BYTES`, 1 GiB). The clearance values are unchanged.

## 0.1.2 (2026-11-11)

New:

- **Extending lumen** (`docs/howto/extending.md`, `examples/extending.py`): `lumen.Param` declares a parameter that
  becomes a `Params` key; a source, a sensor response, a medium model or a surface model is one function registered
  by name, with its parameters as keys; `lumen.validate.check_gradient` checks any derivative against finite
  differences on the same random numbers.
- `simulate(controls=, diagnostics=)`: the step limits and the per-photon diagnostics that `run.run` already took.
- One-line install from git: `pip install "lumen[cuda] @ git+https://github.com/OmarAlterkait/lumen.git"`. tallymap
  is installed from its tag (v0.6.0rc1); the `cuda` extra is `jax[cuda12]`.
- `lumen.validate`, `lumen.extend`, `lumen.diagnostics` and `lumen.plugins` are reachable after a bare `import lumen`.

Changed:

- **`FromArrays(drawn=True)` and a derivative that moves its photons.** With `wrt=["source/position"]` such a list now
  raises `GradientNotAvailable` unless it carries its direction density's gradient, `dlogp=` (N, 3). Before, lumen
  assumed every drawn list was isotropic: right for an isotropic list, silently wrong for any other (a cos^8 LED's
  position derivative was 5 times too small). To do: for isotropic directions pass `dlogp=jnp.zeros((N, 3))`, which
  gives the 0.1.1 result; for any other density pass grad_d log p (`lumen.sources.grad_logpdf`), or write the source
  as a function (`@lumen.source`). Every other source, detector file, sensor set and calibration is unchanged.
- **`Recipe.note` removed.** Nothing read it. A recipe written with `note=...` fails with a `TypeError`: drop the
  argument. WCSim's recipes also lost their `cathode_model` decision (a check that could not fail) and the sensor
  group's `name_prefix` setting (it equalled the default). Converted detector files are unchanged except the sensor
  set's JSON, which no longer lists `name_prefix`.
- **A border that starts outside the detector volume is dropped**, with the same warning as a border wholly outside,
  instead of raising "no adjacent world instances": Geant4 consults a border only for a photon in its first volume,
  and lumen tracks no light outside. Every detector that converted before converts to the same file. The reverse
  case, the detector volume into such a neighbour, still raises.
- A source function draws all its samples at once, so photon i is the same whatever the chunk size.

## 0.1.1 (2026-11-11)

Changed:

- The importer reads only Geant4's optical material keys by default. Any other material key is kept inert, with one
  grouped `InertKeysWarning`; `Recipe(material_keys=)` still reads more.
- A user GROUPVEL is no longer refused. It is not read, with a warning: photons are timed by RINDEX's group index
  (see [known limits](docs/explanation/known-limits.md)).
- Repair warnings are grouped by repair and object, with a count, and given once per conversion. Every occurrence
  stays in the detector file's report.
- `lumen.load(calibration=None)` is the nominal calibration.
- `simulate` refuses a callable source (or an array of photons) whose position is differentiated, with
  `GradientNotAvailable`; before, the derivative came out about 140 times too small, silently.
- `simulate` rescales very small source weights (largest below 2^-6) by an exact power of 2 and scales the outputs
  back. A source normalised to one photon was rouletted at its first event and rounded by the GPU's fixed-point sums.
  Weights of order 1 run unchanged, bit for bit.

Documentation: the health keys (`docs/reference/errors.md#health`), lost light at a junction of touching volumes,
split PMT interiors and `lumen:complex_index`, a large-detector timing, `CITATION.cff`.

## 0.1.0 (2026-11-10)

The first public release. Files and keys from the pre-release tag `0.0.1` are still read, with these renames:

| 0.0.1 | 0.1 | What an old file or key does |
|---|---|---|
| `surfaces/<S>/value` | `surfaces/<S>/sigma_alpha` (unified, rad) or `surfaces/<S>/polish` (glisur) | refused, naming the new key |
| a counting group's setting `eff`, key `sensors/<group>/eff` | `efficiency`, `sensors/<group>/efficiency` | a sensor set with `eff` is refused, naming the new setting; convert again |
| `Point(x=)`, `source/x` | `Point(position=)`, `source/position` | rename in scripts; positional use is unchanged |
| `SensorGroup.model` naming the surface reader (`lumen:geant4`, `lumen:counting`) | `SensorGroup.surface`; `model` is only the sensor model (`lumen:pmt`) | a `lumen-sensors/1` file is read as `lumen-sensors/2` |
| `build_options` in `detector.json` | removed (every build rewrite is a rule) | an empty one is read; a non-empty one is refused |
| health key `late` | gone (no time cut); `late` / `early` the time grid's overflow | – |

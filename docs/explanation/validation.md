# How the validation checks decide

`python -m lumen.compare` writes one record per quantity (value, error, z, pass) and the report is generated from them. This
page states the pass rules that are choices rather than plain statistics.

## Charge

- **Total charge.** The ratio of lumen's detected charge to the reference's, with both Monte Carlo errors, passes at
  |z| ≤ 3.
- **Per-sensor agreement.** The Pearson χ²/ndf over the sensors expecting at least 5 hits passes when it is within
  three standard deviations above its null:

      χ²/ndf ≤ null + 3·√(Var/ndf)

  Each sensor's term is (lumen − reference)² over the expected hits (the two samples' mean) plus lumen's Monte Carlo
  variance. That variance is each sensor's per-photon second moment (the sum over lumen's photons of the square of
  what each added to the sensor), known to the precision of its many photons, so the null and Var are Pearson's 1 and
  2. (An earlier estimate from 8 replicas put the null near 1.03: its noise sat in the denominator.)
- **Arrival times.** Per source, two tests at the ratio's level. The mean arrival time over every arrival (lumen's error
  from its photons' moments of the total and its time-weighted total, the reference's from its hits' spread) passes as
  the ratio does. The distribution of the times on the check's nodes passes Kolmogorov-Smirnov, lumen's sample size its
  effective number of photons. Splitting times onto nodes can only shrink the distance, so the binning needs no rule
  of its own. They gate where the ratio gates.

## Geant4 events

The events check (`python -m lumen.compare events NAME`) runs lumen on charged-particle events Geant4 simulated
(g4ref's particle gun, one event per row of an events recipe's table, `lumen.compare.recipes`): each event's charged
steps (with scintillation, also its neutral particles' energy deposits, as points) are lumen's sources and Geant4's hits its reference, one light at a time (scintillation, Cherenkov: lumen's
sources of that light against Geant4's hits of that origin). lumen runs each event twice on independent seeds, one
half choosing and weighting, the other compared (`lumen.compare.event.compare_events`). Per light:

- **Total.** lumen's light over Geant4's, pooled over the events, passes at |z| ≤ 3 (the charge check's ratio test:
  the summed counts' Poisson variance and lumen's Monte Carlo variance of the summed totals).
- **Per event.** Three families of tests, one test per event each: its count ((Geant4 − lumen) over the Poisson
  variance and lumen's variance), its mean arrival time and its arrival-time distribution (Kolmogorov-Smirnov), the
  last two as the charge check's. Each family is at the checks' level over the check's tests of that kind (events ×
  lights), the look-elsewhere the charge check takes over its sources × bands; an event with too few hits to reject
  at that level has no power and is reported. A family passes when no event fails and some event has power.

They gate by the rule below (g4ref on the export gates); an events recipe on the original GDML is reported.

## Geometry

Points in the detector's box and pairs straddling its surfaces are located by lumen and by Geant4's navigator, on the
overlap-free export (gated) and on the original GDML (reported). A point passes when both give it the same material
and the same optical surfaces: the skin surfaces of the volume it lies in and the border surfaces naming that
placement. Where lumen and Geant4 name different placements but agree on both, the point is counted and reported with
an example, not failed: two volumes of one material and the same surfaces are the same light. This is what happens
where siblings overlap by less than the contact tolerance, which lumen treats as touching and the export writes as it
is (ICARUS's wire-plane race tracks overlap its active volumes by 0.5 and 2.5 um), so Geant4 places the sliver in the
other sibling. A different material or different surfaces fails. Every point of the gated export must pass, outside
opaque meshes (a tessellated solid holds no point by design).

## Gradients

Each derivative is checked through `simulate` on the same seeds three ways: against a finite difference of the
light with the reference fixed (`simulate(reference=)`), which must agree exactly; the light reweighted from the
reference against the light run at the new values, which must agree within the Monte Carlo error; and the derivative
at the default roulette against one at a tiny roulette, likewise. At the edge of a range (a probability at 0 or 1)
the finite difference is one-sided. Reverse mode is compared with the same finite difference. The detailed pass
rules and why they were chosen are in [the developer notes on validation](../dev/validation.md).

## References

lumen follows Geant4 10.7.4, run by g4ref with the corrections listed in
[the references how-to](../howto/references.md#what-g4ref-changes-from-geant4-1074). One rule holds for every detector: the g4ref reference that gates
runs on the detector's overlap-free GDML, which `python -m lumen.compare export DETECTOR.lumen OUT.gdml` writes
from the detector file. lumen resolves overlapping volumes statically (a volume proved inside a sibling owns the region
they share, else the one placed first) and the export writes that resolution in Geant4's terms, so Geant4 navigates
the geometry lumen simulates. It rewrites only what really overlaps, the pairs and protrusions the conversion's
placement check reports (a contact within the tolerance is none); everything else is the detector file's own solids
and placements, so a detector without overlaps exports as it is. On a GDML whose volumes really overlap, Geant4's answer depends on the path each photon
takes, so the same sources run on the original GDML are reported beside the gate, never gated: the charge check shows
lumen against Geant4 on the original GDML, and Geant4 on the export against Geant4 on the original (the overlap
effect), and the geometry check probes both files. The geometry check's verdict counts the points in the detector
volume, the region lumen transports light in and the export resolves (lumen's scene as simulated places the point
inside it, or Geant4 places it in the detector's placement or one below it); points of the detector's box outside it
are counted and reported (`mismatch_outside_detector`), never failed. An
export product names its original run (`producer.export.original` in the manifest). MicroBooNE's wire planes overlap
`volTPCActive`: Geant4 on the export sees 0.792 of the light Geant4 on the original GDML sees. On a detector without real overlaps the ratio is consistent
with 1.

Any other simulation of a detector (the experiment's own software on another Geant4 build) is reported beside a
g4ref reference on the export as a cross-check, and gates where the detector has none (SK, the Hyper-K
configurations). ANNIE's WCSim runs on Geant4 10.1.3, which loses 7 to 8 % of the light reflected off the
inner-structure frame where g4ref and lumen agree (a navigation difference of that Geant4 build, measured with a
minimal Geant4 application): lumen's charge is 1.076 times WCSim's there. lumen 0.1.3 reported 1.003 because its
manifest scaled the frame's reflectivity by 0.8182 to match that loss; no reference is scaled to agree now. lumen-wc
no longer runs that cross-check: lumen-sim, where every reference is built, holds no Geant4 10.1.3. A
detector outside lumen's families, a private one included, uses the same commands and rule with its own manifest.

Every reference is built from a recipe (its tool, inputs, flags and seed) in `src/lumen/compare/references.json`, or
in its family's. The manifests record no sha256: a built reference names itself by its key
(`lumen.compare.recipes`), the sha256 of the recipe, the seed, every input file, the tool's source and the tool
chain lumen-sim records, and its `MANIFEST.json` lists them, so the same recipe and image rebuild the same key. One
of g4ref's corrections sets the photon's speed after a reflection: after a relocation into an overlapping sibling
volume it is the speed of the volume the photon continues in. This rule came first as a patch,
`tools/g4ref/velocity_after_relocation.patch`, which is kept as a historical record and is now part of g4ref.cc. It
changed no charge reference and moved only the arrival times of overlap toys (the table below: z of lumen against
Geant4's mean arrival time, measured when the rule came in).

| overlap toy | z without the rule | z with it |
|---|---|---|
| partT_AB | −5.31 | −0.82 |
| partTm_AB | −4.63 | −1.08 |
| vx3_ACB | −6.03 | −0.23 |
| partT_BA | −1.38 | −0.93 |
| partTm_BA | −1.21 | −0.68 |
| vx3_ABC | −1.18 | +0.79 |
| xl_AS | +2.29 | +0.58 |
| xl_SA | +0.29 | +0.00 |

The other toys' times are unchanged by the rule.

## How to regenerate the reports

The families' reports (lumen-wc's and lumen-tpc's `docs/validation-report.md`) come from one command,
`tools/validation/reports.sh`, run from a lumen checkout:

    LUMEN_IMAGE=lumen.sif LUMEN_SIM_IMAGE=lumen-sim.sif \
      tools/validation/reports.sh ../lumen ../lumen-wc ../lumen-tpc STORE OUT

The three trees must be clean, lumen on its release tag (`--allow-dev` lifts that, for a trial run) and each family
at the commit its report is committed onto: the report records that commit. The images are the release's
(`apptainer pull lumen.sif docker://ghcr.io/omaralterkait/lumen:VERSION`, and `lumen-sim`). STORE is `LUMEN_DATA`:
the references the checks read are built there in lumen-sim, or found built (docs/howto/references.md). It builds
the references, converts each detector once, runs every check entry of both manifests (charge, events and gradients
on a GPU, geometry in lumen-sim), writes `OUT/wc-validation-report.md` and `OUT/tpc-validation-report.md`, and
checks them (`tools/validation/check_reports.py`): every check wrote its record and exited as its role allows (a
gated check 0; a reported-only one 1 only when none of its rows gates, a check with nothing gated never passing),
no development or modified lumen, a clean family commit, no failing row, and totals that add up.

Without Slurm settings every step runs on this machine, one after another (it needs a GPU). With a batch system,
set the sbatch options of your site: `GPU_SBATCH` (a GPU task: its partition, account, `--gpus 1`, memory, time),
`CPU_SBATCH` (geometry, conversion, the report) and optionally `BUILD_SBATCH` (a reference build, whose
`--cpus-per-task` sets its parallelism); the script then submits job arrays with dependencies and returns. Set
`APPTAINER_BIND` to the directories the containers must see when apptainer does not mount them by default.
`--detectors "wcte sbnd"` runs only those detectors' checks (at least one of each family), a partial check of a
change.

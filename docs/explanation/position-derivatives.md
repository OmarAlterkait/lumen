# Derivatives in the source position

A tangent on a value that moves where the light starts (a source's position, a track's direction or length, a
charge's speed) runs the moving-source method inside `lumen.simulate`:

```python
def light(x):
    source = lumen.sources.Point(position=x, lam=400.0)
    return lumen.simulate(det, source, samples=1 << 20, seed=1).arrivals


arrivals, slope = jax.jvp(light, (x0,), (jnp.asarray([1.0, 0.0, 0.0]),))    # per metre in x
```

Moving a source with its random numbers held slides every path, and the plain derivative of the sampled light misses
the light that crosses an edge (a sensor's rim, a wall). The method holds every vertex of a path where it was drawn and
lets the photon's weight take the change instead, so an edge met at a vertex adds no missing term.

| source | position derivative |
|---|---|
| `Point` (isotropic), `ScintillationPoint`, `ScintillationSegment`, `ScintillationSteps` | yes |
| `CherenkovSegment`, `CherenkovSteps` (position, direction, length, speeds), `StoppingTrack` (position, direction, each piece's when bent, energy) | yes |
| `Point` with a `direction`, `FromArrays`, a source function's `method="moving_paths"` parameter | refused: a beam, or directions with no declared density, leave no drawn variable to hold a vertex with |

## What is exact

- **Edges met at a vertex:** sensor rims, walls, the switch between scattering first and reaching a wall first.
- **A track that crosses a surface** (a film, SBND's cathode, a wall): the photons' places move with the crossing, and a
  share of the photons starts at the segments' ends and crossings to carry the rest. Every crossing is found, however
  many a segment has. A step list's joint that lies on a face is one crossing. Where the light per length differs
  between the two steps at that joint, the light has a kink there and the derivative is a one-sided one. The exception
  is a Cherenkov track that leaves a body of another refractive index at a shallow angle, so that part of its cone
  points back at the face it just left (next section).
- **Start time, light yield and other weights** taken together with a position: the same run gives them.

Against finite differences (Fisher-projected, 32 seeds): an isotropic point in Super-K 0.96-1.03 +- 0.03, a step list
inside SBND 0.96-1.01 +- 0.03, Super-K's one-segment muon position 0.995-1.004 and energy 0.998 +- 0.003.

## What is not

**The shadow of a structure.** An edge a path passes *between* two vertices moves with the source, and its term is left
out: the outline of a PMT, a frame or a foil that hides part of a sensor. Nothing in the run warns of it. For a body
that blocks light, the derivative is the slope the light would have if its shadow stayed where it is. It can be off by
any factor, sign included: a black 8 cm foil in front of a 0.5 m sensor in a 1 m cell, slope of the sensor's light
towards the foil, per metre,

| source to foil | 4 cm | 8 cm | 16 cm | 32 cm |
|---|---|---|---|---|
| derivative | +0.14 | +0.55 | +0.56 | +0.280 |
| true slope | -2.68 | -0.09 | +0.48 | +0.273 |

*Glass and other transparent bodies count.* Light that passes just inside the outline of a body of another refractive
index is bent or reflected, light just outside goes straight on: the outline is an edge like a foil's, and its term is
left out too. (It is zero where the two indices are equal.) A scintillating track beside a glass shell (1.5 in 1.33), in
one direction: derivative -0.04, true slope +0.25. The outline's term computed by itself is the whole difference: 0.087
and 0.292 per metre along two axes, against 0.089 +- 0.003 and 0.293 +- 0.003 missing. It grows as one over the distance
to the outline. **A source that starts on a glass face** is the extreme: a Cherenkov step that leaves the shell's outer
face at 35 degrees to it has a derivative of 0.05 and 0.40 per metre along those axes and a true slope of 1.21 and 2.22.
Take a difference there. **A Cherenkov track through the whole shell** and out again, 0.3 m from its centre; the total
light's slopes (32 seeds), each with the true one:

| glass in water | speed | turned about its start | moved sideways |
|---|---|---|---|
| 1.5 in 1.33 | 2.350 +- 0.003, true 2.121 (11 % off) | 0.16 +- 0.04, true 0.02 | -0.07 +- 0.03, true -0.05 |
| both 1.33 | 2.255 +- 0.001, true 2.256 | 0.160 +- 0.001, true 0.160 | 0.107 +- 0.001, true 0.107 |

**A Cherenkov track that leaves glass at a shallow angle** is another such case, wherever it started: where its angle to
the face's normal and the cone's angle add up to more than 90 degrees, light sent back at the face within the first
millimetres passes its outline. It changes the derivative of the **total** light, and those in the speed and the
direction as well as the position. A 0.6 m track leaving a glass shell (1.5 in 1.33, radius 0.65 m) at 58 degrees to the
normal: speed 1.78 where 2.13 is true, rotation 0.36 where 0.12 is. At equal indices, or at 50 degrees, where no light
goes back, a short step there is right. Take a difference here too.

**Tracks that pass through a PMT.** Through-going tracks that miss the PMTs' insides follow their differences to 0-13 %
per sensor in Super-K and 2-11 % in WCTE. Tracks picked for the most crossings of touching solids, which run through
PMTs, do not: differences of 20 to 60 % per sensor in Super-K, mostly in the sensors next to the crossing, 10 to 40 % in
WCTE, and totals up to several times too large. Take differences of at most 1 cm for them.

*When to trust it.* Compare the source's distance to the nearest structure with the size of what it can shade:

| you want | source | trust the derivative? |
|---|---|---|
| light per sensor, a track | more than 0.5 m from any structure | yes, to 0-5 % |
| light per sensor, a track | 0.1 to 0.5 m from a wall or PMTs | along the wall to 10 %; towards it single sensors are off by a third |
| light per sensor, a point | more than 1 m away | yes, to 2-8 % |
| light per sensor, a point | 0.2 to 0.6 m away | along the wall to 3 % (Super-K), 15-25 % (SBND); towards it 15-35 % low |
| light per sensor, a point | less than 0.2 m away | no |
| the **total** light, or any sum over many sensors | within 2 m of Super-K's wall, 0.5 m of SBND's | no: too high by 1.3 to 20 times |
| sensors that see the source only through gaps (SBND: those beyond the cathode) | anywhere | no: leave them out, or take a difference |

Where the answer is no, take a finite difference: two runs at the same seed with `reference=` held. The steps used
here: an eighth of the distance to the structure to either side, at most 2 cm in SBND and 10 cm in Super-K.

*The measurements* (against such differences, 12 seeds of 2^20 photons; "scale" is the best factor between the
derivative's and the difference's per-sensor slopes, weighted by 1 / light, 1 where nothing is missing; "left over" the
root-mean-square of derivative minus difference over that of the difference, in the same weights). Super-K:

| source | scale towards the wall | scale along it | left over | total light, towards the wall: derivative, difference |
|---|---|---|---|---|
| Cherenkov, 5 m long, bulk (3 tracks) | | 0.99-1.02 | 2-10 % | |
| the same, 0.75 m from the barrel, parallel | 0.99 | 1.01-1.02 | 10 %, 3-5 % | +22400, +16900 |
| point, 1.7 m from a PMT | 0.96 | 0.97-0.99 | 16 %, 5-14 % | +24900, +18200 |
| point, 0.5 m from the barrel's PMTs | 0.81 | 0.97-0.99 | 38 %, 8-10 % | +106500, +38400 |
| point, 0.6 m under the top cap | 0.67 | 0.97-0.98 | 52 %, 10 % | +91100, +4500 |
| point, 0.23 m from a PMT | 0.83 | 0.95-0.97 | 36 %, 11-16 % | -233100, -119100 |

SBND, sensors on the source's side of the cathode:

| source | scale towards the structure | scale along it | left over | total light, towards it: derivative, difference |
|---|---|---|---|---|
| scintillating track, 0.5 m or more from everything | 0.95 +- 0.02 | 1.00-1.04 +- 0.02 | up to 12 % | +317000, +329000 +- 17000 |
| the same, 0.1 m in front of the PMTs, parallel | 0.94 | 0.91 | 32 %, 10-11 % | +2130000, +1010000 |
| point, 1 m from everything | 0.98 +- 0.03 | 0.93-1.02 +- 0.03 | up to 16 % | +21300, +17100 +- 1600 |
| point, 0.6 m from the cathode | 0.88 +- 0.11 | 1.02-1.12 +- 0.06 | up to 26 % | +9100, +8200 +- 800 |
| point, 0.17 m from the field cage | 0.9 +- 0.2 | 0.85-0.91 +- 0.03 | up to 29 % | -6300, -9700 +- 1600 |
| point, 0.18 m from a PMT's face | 0.79 | 0.74-0.85 | 45 %, 22-32 % | -200600, -85100 |
| point, 3 cm from the PMTs' plane | 0.29 | 0.91-0.92 | 93 %, 10 % | -181900, +45800 (wrong sign) |
| point, 9 cm from the cathode's foil | not resolved | 0.9-1.2 +- 0.15 | up to 36 % | -25400, -6600 +- 1300 |
| point, 4 cm from the cathode's foil | not resolved | 0.6-0.7 +- 0.3 | up to 55 % | -48700, -8200 +- 3600 |

A scale's error is below 0.01 where none is given. A track that crosses the cathode was not resolved: a difference over
the 3 mm its distance allows is 20 times noisier than the derivative.

The sensors **beyond SBND's cathode** see 0.3 to 0.7 % of a point's light, through gaps. Their light changes by its own
size when the source moves a few centimetres, and the derivative says it hardly changes: for a point 0.6 m from the
cathode one such sensor has a slope of 568 +- 40 where the derivative gives 0. In a sum weighted by 1 / light these few
photons outweigh all the rest (3 to 30 times for that point).

**Detectors with domes and mirrors around the PMTs (WCTE, IWCD).** Do not fit with their position derivative: it is
finite but its noise is not usable. Rays that a dome, a PMT's glass and a mirror send back and forth are focused and
stretched many times, and the derivative of a few of them outweighs all others. One point each, 5 x 10^5
photons, against differences at the same seeds (slope: the derivatives of all sensors fitted on their differences; sd:
one seed's scatter per sensor, per metre, for 10^5 photons emitted):

| | slope against differences | sd | without the two rules below | `health.unheld` |
|---|---|---|---|---|
| Super-K, 0.9 m from the wall | 0.998 +- 0.003 | 0.66 | 0.998 +- 0.003, sd 0.66 | 4.7 % |
| Super-K, (3, 2, 1) m | 1.01 +- 0.05 | 0.09 | 1.01 +- 0.05, sd 0.09 | 2.1 % |
| ANNIE, (0.2, 0.1, 1.5) m, x | 0.991 +- 0.007 | 15 | -0.9 +- 1.4, sd 1.7e4 | 1.0 % |
| IWCD | 0.81 +- 0.04 | 9.5 | no slope, sd 5e5 | 4.9 % |
| WCTE | 0.97 +- 0.20 | 660 | no slope, sd 4e9 | 5.2 % |

WCTE's light without a mirror reflection (two thirds) has a small noise (sd 1.1) and a slope of 0.92 +- 0.01: the
shadow terms of its mirrors are the likely rest. Use differences of runs (same seed, `reference=` held) there. In ANNIE
the sensors are right and their *sum* is not (1951 +- 60 against 833 +- 112 per m); beside a PMT, at (0.1, -0.4, 0.6) m,
single far sensors miss up to 5000 per m.

The two rules, each a trade of bias for noise (docs/dev/decisions.md, 34):

- *Near a focus.* Where optics narrow a beam below 0.4 (`FOCUS`) of the width it has in empty space, the end of a path
  moves with the beam in that direction instead of being held, and an edge that crosses the beam there leaves its term
  out: on a lens the slope is lost with the edge at the focus and exact one focal length away.
- *Stretched beams.* Where optics widen a beam past 10 times that width (`MAGNIFICATION`), its later vertices carry no
  derivative. `light.health.unheld` is the detected light this concerns, with the little a surface sends on from a ray
  that ran in its face. It says where to look, not how wrong the slope is: it is as large in Super-K, where it does no
  harm, as in WCTE. The scatter of the derivative over a few seeds tells them apart.

**An edge very close to where the light starts.** Within a thousandth of the detector's size (the diagonal of its whole
geometry: Super-K 7 cm, SBND 1 cm, a 5 cm cell 0.2 mm) the end of a path moves with the source instead of being held,
which keeps the noise finite for a track that crosses a surface. A sensor's rim inside that distance leaves its term
out; one outside it is exact. A world volume much larger than the detector makes this distance larger with it.

A ray that runs in a face to 0.02 degrees is not held there either (its crossing point is rounding in float32), so an
edge in that face that a source sees at such an angle leaves its term out of the slope across the face: a point under a
flush 0.5 m sensor, slope towards it per metre: 3.47 +- 0.10 at 50 um, where 2.04 is true, 1.96 +- 0.11 at 200 um and
2.01 +- 0.05 at 1 mm.

**Linearly polarised light on a rough metal** near grazing: 15 % on a toy. Unpolarised light is right.

## A slope is local: tracks that cross the cathode

The derivative is the slope at the point. Where a step list crosses SBND's cathode, each step has its own energy loss,
so the light beyond the cathode is a broken line in x with a corner at every joint, and the slope holds over less than
a step (about 0.5 mm). Over the 1 to 20 mm a fit moves, the light changes 10 to 15 % less than the slope says, and a fit
that uses the slope for a cathode-crossing muon quotes an energy error about 20 % too small. The fitted values are the
same. For such a track take the x column from a difference of runs about one standard error (2 cm) to either side, with
the same seed and `reference=` held.

## Cherenkov tracks made of short steps

The light of a step list is right at any step length. The noise of its position derivative is not: each joint between
two steps carries two large terms that cancel only as far as the two steps send light the same way. A muon in SBND,
noise relative to a difference of runs over 2 cm:

| step length | 1 mm | 4 mm | 17 mm | 50 mm | 132 mm | whole track |
|---|---|---|---|---|---|---|
| noise variance, against the difference's | 230-410 | 26-48 | 2-3 | 0.4-0.6 | 0.2 | 0.2-0.4 |
| light, against 1 mm steps | - | 0.0 % | -0.1 % | -0.2 % | +0.1 % | -9 % |

Secondary electrons (short steps, large bends) carry most of the noise and a small share of the light. For a muon's
position and direction, merge its steps into straight pieces of 5 to 15 cm (first point to last point) for the
derivative, and keep the full list, electrons included, for the light: leaving the electrons out of the light moves a
fitted start time by 0.3 to 0.9 of its error. Scintillation needs none of this: its noise does not depend on the step
length. A muon that slows down in water is one `StoppingTrack`, with no joint at all, or a bent one: only its bends are
joints. A 1 GeV muon in Super-K in 4 and 8 pieces, against same-seed differences: positions, energy and every bend right
to 2 %, at 0.02 to 0.3 times the difference's noise; steps of one speed each over the same pieces lose 6.7 and 2.6 %
of the light, and the noise of their last bend is 4.6 and 17 times the difference's.

## What is refused, and why

- **A second derivative through a position** (`jax.hessian`, a nested `jax.jvp`): the method carries first derivatives
  only. A fit's metric from first derivatives (Gauss-Newton) needs none.
- **`jax.jit`, or a `jax.vmap` over the positions, of a segment's or a step list's derivative.** The surfaces a segment
  crosses are found on the host, in 64-bit numbers, before the photons run, so its positions must be concrete:
  `jax.jvp`, `jax.jacfwd` and `jax.grad` of `simulate` work; the same under `jax.jit` raises `NotImplementedError`. A
  `Point` or `ScintillationPoint` works under `jax.jit` too. JAX's 64-bit mode need not be on.
- **A position tangent that reaches a photon loop outside `simulate`** (`lumen.run`, `Source.emit` of a segment).
- **Wavelength and refractive index**: a refraction point slides as the index changes, which this method does not hold (in
  a slab toy the plain derivative of the sampled paths missed 19 % of the wavelength derivative, from paths carrying 4 %
  of the light).

## The run

The method follows every scatter (no diffusion jump; `Light.provenance` speed `"exact (source-position derivative)"`),
and a share of its photons weighs nothing in value (1/32 for scintillation segments that cross a surface, half for
Cherenkov), so the light it returns has a value run's expectation but not its bits. One column on SBND takes about 12 s
for 2^20 photons on a 2080 Ti, a value run 2 s; columns share the photons, so one `jax.jacfwd` over all of them is the
cheapest where its arrays fit: each column holds the readout's cells once more (Super-K's timed hits, 13 columns of
2^18 photons: a peak of 4.3 GB, on an 11 GB card); where they do not, take fewer columns at a time. `jax.grad` needs
memory per GPU thread outside JAX's pool, up to 6.1 GiB for a track: on an 11 GB card set
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.4` before JAX starts (measured with Cherenkov and scintillation tracks in Super-K and
SBND; 0.5 leaves too little for SBND's scintillation light).

**Compile once.** The first call compiles for minutes; the next ones, at other positions, energies and seeds, take
seconds. A `StoppingTrack` of two pieces in Super-K (2^16 photons, one column, a 2080 Ti):

| | `jax.jvp` | `jax.grad` |
|---|---|---|
| first call, empty caches | 278 s | 237 s |
| first call of a new process, the caches of an earlier one (`LUMEN_CACHE`, `JAX_COMPILATION_CACHE_DIR`) | 71 s | 121 s |
| next calls | 0.5 s | 1.3 s |
| the first at 2^17 photons, after 2^16 | 112 s | 510 s |

So keep `samples` fixed through a fit: another number of photons compiles again. Keep both caches on a disk that outlives
the process (docs/howto/install.md).

# Roadmap

What is not built yet, with no release planned. A release that builds an item removes it from here and records it in
`CHANGELOG.md`.

- Refractive-index derivatives.
- The shadow term of the source-position derivatives (an edge a path passes between two vertices).
- A `CherenkovSteps` that takes its position derivative through longer straight pieces of itself and its light from
  every step (docs/explanation/position-derivatives.md, "Cherenkov tracks made of short steps"): the user merges the
  steps today.
- An emission-time profile carried to the readout instead of drawn per photon (less noise in each time bin).
- WLS2 (G4OpWLS2); the LUT, LUTDAVIS, dichroic and latent-facet finishes.
- Sensor electronics other than PMTs: SiPMs (X-ARAPUCA), LAPPDs with strips; afterpulses, cross-talk, saturation.
- Tracks and LAr recombination; geometry calibration.
- Open extension points: surface models, readout components, features, time profiles, re-emitting media.
- `lumen.estimate` (a cost estimate before a run), `Light.check()` and an eager warning on bad health,
  `Params.sensor(id, field)`.
- `lumen convert` and `lumen doctor` commands (the command line has `python -m lumen.compare` only).

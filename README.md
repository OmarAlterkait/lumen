# lumen

A differentiable optical-photon simulation for neutrino detectors, written in JAX.

lumen reads a detector from GDML and traces optical photons through it with Geant4's optical physics. It records the
light that reaches each sensor and turns it into photoelectrons, hit times, charges and PMT waveforms. It also gives
derivatives of those outputs with respect to the detector's parameters: absorption and scattering lengths, surface
reflectivities, PMT efficiencies and timing, the position of the light source, and so on. The geometry is the one
thing that is not a parameter.

What that is for:

- **Calibration.** Fit optical and PMT parameters to calibration data with gradients instead of scanning them.
- **Reconstruction.** Fit a vertex, a time or a light yield directly to the hit pattern.
- **Detector studies.** Change a value and simulate again without recompiling.

lumen is built for water Cherenkov detectors (Super-Kamiokande, WCTE, ANNIE) and liquid-argon TPCs (SBND,
MicroBooNE). It also works with any other detector you can describe in GDML. The experiments' recipes, PMT value sets
and comparisons with Geant4, WCSim and LArSoft live in two packages that depend on lumen, each with its own validation
report: [lumen-wc](https://github.com/OmarAlterkait/lumen-wc) and [lumen-tpc](https://github.com/OmarAlterkait/lumen-tpc).
lumen's own checks are in [its report](docs/validation/report.md).

**Status: 0.2.4.** The interfaces can still change; what changed between releases is in the [changelog](CHANGELOG.md).
lumen is not on PyPI (`pip install lumen` installs an unrelated package): install from GitHub as below.

## Start here

| You want to | Go to |
|---|---|
| simulate Super-K, WCTE, ANNIE, Hyper-K or IWCD | [lumen-wc](https://github.com/OmarAlterkait/lumen-wc): install, an event in Super-K compared with Geant4, notebooks |
| simulate SBND, ICARUS, MicroBooNE or DUNE | [lumen-tpc](https://github.com/OmarAlterkait/lumen-tpc): install, an event in SBND compared with Geant4, notebooks |
| learn lumen itself, or simulate your own GDML | this repository: install and the quick start below, then [the first hour](docs/tutorial/first-hour.md) and [your own detector](docs/howto/your-own-detector.md) |

## Install

Linux, Python 3.10 to 3.13 and, for full speed, an NVIDIA GPU with a CUDA 12 driver. In a fresh environment:

```bash
python -m venv lumen-env && source lumen-env/bin/activate
pip install "lumen[cuda,plot] @ git+https://github.com/OmarAlterkait/lumen.git@v0.2.4"   # no GPU: lumen[plot]
python -c "import jax, lumen; print(lumen.__version__, jax.devices())"                  # a CudaDevice on a GPU
export LUMEN_CACHE=/path/with/space/lumen-cache    # converted detectors and compiled kernels, kept between runs
```

[Installing lumen](docs/howto/install.md) covers running without a GPU, the caches and what to do when this fails.

### Or in a container

Instead of pip, lumen's container image holds everything lumen need to run: Python, JAX with CUDA 12, tallymap and
Jupyter. The code is not inside it: it comes from your clone, so one image serves any commit and your edits take effect.
The images are public on the GitHub Container Registry (no login), one per release, built by lumen's `images` workflow
from its `tools/images/`:

| Image | Holds | For | Size |
|---|---|---|---|
| `ghcr.io/omaralterkait/lumen:0.2.4` | Python 3.10, JAX 0.6.2 with CUDA 12, tallymap v0.9.3, Jupyter | simulating, fitting, the notebooks | 3.6 GB |
| `ghcr.io/omaralterkait/lumen-sim:0.2.4` | the above, plus Geant4 10.7.4, ROOT 6.26 and WCSim | building Geant4 and WCSim references | 4.9 GB |

```bash
apptainer pull docker://ghcr.io/omaralterkait/lumen:0.2.4          # writes lumen_0.2.4.sif (or: docker pull ...)
git clone --branch v0.2.4 https://github.com/OmarAlterkait/lumen.git
export LUMEN_CACHE=/path/with/space/lumen-cache && mkdir -p $LUMEN_CACHE
apptainer exec --nv -B $LUMEN_CACHE lumen_0.2.4.sif env PYTHONPATH=$PWD/lumen/src \
    python -c "import lumen, jax; print(lumen.__version__, jax.devices())"      # --nv: use the GPU
```

Every command on this page runs the same way, prefixed with `apptainer exec --nv -B $LUMEN_CACHE lumen_0.2.4.sif env
PYTHONPATH=...`. Run it from the directory that holds the clone: apptainer sees only your home, the current directory
and `/tmp`; bind (`-B`) every other directory a run reads or writes. [The images page](docs/howto/images.md) covers
Docker, the notebooks and pinning an image by digest.

## Quick start

The repository ships a toy detector, a 1 m cube of water with 8 small PMTs (`examples/data/example_tank.gdml`). Clone
the repository for it and run this from its top directory:

```bash
git clone --branch v0.2.4 https://github.com/OmarAlterkait/lumen.git && cd lumen
```

```python
import sys; sys.path.insert(0, "examples")
import lumen
from example_tank import detector

det = detector()                                          # converted from its GDML on first use, then loaded
src = lumen.sources.Point(position=(0.0, 0.0, 0.1), lam=400.0, n_photons=2e5)    # isotropic, 400 nm
light = lumen.simulate(det, src, samples=2**18, seed=0)   # 2^18 Monte Carlo photons

print(light.arrivals)                                     # expected photons reaching each PMT
print(light.arrivals_error)                               # their Monte Carlo standard errors
print(lumen.readout.pe(light, det.params()))              # expected photoelectrons per PMT
```

[The first hour](docs/tutorial/first-hour.md) explains these numbers and goes on to derivatives, a fit and a waveform.
Every page is listed in [the documentation index](docs/index.md); every command-line tool in
[the CLI page](docs/reference/cli.md).

## Citing

If you use lumen in a publication, please cite it as [`CITATION.cff`](CITATION.cff) says (GitHub's "Cite this
repository" button reads it).

## Licence

lumen is released under the [Apache License 2.0](LICENSE).

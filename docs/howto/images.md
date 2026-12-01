# The lumen and lumen-sim images

Two container images, defined in `tools/images/`:

| image | holds | for |
|---|---|---|
| `lumen` (`lumen.def`) | Ubuntu 22.04, Python 3.10, JAX 0.6.2 with its CUDA 12 plugin, tallymap v0.9.0, g++ (tallymap compiles its kernels' shims), the test, notebook and lint packages | running lumen, its unit tests, the MC gate, the docs' notebooks |
| `lumen-sim` (`lumen-sim.def`, on `lumen`) | Geant4 10.7.4 (sequential, GDML, every dataset), ROOT 6.26/16, WCSim e2dc7a48 with two patches (`tools/images/wcsim/`), the compilers | building the Geant4 and WCSim references the checks compare against ([references.md](references.md)) |

lumen itself is not inside either image: put a checkout's `src` on `PYTHONPATH` (or `pip install -e .` into a
writable environment), so one image serves every lumen commit, and the detector packages likewise.

## Build them

Apptainer (or Singularity) builds both without root (`--fakeroot`; where `/etc/subuid` lists no range for you,
Apptainer uses a root-mapped user namespace). The builds download Ubuntu, the Python wheels, Geant4's and ROOT's
source tarballs (their sha256 pinned in `lumen-sim.def`), Geant4's datasets and WCSim's source, so the build host
needs the network. Run them as batch jobs: `lumen` takes minutes, `lumen-sim` compiles Geant4, ROOT and WCSim.

```bash
cd tools/images
apptainer build --fakeroot lumen.sif lumen.def
apptainer build --fakeroot lumen-sim.sif lumen-sim.def      # reads lumen.sif from this directory
```

Put the build's temporary directory on a local disk with room for the ROOT build (`APPTAINER_TMPDIR`, about
15 GB) and the download cache off your home directory (`APPTAINER_CACHEDIR`).

## Use them

```bash
apptainer exec --nv lumen.sif env PYTHONPATH=$PWD/src python -m pytest tests/physics        # a GPU
apptainer exec lumen-sim.sif env PYTHONPATH=$PWD/src:../lumen-wc/src \
    python -m lumen.compare reference build sk-g4ref-export --package lumen_wc --jobs 16    # CPUs
```

`lumen-sim` sets `LUMEN_SIM_TOOLCHAIN=/opt/lumen-sim/toolchain.json`: the versions, source sha256 and build options of
Geant4, ROOT and WCSim (the commit and each patch's sha256), the compiler and the C library. A reference's key hashes
the parts of that file its tool uses (g4ref: Geant4 and the compiler; WCSim: those, ROOT and WCSim), never the image's
digest: an image rebuilt for a new JAX or a new WCSim patch gives g4ref references the same keys, so they are found
again; a different Geant4 build gives every reference a new key. `/opt/lumen-sim/build-stats.json` records
how long each part took to build; `/opt/lumen/pip-freeze.txt` every Python package's version.

## Sizes and build times

Measured (lumen-sim: a 64-core AMD EPYC 7713 node; lumen: 8 of its cores):

| | `lumen` | `lumen-sim` |
|---|---|---|
| SIF file | 3.58 GB | 4.87 GB |
| build | 3 min 48 s | 12 min 5 s (Geant4 166 s, ROOT 379 s, WCSim 29 s) |
| installed on top of `lumen` | | Geant4 1.5 GB (with its datasets), ROOT 314 MB, WCSim 35 MB |

WCSim is built into the image: 35 MB installed, 14.6 MB compressed (0.3 % of the SIF), 29 s to build.

# The lumen and lumen-sim images

Two container images, defined by the Dockerfiles in `tools/images/` and published for each release to the GitHub
Container Registry:

| image | holds | for |
|---|---|---|
| `ghcr.io/omaralterkait/lumen` (`tools/images/lumen/Dockerfile`) | Ubuntu 22.04, Python 3.10, JAX 0.6.2 with its CUDA 12 plugin, tallymap v0.9.3, g++ (tallymap compiles its kernels' shims), the test, notebook and lint packages | running lumen, its unit tests, the MC gate, the docs' notebooks |
| `ghcr.io/omaralterkait/lumen-sim` (`tools/images/lumen-sim/Dockerfile`, on `lumen`) | Geant4 10.7.4 (sequential, GDML, every dataset), ROOT 6.26/16, WCSim e2dc7a48 with lumen's four patches (`tools/images/wcsim/`), the compilers | building the Geant4 and WCSim references the checks compare against ([references.md](references.md)); lumen and g4ref in one container, as the geometry check runs g4ref beside lumen |

lumen itself is not inside either image: put a checkout's `src` on `PYTHONPATH` (or `pip install -e .` into a
writable environment), so one image serves every lumen commit, and the detector packages likewise. Every commit
pushed to lumen's repository is published as `sha-<12 hex digits of the commit>`, a release as its version
(`0.2.4`, built from the release tag: its own digest); a published tag is never moved, and there is no `latest`. The
image's labels say which: `org.opencontainers.image.version` is that tag, `.revision` the commit, `.source` lumen's
repository and `.licenses` the licenses of what it carries (`apptainer inspect`, `docker inspect`).

## Pull them

```bash
docker pull ghcr.io/omaralterkait/lumen-sim:0.2.4
apptainer pull docker://ghcr.io/omaralterkait/lumen-sim:0.2.4         # writes lumen-sim_0.2.4.sif
```

A tag names what was pushed under it; a digest names the bits. To be sure of the bits, refer to the image by its
digest, which the release's `images` workflow run lists in its summary (and `docker buildx imagetools inspect` prints):

```bash
apptainer pull lumen-sim.sif docker://ghcr.io/omaralterkait/lumen-sim@sha256:<digest>
```

## Use them

Apptainer mounts only your home, the current directory and `/tmp` into the container: bind every other directory a
run reads or writes, `-B $LUMEN_CACHE` at least (converted detectors, kernels, references; it must exist: `mkdir -p
$LUMEN_CACHE`), or the run stops with "Read-only file system". The environment passes in: a `TMPDIR` or
`JAX_COMPILATION_CACHE_DIR` outside those needs its `-B` too (else "ptxas ... Could not open output file"). From lumen's clone, and from a directory holding the clones of lumen and lumen-wc:

```bash
apptainer exec --nv -B $LUMEN_CACHE lumen_0.2.4.sif env PYTHONPATH=$PWD/src python -m pytest tests/physics     # a GPU
apptainer exec -B $LUMEN_CACHE lumen-sim_0.2.4.sif env PYTHONPATH=lumen/src:lumen-wc/src \
    python -m lumen.compare reference build sk-g4ref-export --package lumen_wc --jobs 16      # CPUs
docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=/w/src ghcr.io/omaralterkait/lumen:0.2.4 \
    python -m pytest tests/physics
```

The families' notebooks run the same way, without pip, from clones of lumen and the family at the same release,
side by side:

```bash
apptainer pull docker://ghcr.io/omaralterkait/lumen:0.2.4          # writes lumen_0.2.4.sif (3.6 GB)
mkdir -p $LUMEN_CACHE
git clone --branch v0.2.4 https://github.com/OmarAlterkait/lumen.git
git clone --branch v0.2.4 https://github.com/OmarAlterkait/lumen-tpc.git
apptainer exec --nv -B $LUMEN_CACHE lumen_0.2.4.sif env PYTHONPATH=$PWD/lumen/src:$PWD/lumen-tpc/src \
    jupyter nbconvert --to notebook --execute --output-dir out lumen-tpc/notebooks/00_quickstart.ipynb
```

Nothing there is pip-installed, so no package metadata exists: `lumen.__version__` comes from the clone's git tag,
and each family's `__version__` from its source.

`lumen-sim` sets `LUMEN_SIM_TOOLCHAIN=/opt/lumen-sim/toolchain.json`: the versions, source sha256 and build options of
Geant4, ROOT and WCSim (the commit and each patch's sha256), the compiler and the C library. A reference's key hashes
the parts of that file its tool uses (g4ref: Geant4 and the compiler; WCSim: those, ROOT and WCSim), never the image
or its format: the image pulled from the registry, the SIF Apptainer makes of it and an image you build yourself from
the same Dockerfile give the same keys, and an image rebuilt for a new JAX or a new WCSim patch gives g4ref
references the same keys, so they are found again; a different Geant4 build gives every reference a new key.
`/opt/lumen-sim/env.sh` holds the image's environment for a shell to source, `/opt/lumen-sim/build-stats.json` how
long each part took to build, `/opt/lumen/pip-freeze.txt` every Python package's version. `/licenses` holds the
licenses of lumen, tallymap, Geant4, ROOT and WCSim, and a note on the CUDA libraries (NVIDIA's wheels, under
NVIDIA's licenses).

### Environments that are recipes only

Two reference environments are not published, and no image here holds them:

- ANNIE's WCSim reference ran ANNIEsoft's WCSim in ANNIE's own public image (`docker.io/anniesoft/wcsim`, pinned by
  the digest in its manifest entry); the reference is a fixed product.
- lumen-tpc's LArSoft cross-check runs in your own LArSoft install (for example from CVMFS); nothing of it ships.

[references.md](references.md) says how each is made.

## Build them

Every input is pinned: the base image by digest, Ubuntu's packages by an archive snapshot (`UBUNTU_SNAPSHOT`,
snapshot.ubuntu.com), every Python package by version (`tools/images/lumen/requirements.txt`, installed without
resolving), tallymap and WCSim by commit, Geant4's and ROOT's source tarballs by sha256. The builds download all of
these, so the build host needs the network. Build from the repository's root: `lumen`, the tool chain
(`lumen-sim-toolchain`: Geant4, ROOT and WCSim compiled on the same pinned Ubuntu, with the same packages), then
`lumen-sim`, which copies the tool chain's `/opt` directories onto `lumen`:

```bash
docker build -f tools/images/lumen/Dockerfile -t lumen .
docker build -f tools/images/lumen-sim-toolchain/Dockerfile -t lumen-sim-toolchain .
docker build -f tools/images/lumen-sim/Dockerfile --build-arg LUMEN=lumen --build-arg TOOLCHAIN=lumen-sim-toolchain \
  -t lumen-sim .
apptainer build lumen-sim.sif docker-daemon://lumen-sim:latest        # a SIF of it, if you want one
```

`lumen` and `lumen-sim` take minutes; the tool chain compiles Geant4, ROOT and WCSim (15 minutes on 64 cores; 50 to 80
minutes on GitHub's 4-core runners) and needs about 5 GB of disk for the three build trees. `LUMEN` and `TOOLCHAIN` name
the images to build on: the published ones by digest (`--build-arg LUMEN=ghcr.io/omaralterkait/lumen@sha256:<digest>`,
`TOOLCHAIN=ghcr.io/omaralterkait/lumen-sim-toolchain@sha256:<digest>`) skip the compilation and give lumen-sim the same
contents as the release's.

The workflow `.github/workflows/images.yml` runs on every push (and by hand): it builds `lumen` and pushes it as
`sha-<commit>` (a `vX.Y.Z` tag: as `X.Y.Z`), builds `lumen-sim` from that `lumen` and the tool chain (by digest) and
pushes it likewise, and lists both digests in the run's summary. The tool chain is built only when its inputs change
(`tools/images/lumen-sim-toolchain/`, `tools/images/wcsim/`, `tools/images/apt-install.sh`): its image is tagged `in-<16
hex digits of their hash>`, and a run whose inputs already have an image uses it. `lumen-sim` is built with `docker
buildx bake` (`tools/images/docker-bake.hcl`) on lumen's build steps rather than on the pushed `lumen` image, whose
digest changes with every commit's labels: lumen's steps come from the cache, so `lumen-sim`'s own steps are cached too,
and the workflow checks that the `lumen-sim` it pushes starts with exactly the pushed `lumen`'s layers. Layers are
cached in the registry (`ghcr.io/omaralterkait/lumen-buildcache`), for every branch and tag. A release tag's run does
not wait for the branch run of its commit. The tag is passed to the build as `IMAGE_VERSION` and the commit as
`IMAGE_REVISION`, for the labels; a local build without them is labelled `unversioned`. A tag already published for the
same commit is not rebuilt; one published for another commit is refused.

## Sizes and build times

Measured on Apptainer builds of these Dockerfiles' steps (64-core AMD EPYC 7713; the registry stores the layers
compressed):

| | `lumen` | `lumen-sim` |
|---|---|---|
| SIF file | 3.58 GB | 4.87 GB |
| build | 2 min 53 s | 14 min 36 s (Geant4 171 s, ROOT 523 s, WCSim 29 s) |
| installed on top of `lumen` | | Geant4 1.4 GB (with its datasets), ROOT 314 MB, WCSim 35 MB |

On GitHub's 4-core runners (`images` workflow), a push that changes the tool chain's inputs takes 1 h 14 min, the tool
chain's compilation 60 min of it (Geant4, ROOT, WCSim); a push that changes neither the tool chain's nor lumen's inputs
takes 1 min 5 s, every step cached (`lumen-sim` copies the tool chain's directories onto `lumen`).

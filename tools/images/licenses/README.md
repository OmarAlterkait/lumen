# Licenses of what the lumen images hold

| folder | project | license |
|---|---|---|
| `lumen/` | lumen (its source is not in the image; this is the image definitions' license) | Apache-2.0 |
| `tallymap/` | tallymap v0.9.2, installed in `/opt/lumen` | Apache-2.0 |
| `geant4/` (lumen-sim) | Geant4 10.7.4, built into `/opt/geant4` with its datasets | the Geant4 Software License |
| `root/` (lumen-sim) | ROOT 6.26/16, built into `/opt/root` | LGPL 2.1 or later (`LICENSE`, `LGPL2_1.txt`) |
| `wcsim/` (lumen-sim) | WCSim e2dc7a48 with lumen's patches, built into `/opt/wcsim` | MIT |

The Geant4, ROOT and WCSim files are copied from the sources the image was built from. Their source is public at the
pinned versions (`tools/images/lumen-sim-toolchain/build.sh` in lumen names the tarballs, their sha256 and WCSim's commit;
lumen's patches to WCSim are in `tools/images/wcsim/`).

**CUDA.** CUDA, cuDNN, NVRTC and the other NVIDIA libraries come as NVIDIA's pip wheels (`nvidia-*-cu12`), the
dependencies of `jax[cuda12]`, installed unmodified in `/opt/lumen`. They are under NVIDIA's proprietary licenses
(`LicenseRef-NVIDIA-Proprietary`), whose text each wheel carries in `*.dist-info/licenses/License.txt` under
`/opt/lumen/lib/python3.10/site-packages/`. `/opt/lumen/pip-freeze.txt` lists every Python package's version; each
package's license is in its own `*.dist-info`.

Ubuntu's packages carry their copyright and license in `/usr/share/doc/<package>/copyright`.

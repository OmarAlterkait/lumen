#!/bin/bash
# Build Geant4, ROOT and WCSim into /opt/{geant4,root,wcsim} from their pinned sources (the build stage of
# lumen-sim-toolchain/Dockerfile, run in /opt/src with WCSim's patches in /opt/src/wcsim-patches), and write
# /opt/lumen-sim: toolchain.json (what a reference's key hashes, lumen.compare.recipes), env.sh (the environment, as
# lumen-sim/Dockerfile's ENV sets it), build-stats.json and the three projects' licenses.
set -euo pipefail
G4=10.07.p04; G4_SHA=66bb263042af5e122034c29935b89908c45b85f30d2e9e3c454805b99a603e29
ROOT=6.26.16; ROOT_SHA=5defb828d382649dc689440550f8241476a4071e0f0c6029697163baddb29e7b
WCSIM=e2dc7a48b1f83c74a541123542606a90d7b67a6f
N=$(nproc)
cd /opt/src

t0=$(date +%s)
curl -fsSL -o g4.tgz https://geant4-data.web.cern.ch/releases/geant4.$G4.tar.gz
echo "$G4_SHA  g4.tgz" | sha256sum -c
tar xzf g4.tgz
G4_OPTS="-DCMAKE_BUILD_TYPE=Release -DGEANT4_BUILD_CXXSTD=17 -DGEANT4_USE_GDML=ON -DGEANT4_BUILD_MULTITHREADED=OFF \
  -DGEANT4_INSTALL_DATA=ON -DGEANT4_INSTALL_EXAMPLES=OFF -DGEANT4_USE_SYSTEM_EXPAT=ON -DGEANT4_USE_SYSTEM_ZLIB=ON"
# shellcheck disable=SC2086
cmake -S geant4.$G4 -B g4b -DCMAKE_INSTALL_PREFIX=/opt/geant4 $G4_OPTS
cmake --build g4b -j"$N" && cmake --install g4b

t1=$(date +%s)
curl -fsSL -o root.tgz https://root.cern/download/root_v$ROOT.source.tar.gz
echo "$ROOT_SHA  root.tgz" | sha256sum -c
tar xzf root.tgz
ROOT_OPTS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -Dx11=OFF -Dopengl=OFF -Dxrootd=OFF \
  -Dbuiltin_xrootd=OFF -Droofit=OFF -Dtmva=OFF -Dpyroot=OFF -Dmathmore=OFF -Dhttp=OFF -Dwebgui=OFF -Droot7=OFF \
  -Ddavix=OFF -Dfftw3=OFF -Dmysql=OFF -Dpgsql=OFF -Dsqlite=OFF -Dssl=OFF -Dimt=OFF -Dgdml=OFF -Dclad=OFF \
  -Dvdt=OFF -Dasimage=OFF -Dgviz=OFF -Dfitsio=OFF -Dtesting=OFF -Dspectrum=OFF"
# shellcheck disable=SC2086
cmake -S root-$ROOT -B rb -DCMAKE_INSTALL_PREFIX=/opt/root $ROOT_OPTS
cmake --build rb -j"$N" && cmake --install rb

t2=$(date +%s)
# WCSim: the commit the WC references name, with lumen's patches (a GDML writer; the stepping action's boundary cast,
# which crashes on Geant4 10.7; HyperK's obsolete-geometry exit removed; the C++ standard ROOT needs; g4ref's
# correction of Geant4 10.7's photon speed after a boundary step); built against the Geant4 and ROOT above
git clone -q https://github.com/WCSim/WCSim.git wcsim-src
git -C wcsim-src checkout -q $WCSIM
for p in /opt/src/wcsim-patches/*.patch; do git -C wcsim-src apply "$p"; done
bash -c ". /opt/root/bin/thisroot.sh; . /opt/geant4/bin/geant4.sh; \
  cmake -S wcsim-src -B wb -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/wcsim -DWCSim_Geant4_UIVis=OFF && \
  cmake --build wb -j$N && cmake --install wb"
t3=$(date +%s)

mkdir -p /opt/lumen-sim/licenses/{geant4,root,wcsim}
cp geant4.$G4/LICENSE /opt/lumen-sim/licenses/geant4/
cp root-$ROOT/LICENSE root-$ROOT/LGPL2_1.txt /opt/lumen-sim/licenses/root/
cp wcsim-src/LICENSE /opt/lumen-sim/licenses/wcsim/
python3 - "$G4" "$G4_SHA" "$G4_OPTS" "$ROOT" "$ROOT_SHA" "$ROOT_OPTS" "$WCSIM" "$((t1-t0))" "$((t2-t1))" "$((t3-t2))" "$N" <<'PY'
import hashlib, json, pathlib, platform, subprocess, sys
g4, g4sha, g4o, root, rootsha, rooto, wcsim, tg4, troot, twc, n = sys.argv[1:]
run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
patches = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pathlib.Path("/opt/src/wcsim-patches").glob("*.patch"))}
tool = {"geant4": {"version": "10.7.4", "tarball": f"geant4.{g4}.tar.gz", "sha256": g4sha, "options": g4o.split()},
        "root": {"version": root, "sha256": rootsha, "options": rooto.split()},
        "wcsim": {"repository": "https://github.com/WCSim/WCSim", "commit": wcsim, "patches": patches},
        "compiler": run("g++", "--version").splitlines()[0], "glibc": run("ldd", "--version").splitlines()[0],
        "os": run("sh", "-c", ". /etc/os-release; echo $PRETTY_NAME"), "machine": platform.machine()}
json.dump(tool, open("/opt/lumen-sim/toolchain.json", "w"), indent=1, sort_keys=True)
json.dump({"build_seconds": {"geant4": int(tg4), "root": int(troot), "wcsim": int(twc)}, "cores": int(n)},
          open("/opt/lumen-sim/build-stats.json", "w"), indent=1)
PY
# the environment, for a shell to source; lumen-sim/Dockerfile sets the same variables as ENV and checks them
{ echo "export ROOTSYS=/opt/root"
  echo "export PATH=/opt/geant4/bin:/opt/root/bin:/opt/wcsim/bin:\$PATH"
  echo "export LD_LIBRARY_PATH=/opt/geant4/lib:/opt/root/lib:/opt/wcsim/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
  echo "export CMAKE_PREFIX_PATH=/opt/geant4:/opt/root"
  /opt/geant4/bin/geant4-config --datasets | awk '{print "export " $2 "=" $3}'
} > /opt/lumen-sim/env.sh
cat /opt/lumen-sim/env.sh /opt/lumen-sim/build-stats.json
du -sh /opt/src /opt/geant4 /opt/root /opt/wcsim
rm -rf /opt/src

# lumen-sim: the lumen image with the Geant4 tool chain the reference recipes run in: Geant4 10.7.4 (sequential, GDML,
# every dataset), ROOT 6.26/16, WCSim e2dc7a48 (WCSim/WCSim, with the patches in tools/images/wcsim/), and the
# compilers (g4ref is compiled from lumen's source on first use, in the same container as lumen). Geant4's and ROOT's
# tarballs are pinned by sha256, WCSim by commit, Ubuntu's packages by the lumen image's archive snapshot.
# /opt/lumen-sim/toolchain.json identifies the tool chain; a reference's key hashes the parts of it the reference's tool
# uses (lumen.compare.recipes), never the image. Geant4, ROOT and WCSim are compiled in their own image,
# lumen-sim-toolchain (tools/images/lumen-sim-toolchain/), rebuilt only when its inputs change; this image copies their
# /opt directories onto lumen. Build from the repository's root, on the lumen and toolchain images
# (docs/howto/images.md):
#
#   docker build -f tools/images/lumen-sim/Dockerfile \
#     --build-arg LUMEN=lumen --build-arg TOOLCHAIN=lumen-sim-toolchain -t lumen-sim .
ARG LUMEN=lumen
ARG TOOLCHAIN=lumen-sim-toolchain

FROM ${TOOLCHAIN} AS toolchain

# lumen with what Geant4, ROOT and WCSim need to run and, for g4ref and WCSim's ROOT dictionary, to compile against
FROM ${LUMEN}
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
RUN apt-install build-essential cmake libxerces-c-dev libexpat1-dev zlib1g-dev liblzma-dev libzstd-dev liblz4-dev \
    libxxhash-dev libpcre3-dev libfreetype6-dev libgsl-dev libtbb-dev
COPY --from=toolchain /opt/geant4 /opt/geant4
COPY --from=toolchain /opt/root /opt/root
COPY --from=toolchain /opt/wcsim /opt/wcsim
COPY --from=toolchain /opt/lumen-sim /opt/lumen-sim
RUN mv /opt/lumen-sim/licenses/* /licenses/ && rmdir /opt/lumen-sim/licenses

ENV ROOTSYS=/opt/root \
    PATH=/opt/geant4/bin:/opt/root/bin:/opt/wcsim/bin:$PATH \
    LD_LIBRARY_PATH=/opt/geant4/lib:/opt/root/lib:/opt/wcsim/lib \
    CMAKE_PREFIX_PATH=/opt/geant4:/opt/root \
    G4NEUTRONHPDATA=/opt/geant4/share/Geant4-10.7.4/data/G4NDL4.6 \
    G4LEDATA=/opt/geant4/share/Geant4-10.7.4/data/G4EMLOW7.13 \
    G4LEVELGAMMADATA=/opt/geant4/share/Geant4-10.7.4/data/PhotonEvaporation5.7 \
    G4RADIOACTIVEDATA=/opt/geant4/share/Geant4-10.7.4/data/RadioactiveDecay5.6 \
    G4PARTICLEXSDATA=/opt/geant4/share/Geant4-10.7.4/data/G4PARTICLEXS3.1.1 \
    G4PIIDATA=/opt/geant4/share/Geant4-10.7.4/data/G4PII1.3 \
    G4REALSURFACEDATA=/opt/geant4/share/Geant4-10.7.4/data/RealSurface2.2 \
    G4SAIDXSDATA=/opt/geant4/share/Geant4-10.7.4/data/G4SAIDDATA2.0 \
    G4ABLADATA=/opt/geant4/share/Geant4-10.7.4/data/G4ABLA3.1 \
    G4INCLDATA=/opt/geant4/share/Geant4-10.7.4/data/G4INCL1.0 \
    G4ENSDFSTATEDATA=/opt/geant4/share/Geant4-10.7.4/data/G4ENSDFSTATE2.3 \
    WCSIM_BUILD_DIR=/opt/wcsim \
    LUMEN_SIM_TOOLCHAIN=/opt/lumen-sim/toolchain.json
# the datasets above are the ones this Geant4 installed (env.sh, from geant4-config)
RUN grep -o 'G4[A-Z]*DATA=.*' /opt/lumen-sim/env.sh | while IFS== read -r k v; do \
      [ "${!k:-}" = "$v" ] || { echo "ENV $k is '${!k:-}'; Geant4 installed $v" >&2; exit 1; }; done \
 && geant4-config --version && root-config --version && test -x /opt/wcsim/bin/WCSim

# as in the lumen image: every org.opencontainers.image label set here, over the ones lumen-sim inherits
ARG IMAGE_VERSION=unversioned
ARG IMAGE_REVISION=unknown
LABEL org.opencontainers.image.title=lumen-sim \
      org.opencontainers.image.description="lumen + Geant4 10.7.4, ROOT 6.26/16, WCSim e2dc7a48" \
      org.opencontainers.image.version=${IMAGE_VERSION} \
      org.opencontainers.image.revision=${IMAGE_REVISION} \
      org.opencontainers.image.source=https://github.com/OmarAlterkait/lumen \
      org.opencontainers.image.licenses="Apache-2.0 AND LicenseRef-Geant4 AND LGPL-2.1-or-later AND MIT" \
      org.lumen.image=lumen-sim org.lumen.geant4=10.7.4 org.lumen.root=6.26.16 \
      org.lumen.wcsim=e2dc7a48b1f83c74a541123542606a90d7b67a6f

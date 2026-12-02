# lumen-sim-toolchain: Geant4 10.7.4, ROOT 6.26/16 and WCSim e2dc7a48 (with the patches in tools/images/wcsim/),
# compiled by build.sh into /opt/{geant4,root,wcsim}, with /opt/lumen-sim (toolchain.json, env.sh, build-stats.json,
# the three projects' licenses). The image holds only those four directories (FROM scratch): lumen-sim copies them
# onto the lumen image. It is built on the same pinned Ubuntu and archive snapshot as the lumen image, with the same
# packages installed in the same order as lumen and lumen-sim install them, so the compiler, libraries and headers are
# the ones lumen-sim runs with. .github/workflows/images.yml builds it only when its inputs change: it is tagged
# in-<16 hex>, a hash of this directory, tools/images/wcsim/ and tools/images/apt-install.sh. Build from the
# repository's root (docs/howto/images.md):
#
#   docker build -f tools/images/lumen-sim-toolchain/Dockerfile -t lumen-sim-toolchain .
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb AS build

ARG UBUNTU_SNAPSHOT=20261130T110000Z
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
COPY tools/images/apt-install.sh /usr/local/sbin/apt-install
# lumen's packages, lumen-sim's, then what only the build needs
RUN apt-install python3 python3-pip python3-venv python3-dev git g++
RUN apt-install build-essential cmake libxerces-c-dev libexpat1-dev zlib1g-dev liblzma-dev libzstd-dev liblz4-dev \
    libxxhash-dev libpcre3-dev libfreetype6-dev libgsl-dev libtbb-dev
RUN apt-install curl
COPY tools/images/wcsim/ /opt/src/wcsim-patches/
COPY tools/images/lumen-sim-toolchain/build.sh /opt/src/build.sh
RUN bash /opt/src/build.sh

FROM scratch
COPY --from=build /opt/geant4 /opt/geant4
COPY --from=build /opt/root /opt/root
COPY --from=build /opt/wcsim /opt/wcsim
COPY --from=build /opt/lumen-sim /opt/lumen-sim
ARG IMAGE_VERSION=unversioned
ARG IMAGE_REVISION=unknown
LABEL org.opencontainers.image.title=lumen-sim-toolchain \
      org.opencontainers.image.description="Geant4 10.7.4, ROOT 6.26/16, WCSim e2dc7a48 under /opt, for lumen-sim" \
      org.opencontainers.image.version=${IMAGE_VERSION} \
      org.opencontainers.image.revision=${IMAGE_REVISION} \
      org.opencontainers.image.source=https://github.com/OmarAlterkait/lumen \
      org.opencontainers.image.licenses="LicenseRef-Geant4 AND LGPL-2.1-or-later AND MIT"

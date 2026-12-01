# The lumen image: Ubuntu 22.04, Python 3.10, JAX 0.6.2 with its CUDA 12 plugin (CUDA, cuDNN and NVRTC come as pip
# wheels), tallymap v0.9.1, g++ (tallymap compiles its shims and CPU kernels), and the packages lumen's tests, notebooks
# and docs use. lumen itself is not inside: put a checkout's src/ on PYTHONPATH, so one image serves every lumen commit.
# Every input is pinned: the base image by digest, Ubuntu's packages by the archive snapshot, every Python package by
# version (requirements.txt), tallymap by commit. Build from the repository's root (docs/howto/images.md):
#
#   docker build -f tools/images/lumen/Dockerfile -t lumen .
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb

# Ubuntu's archive as of this time: every package at the version it had then
ARG UBUNTU_SNAPSHOT=20261130T110000Z
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

COPY tools/images/apt-install.sh /usr/local/sbin/apt-install
RUN apt-install python3 python3-pip python3-venv python3-dev git g++

# setuptools only builds tallymap's wheel (its build-system), in pip's isolated build environment
COPY tools/images/lumen/requirements.txt /opt/lumen/requirements.txt
RUN python3 -m venv /opt/lumen \
 && /opt/lumen/bin/pip install --no-cache-dir pip==26.3 \
 && echo setuptools==84.2.1 > /tmp/build-constraints.txt \
 && PIP_CONSTRAINT=/tmp/build-constraints.txt \
    /opt/lumen/bin/pip install --no-cache-dir --no-deps -r /opt/lumen/requirements.txt \
 && rm /tmp/build-constraints.txt \
 && /opt/lumen/bin/pip check \
 && /opt/lumen/bin/pip freeze > /opt/lumen/pip-freeze.txt

COPY LICENSE NOTICE /licenses/lumen/
COPY tools/images/licenses/README.md /licenses/README.md
RUN mkdir /licenses/tallymap && cp /opt/lumen/lib/python3.10/site-packages/tallymap-*.dist-info/licenses/* /licenses/tallymap/

ENV PATH=/opt/lumen/bin:$PATH
# the image's version (X.Y.Z for a release, sha-<12 hex> otherwise) and commit, passed by .github/workflows/images.yml;
# declared last so they change no layer. Every org.opencontainers.image label is set here, over the base image's.
ARG IMAGE_VERSION=unversioned
ARG IMAGE_REVISION=unknown
LABEL org.opencontainers.image.title=lumen \
      org.opencontainers.image.description="lumen's runtime: JAX 0.6.2 (CUDA 12), tallymap v0.9.1, g++" \
      org.opencontainers.image.version=${IMAGE_VERSION} \
      org.opencontainers.image.revision=${IMAGE_REVISION} \
      org.opencontainers.image.source=https://github.com/OmarAlterkait/lumen \
      org.opencontainers.image.licenses=Apache-2.0 \
      org.lumen.image=lumen org.lumen.jax=0.6.2 org.lumen.tallymap=v0.9.1

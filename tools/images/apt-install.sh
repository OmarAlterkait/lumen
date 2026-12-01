#!/bin/bash
# apt-install PACKAGE...: install Ubuntu packages as the archive had them at UBUNTU_SNAPSHOT (snapshot.ubuntu.com), so
# a rebuild installs the same versions. The first call points apt at the snapshot.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! grep -q snapshot.ubuntu.com /etc/apt/sources.list; then
  : "${UBUNTU_SNAPSHOT:?the snapshot to install from, e.g. 20261130T110000Z}"
  sed -i -E "s#http://(archive|security)\.ubuntu\.com/ubuntu/?#https://snapshot.ubuntu.com/ubuntu/$UBUNTU_SNAPSHOT/#" \
    /etc/apt/sources.list
  # the base image has no CA bundle: ca-certificates comes without checking the server's certificate (apt still checks
  # every package against the archive's signed index)
  apt-get -o Acquire::https::Verify-Peer=false update
  apt-get -o Acquire::https::Verify-Peer=false install -y --no-install-recommends ca-certificates
fi
apt-get update
apt-get install -y --no-install-recommends "$@"
rm -rf /var/lib/apt/lists/*

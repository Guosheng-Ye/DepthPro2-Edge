#!/usr/bin/env bash
# Run this on the development host after bpu/export.py.
set -eu
work=$(cd "${1:?Usage: bash bpu/compile.sh out/bpu320}" && pwd)
image=${OE_IMAGE:-registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0}
echo "Compiling INT16 HBM. The reference 320x512 build took 73 minutes. Wait for hb_compile to finish after 100%."
echo "Log: $work/hb_compile.log"
exec docker run --rm --memory=20g --memory-swap=20g \
  -u "$(id -u):$(id -g)" -v "$work:/work" -w /work "$image" \
  bash -c 'hb_compile --config config.yaml'

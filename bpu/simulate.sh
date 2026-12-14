#!/usr/bin/env bash
# From the project root after compiling the 320x512 HBM and preparing desk inputs.
set -eu
image=${OE_IMAGE:-registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0}
model=out/bpu320/bpu_model_output/depthpro2-s_320x512_int16_nashm.hbm
case ${1:-} in
  --first) dest=out/tum/hbm-preview ;;
  "") dest=out/tum/pred/hbm ;;
  *) echo "Usage: bash bpu/simulate.sh [--first]" >&2; exit 2 ;;
esac
mkdir -p "$dest"
exec docker run --rm --network=none -u "$(id -u):$(id -g)" -w /tmp -e HOME=/tmp \
  -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
  --mount "type=bind,src=$PWD/$model,dst=/model.hbm,readonly" \
  --mount "type=bind,src=$PWD/out/tum/sim-input,dst=/input,readonly" \
  --mount "type=bind,src=$PWD/bpu/simulate_hbm.py,dst=/simulate_hbm.py,readonly" \
  --mount "type=bind,src=$PWD/$dest,dst=/output" "$image" \
  python3 -u /simulate_hbm.py /model.hbm /input /output "$@"

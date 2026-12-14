#!/usr/bin/env bash
# Prepare one TUM sequence at a time. Existing archives can be used offline.
set -eu
mkdir -p out/tum
download() {
  if [[ ! -s "$2" ]]; then
    curl -fL --continue-at - --retry 3 --retry-all-errors "https://cvg.cit.tum.de/rgbd/dataset/$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
case ${1:-} in
  calibration)
    download freiburg3/rgbd_dataset_freiburg3_cabinet.tgz out/tum/cabinet.tgz
    python research/tum.py out/tum/cabinet.tgz out/tum/cabinet --calibration --count 48
    python common/prepare.py --images out/tum/cabinet/rgb --out out/cal320
    ;;
  evaluation)
    download freiburg1/rgbd_dataset_freiburg1_desk.tgz out/tum/desk.tgz
    python research/tum.py out/tum/desk.tgz out/tum/data --count 48
    python common/prepare.py --images out/tum/data/rgb --out out/tum/fp32 --reference
    ;;
  *)
    echo "Usage: bash research/prepare_tum.sh calibration|evaluation" >&2
    exit 2
    ;;
esac

#!/usr/bin/env bash
# From the project root, prepare the Linux x86-64 export environment.
set -eu
src=third_party/ml-depth-pro-2
if [[ ! -f "$src/pyproject.toml" ]]; then
  # Fetch only the tested snapshot. The upstream history includes large assets.
  git init -q "$src"
  git -C "$src" fetch --depth=1 https://github.com/apple-aiml-research/ml-depth-pro-2.git aa389cbb0b74341664ed663a0966c859905cd6c0
  git -C "$src" checkout --detach FETCH_HEAD
else
  echo "Using the existing Apple checkout in $src"
fi
python3 -m venv .venv
mkdir -p .venv/tmp models data/calibration data/evaluation out/tum
export TMPDIR="$PWD/.venv/tmp"
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
.venv/bin/python -m pip install -r common/requirements.txt -e "$src"
echo "Ready. Run: source common/activate.sh"

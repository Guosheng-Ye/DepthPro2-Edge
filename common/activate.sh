#!/usr/bin/env bash
# Source from the project root to use the thread settings of the public benchmarks.
source .venv/bin/activate || return 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

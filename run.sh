#!/bin/sh
set -e
cd "$(dirname "$0")"

export OPENBLAS_NUM_THREADS=1
exec conda run --no-capture-output -n desi python transformer.py

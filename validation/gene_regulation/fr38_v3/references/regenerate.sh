#!/usr/bin/env bash
# FR-38 v3 code-blind references: regenerate every output under one PYTHONHASHSEED.
#
#   regenerate.sh <seed> <out dir> [python]
#
# Runs the writer on the registered inputs and the writer's own test on the invented ones, with
# every BLAS pinned to one thread and no bytecode written into this folder. Never run Python
# with -I or -E here: both make it ignore PYTHONHASHSEED, which would make the check vacuous.
set -euo pipefail
seed="$1"
out="$2"
py="${3:-python3}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$out"
export PYTHONHASHSEED="$seed" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       PYTHONDONTWRITEBYTECODE=1
cd "$here"
"$py" write_references.py --inputs ../spec/inputs.json --out "$out"
"$py" test_writer.py --out "$out"

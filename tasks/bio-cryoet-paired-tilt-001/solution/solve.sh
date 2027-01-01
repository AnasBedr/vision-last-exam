#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export VLE_WORKSPACE_DIR="$(cd "${VLE_WORKSPACE_DIR:-/workspace}" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${VLE_PYTHON:-python3}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
"$py" "$here/correlations.py"
"$py" "$here/joint_grid.py"

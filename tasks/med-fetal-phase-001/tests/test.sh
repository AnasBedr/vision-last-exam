#!/bin/bash
set -eu
"${VLE_PYTHON:-python3}" -I "$(dirname "$0")/evaluate.py" "${VLE_WORKSPACE_DIR:-/workspace}" "${VLE_LOG_DIR:-/logs/verifier}"
logs="${VLE_LOG_DIR:-/logs/verifier}"
test -s "$logs/reward.txt" && test -s "$logs/report.json"

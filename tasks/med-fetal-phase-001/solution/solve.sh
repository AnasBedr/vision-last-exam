#!/bin/bash
set -eu
exec "${VLE_PYTHON:-python3}" -I "$(dirname "$0")/recover.py" "${VLE_WORKSPACE_DIR:-/workspace}"

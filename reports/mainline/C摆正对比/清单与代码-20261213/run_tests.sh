#!/usr/bin/env bash
# Unit tests for the C oracle_tip change. No HP, no simulation, CPU only.
# Interpreter: $C_TEST_PY (default: the HP project .venv when run there). Needs numpy, scipy, pytest only.
# Whole run capped at 300 s (timeout; 124 = timed out); each test capped at 20 s inside the test file.
# The real pytest exit code is printed and returned.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${C_TEST_PY:-/home/yxy/data/projects/rch-pfn/.venv/bin/python}
export RCH_REPO=${RCH_REPO:-/home/yxy/data/projects/rch-pfn} C_FORK_REPAIR=${C_FORK_REPAIR:-$HERE/scripts/fork_repair}
export CUDA_VISIBLE_DEVICES=""
timeout 300 "$PY" -m pytest -q -s -p no:cacheprovider --durations=0 "$HERE/tests/test_c_oracle_tip.py"
code=$?
echo "pytest exit code: $code"
exit $code

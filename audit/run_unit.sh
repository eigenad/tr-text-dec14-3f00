#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
king=$(cd "$repo/.." && pwd)
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo/src" OMP_NUM_THREADS=2
exec taskset -c 0,1 "$king/../../sn129/microtensor_king/.venv/bin/python" -B -m pytest -q -p no:cacheprovider -c /dev/null "$repo/tests/test_recovery.py"

#!/usr/bin/env bash
# text_v9 offline gate: hygiene, full pytest (CPU), upstream admission audit, cert dry-run.
# Receipts: ../text_v9_audit/receipts. Requires a CPU venv with torch 2.8, transformers 5.17.0,
# peft, pydantic, pytest (PY=...), and the local G.O.D clone (SN56_GOD_REF).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
root=$(cd "$repo/.." && pwd)
receipts=${SN56_AUDIT_OUT:-$root/text_v9_audit/receipts}
py=${PY:-/dev/shm/sn56v9_venv/bin/python}
cores=${CORES:-0-3}
mkdir -p "$receipts"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=4 PYTHONPATH="$repo/src"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false SN56_AUDIT_OUT="$receipts"
"$py" -B -c 'import shutil; assert shutil.disk_usage("/").free >= 60 * 2**30, "root free space below 60 GiB"'
test -z "$(git -C "$repo" status --porcelain --ignored)"
run() {
    local label=$1
    shift
    echo "RUN $label" >&2
    taskset -c "$cores" "$py" -B "$@" >"$receipts/$label.log" 2>&1
}
run unit -m pytest -q -p no:cacheprovider -c /dev/null "$repo/tests"
run admission "$repo/audit/admission_v9.py"
test -z "$(git -C "$repo" status --porcelain --ignored)"
SN56_TEXT_V9_COMMIT=$(git -C "$repo" rev-parse HEAD) PY=$py \
    bash "$root/text_v9_h100_cert/run_text_v9_h100_cert.sh" --dry-run --out-receipt "$receipts/h100-dry-run.json" \
    >"$receipts/h100-dry-run.log" 2>&1
tail -n 3 "$receipts/unit.log" >&2
tail -n 1 "$receipts/admission.log" >&2
tail -n 1 "$receipts/h100-dry-run.log" >&2
echo "PASS: text_v9 offline gate; receipts in $receipts" >&2

#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
king=$(cd "$repo/.." && pwd)
receipts=$king/text_v8_2_audit/receipts
py=$king/../../sn129/microtensor_king/.venv/bin/python
mkdir -p "$receipts"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2
export PYTHONPATH="$repo/src"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$py" -B -c 'import shutil; assert shutil.disk_usage("/").free >= 66 * 2**30, "root free space below 66 GiB"'
test -z "$(git -C "$repo" status --porcelain --ignored)"
run() {
    local label=$1
    shift
    echo "RUN $label" >&2
    taskset -c 0,1 "$py" -B "$@" >"$receipts/$label.log" 2>&1
}
run unit -m pytest -q -p no:cacheprovider -c /dev/null "$repo/tests"
run inherited "$repo/audit/inherited.py"
PYTHONPATH="$king/text_v6_audit/support:$king/text_v6_audit/upstream:$king/text_v6_audit:$king/text_v7_audit" \
    run contracts "$repo/audit/contracts.py"
run grpo-parity "$repo/audit/grpo_parity.py"
run cpu-proxy "$repo/audit/cpu_proxy.py"
run admission "$repo/audit/admission.py"
"$repo/audit/h100_cert.sh" --dry-run >"$receipts/h100-dry-run.json"
echo "PASS: all offline v8.2 checks; receipts in $receipts" >&2

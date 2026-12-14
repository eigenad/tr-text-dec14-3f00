#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
king=$(cd "$repo/.." && pwd)
legacy=$king/text_v4_audit/duel
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2
if [[ $# == 0 || ($# == 1 && $1 == --dry-run) ]]; then
    py=$king/../../sn129/microtensor_king/.venv/bin/python
    exec env CUDA_VISIBLE_DEVICES= PYTHONPATH="$repo/src" "$py" -B "$here/h100_cert.py" plan
fi
if [[ $# != 4 || $1 != --execute || ! $2 =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo 'Usage: h100_cert.sh --dry-run | --execute sha256:LOCAL_IMAGE FIXTURE_ROOT NEW_RESULTS' >&2
    exit 2
fi
if [[ ${SN56_LIVE_SPEND:-} != I_AUTHORIZE_H100_SPEND ]]; then
    echo 'Refusing live GPU spend: set SN56_LIVE_SPEND=I_AUTHORIZE_H100_SPEND explicitly.' >&2
    exit 3
fi
fixtures=$(realpath -e "$3")
test -f "$fixtures/affine/manifest.json"
mkdir -- "$4"
out=$(realpath -e "$4")
name="sn56-v8-$(cat /proc/sys/kernel/random/uuid)"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
common=(--rm --pull=never --name "$name" --network none --cpus=2 --shm-size 8g
        -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2
        -e PYTHONPATH=/candidate/src -e SN56_OUTPUT_ROOT=/results/weights -e USE_KL=0
        -v "$repo:/candidate:ro" -v "$fixtures:/fixtures:ro" -v "$out:/results" --entrypoint python)
timeout -k 10s 14400s docker run "${common[@]}" --gpus device=0 -v "$legacy:/gate:ro" "$2" -B /gate/paired.py run
timeout -k 10s 23400s docker run "${common[@]}" --gpus device=0 -v "$here:/gate:ro" "$2" -B /gate/h100_cert.py affine

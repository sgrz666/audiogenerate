#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo 'Usage: bash exam_rl/queue_arms.sh STUDY_DIR GPU_INDEX E0 [E1 ...]' >&2
    exit 2
fi

study=$(realpath -- "$1")
gpu=$2
shift 2
here=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
mkdir -p "$study/job"
exec 7>"$study/job/lane-$gpu.lock"
flock -n 7
printf '%s\n' "$$" > "$study/job/lane-$gpu.pid"
finish() {
    local status=$?
    printf '%s\n' "$status" > "$study/job/lane-$gpu.exit.partial"
    mv -- "$study/job/lane-$gpu.exit.partial" "$study/job/lane-$gpu.exit"
}
trap finish EXIT
rm -f -- "$study/job/lane-$gpu.exit"
failed=0
for arm in "$@"; do
    [[ "$arm" =~ ^E[0-6]$ ]]
    if [[ -s "$study/job/$arm.exit" && $(<"$study/job/$arm.exit") == 0 && -s "$study/eval/$arm/report.json" ]]; then
        continue
    fi
    if ! bash "$here/run_arm.sh" "$arm" "$study" "$study/inputs" "$gpu" >>"$study/job/$arm.log" 2>&1; then
        printf 'GPU %s observed failure in %s. Check %s/job/%s.log\n' "$gpu" "$arm" "$study" "$arm" >&2
        failed=1
    fi
done
exit "$failed"

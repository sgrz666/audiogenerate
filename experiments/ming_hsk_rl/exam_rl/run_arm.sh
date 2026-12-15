#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo 'Usage: bash exam_rl/run_arm.sh E0..E6 STUDY_DIR DATASET_DIR GPU_INDEX' >&2
    exit 2
fi

arm=$1
study=$(realpath -m -- "$2")
data=$(realpath -- "$3")
gpu=$4
[[ "$arm" =~ ^E[0-6]$ && "$gpu" =~ ^[0-9]+$ ]]
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p "$study"/{job,training,eval}
gpu_locks=${EXAM_GPU_LOCK_DIR:-"$PWD/studies"}
mkdir -p "$gpu_locks"
exec 9>"$study/job/$arm.lock"
flock -n 9
exec 8>"$gpu_locks/gpu-$gpu.lock"
flock -n 8
printf '%s\n' "$$" > "$study/job/$arm.pid"
finish() {
    local status=$?
    printf '%s\n' "$status" > "$study/job/$arm.exit.partial"
    mv -- "$study/job/$arm.exit.partial" "$study/job/$arm.exit"
}
trap finish EXIT
rm -f -- "$study/job/$arm.exit"

export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42
export LOGURU_LEVEL=WARNING TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python=${EXAM_PYTHON:-.venv/bin/python}
train="$study/training"
evaluation=()
case "$arm" in
    E2)
        if [[ ! -s "$train/E2_collect/collection_report.json" ]]; then
            "$python" -u -m exam_rl.study collect --experiment E0 --cases "$data/train.jsonl" --run "$train/E2_collect"
        fi
        if [[ ! -s "$train/E2/training_report.json" ]]; then
            "$python" -u -m exam_rl.run_sft --retained "$train/E2_collect/retained.jsonl" --output "$train/E2"
        fi
        evaluation+=(--rejection-checkpoint "$train/E2/sft_adapter.pt")
        ;;
    E3|E4|E5|E6)
        "$python" -u -m exam_rl.study train --experiment "$arm" --cases "$data/train.jsonl" --run "$train/$arm"
        evaluation+=(--checkpoint "$train/$arm/candidate.pt")
        ;;
esac
"$python" -u -m exam_rl.study eval --experiment "$arm" --cases "$data/eval.jsonl" \
    --run "$study/eval/$arm" "${evaluation[@]}"

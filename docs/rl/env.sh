# Source this file from bash on sg. GPU selection is deliberately separate.
export JOB=/data/shangguanrz/projectsss/speakgenerate/ming-rl-20261214-01
export ROOT=/data/shangguanrz/projectsss/speakgenerate/wyr~sgrz
export PY="$ROOT/experiments/rl-ming/.venv/bin/python"
export BASE="$ROOT/model/audio-model-origin/Ming-3.0-tts-0.5b"
export ADAPTER="$ROOT/experiments/ming_0.5b_sft/A_best.pt"
export DATA="$ROOT/experiments/audit/experimental_adaptation_native"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$JOB/work/ming"
cd "$JOB/work/ming" || return 1

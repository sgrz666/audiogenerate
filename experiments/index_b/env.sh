# Source on sg from the experiment directory, after selecting a free GPU.
export JOB="$PWD"
export ROOT=/data/shangguanrz/projectsss/speakgenerate
export MT="$ROOT/experiments/model-test"
export IPY="$MT/envs/indextts/bin/python" IR="$MT/repos/index-tts"
export MD="$ROOT/model/IndexTTS-2.5" DATA="$ROOT/datasets/data"
export S="$ROOT/wyr~sgrz/model/audio-model-after-train/sft/Ming-0.5B-adjusted-by-wyr"
export PY="$ROOT/wyr~sgrz/experiments/rl-ming/.venv/bin/python"
export EVAL="$ROOT/wyr~sgrz/model/evaluation-model"
export MING_EXP="$ROOT/ming-prosody-20261216"
export OUT="$MING_EXP/runs/hsk6_q44" NEW="$MING_EXP/runs/hsk6_q44_sft_eval"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$NEW:$MING_EXP/deps:$MING_EXP/ming:$MING_EXP"
index_python() {
    (cd "$IR" && PYTHONPATH="$IR:$JOB" "$IPY" -u "$JOB/$1" "${@:2}")
}

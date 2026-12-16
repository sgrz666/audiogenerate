# Source from the repository root on sg. Select an idle GPU explicitly before synthesis.
export ROOT=/data/shangguanrz/projectsss/speakgenerate
export BASE="$ROOT/wyr~sgrz/model/audio-model-origin/Ming-3.0-tts-0.5b"
export PY="$ROOT/wyr~sgrz/experiments/rl-ming/.venv/bin/python"
export EVAL="$ROOT/wyr~sgrz/model/evaluation-model"
export FA_ZH="$PWD/fa-zh"
export PYTHONPATH="$PWD/deps:$PWD/ming:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2

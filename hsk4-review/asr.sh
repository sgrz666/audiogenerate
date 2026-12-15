dest=$PWD
source ../handoff/env.sh
cd "$JOB/v3/ming"
export ROOT PYTHONPATH="$PWD:$ROOT/experiments/rl-ming/exam_models/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" "$dest/asr.py"
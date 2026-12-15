set -e
dest=$PWD
source ../handoff/env.sh
cd "$JOB/v3/ming"
export PYTHONPATH="$PWD:$ROOT/experiments/rl-ming/exam_models/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
for mode in sft v3; do
cores=32-36; if [ "$mode" = v3 ]; then cores=88-92; fi
nohup taskset -c "$cores" nice -n 10 "$PY" -u "$dest/long.py" "$mode" > "$dest/long_$mode.log" 2>&1 </dev/null &
done

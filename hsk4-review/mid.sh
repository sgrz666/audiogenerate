set -e
dest=$PWD
source ../handoff/env.sh
cd "$JOB/v3/ming"
export PYTHONPATH="$PWD:$ROOT/experiments/rl-ming/exam_models/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
for mode in sft v3; do
cores=40-44; if [ "$mode" = v3 ]; then cores=94-98; fi
nohup taskset -c "$cores" nice -n 10 "$PY" -u "$dest/mid.py" "$mode" > "$dest/mid_$mode.log" 2>&1 </dev/null &
done

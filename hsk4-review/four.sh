set -e
dest=$PWD
source ../handoff/env.sh
cd "$JOB/v4/ming"
export PYTHONPATH="$PWD:$ROOT/experiments/rl-ming/exam_models/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
nohup taskset -c 12-16 nice -n 10 "$PY" -u "$dest/four.py" v4 "[12, 14, 1, 6, 7, 8, 5]" > "$dest/four0.log" 2>&1 </dev/null &
nohup taskset -c 24-28 nice -n 10 "$PY" -u "$dest/four.py" v4 "[13, 0]" > "$dest/four1.log" 2>&1 </dev/null &
nohup taskset -c 38-42 nice -n 10 "$PY" -u "$dest/four.py" v4 "[2, 3, 9]" > "$dest/four2.log" 2>&1 </dev/null &
nohup taskset -c 80-84 nice -n 10 "$PY" -u "$dest/four.py" v4 "[11, 10, 4]" > "$dest/four3.log" 2>&1 </dev/null &

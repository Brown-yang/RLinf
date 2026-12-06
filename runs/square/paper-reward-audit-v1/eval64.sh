set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
while tmux has-session -t '=square_sft64_v1' 2>/dev/null; do sleep 5; done
test -s "$B/sft64.pt"
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/deps/task-zoo:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=4
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/eval_sft.py" --checkpoint "$B/sft64.pt" --stats "$B/norm_stats.json" --output "$B/sft64-eval.csv" > "$B/eval64.log" 2>&1

set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
while tmux has-session -t '=square_sft64_v1' 2>/dev/null || tmux has-session -t '=square_recoveries_v1' 2>/dev/null; do sleep 5; done
test -s "$B/sft64.pt"
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=4
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/branch_truth.py" --repeats 8 >"$B/branch.log" 2>&1

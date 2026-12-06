set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=2
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/eval_sft.py" >"$B/sft-eval.log" 2>&1

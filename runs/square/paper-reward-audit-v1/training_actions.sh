set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=4
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/counterfactual_pairs.py" --split train >"$B/training-action-replay.log" 2>&1

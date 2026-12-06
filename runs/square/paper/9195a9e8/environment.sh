REPO=$(git rev-parse --show-toplevel)
F="$REPO/runs/square/paper/9195a9e8"
B="$REPO/runs/square/paper-reward-audit-v1"
D="$REPO/runs/square/deps"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$REPO:$B:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/task-zoo:/home/wy2025030152/WoVR_Plus_wm_training" MUJOCO_GL=egl OMP_NUM_THREADS=3 HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1

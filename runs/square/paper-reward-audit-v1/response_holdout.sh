set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
C=runs/square/checklist-7da5cbff-TfHUlX
D="$PWD/runs/square/deps"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/deps/task-zoo:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=4
"$P" "$C/collect_pairs.py" --manifest "$B/split.json" --output "$B/response-holdout" > "$B/response-holdout-replay.log" 2>&1
while tmux has-session -t '=square_wan64_v1' 2>/dev/null; do sleep 10; done
"$P" examples/embodiment/square_object_credit.py cache-pairs --device cuda --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world runs/square/baseline-preflight/square_wan.safetensors --steps 4 --data "$B/response-holdout/test" --output "$B/response-cache" > "$B/response-holdout-cache.log" 2>&1
"$P" "$B/response_grid.py" --cache "$B/response-cache" --output "$B/response-holdout.csv" > "$B/response-holdout.log" 2>&1

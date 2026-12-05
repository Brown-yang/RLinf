set -euxo pipefail
B=$(dirname "$(realpath "$0")")
D="$PWD/runs/square"
A="$D/baseline-preflight"
PY=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
export MUJOCO_GL=egl OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training:$D/deps/site:$D/deps/robosuite:$D/deps/robomimic:$D/deps/mimicgen:$D/deps/task-zoo"
P=(--policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$B/norm_stats.json" --device cuda)
W=(--wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world "$A/square_wan.safetensors" --steps 4)
"$PY" "$B/check_calibration.py"
"$PY" "$B/trace_rollout.py" rl "${P[@]}" "${W[@]}" --resume "$A/square_pi.pt" --relation "$B/calibrated.pt" --data "$B/train/starts" --reward "$A/reward.pt" --weight 0.5 --horizon 2 --epochs 1 --output "$B/unused.pt"

set -euxo pipefail
B=$(dirname "$(realpath "$0")")
D="$PWD/runs/square"
A="$D/baseline-preflight"
PY=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
export MUJOCO_GL=egl OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training:$D/deps/site:$D/deps/robosuite:$D/deps/robomimic:$D/deps/mimicgen:$D/deps/task-zoo"
P=(--policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$B/norm_stats.json" --device cuda)
W=(--wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world "$A/square_wan.safetensors" --steps 4)
"$PY" "$B/collect_pairs.py"
for split in train heldout; do "$PY" "$S" cache-pairs "${W[@]}" --device cuda --data "$B/pairs/$split" --output "$B/cached/$split"; done
"$PY" "$S" calibrate "${P[@]}" --resume "$A/square_pi.pt" --relation "$B/relation.pt" --data "$B/cached/train" --output "$B/calibrated.pt"
"$PY" "$S" rl "${P[@]}" "${W[@]}" --resume "$A/square_pi.pt" --relation "$B/calibrated.pt" --data "$B/train/starts" --reward "$A/reward.pt" --weight 0.5 --horizon 2 --epochs 1 --output "$B/full-credit.pt"
"$PY" "$S" eval "${P[@]}" --resume "$B/full-credit.pt" --data "$D/square_d0.hdf5" --epochs 2 --seed 42 --horizon 16

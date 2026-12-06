set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4
P=/home/wy2025030152/RLinf/.venv/bin/python
# The previous optimizer measured 49 GiB. Wait for short validation jobs to release the device.
for name in square_eval64_v1 square_branch_v1 square_response_grid_v1 square_matched_cal_v1 square_wan_steps_v1; do
  while tmux has-session -t "=$name" 2>/dev/null; do sleep 10; done
done
while [[ $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) -lt 55000 ]]; do sleep 10; done
"$P" -u examples/embodiment/square_object_credit.py wan --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --device cuda --data "$B/sft-train/windows" --epochs 1 --seed 42 --output "$B/wan64.safetensors" >"$B/wan64.log" 2>&1
for steps in 4 20; do
  "$P" -u "$B/imagined_scores.py" --split val --world "$B/wan64.safetensors" --steps "$steps" --output "$B/wan64-val-$steps.csv" >"$B/wan64-val-$steps.log" 2>&1
done

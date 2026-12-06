set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4
"$P" -u examples/embodiment/square_object_credit.py wan --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --device cuda --data "$B/low-windows" --epochs 1 --seed 42 --output "$B/wan4.safetensors" >"$B/wan4.log" 2>&1
"$P" -u "$B/imagined_scores.py" --split val --world "$B/wan4.safetensors" --output "$B/wan4-val-scores.csv" >"$B/wan4-val.log" 2>&1

set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=2
while tmux has-session -t '=square_training_actions_v1' 2>/dev/null; do sleep 10; done
test "$(wc -l < "$B/training-action-labels.csv")" -eq 257
while [[ $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) -lt 28000 ]]; do sleep 10; done
"$P" -u "$B/fit_action_world.py" --smoke > "$B/wan-action-smoke.log" 2>&1
"$P" -u "$B/fit_action_world.py" > "$B/wan-action.log" 2>&1
"$P" "$B/action_transfer.py" --world "$B/wan-action.safetensors" --output "$B/wan-action-transfer.csv" > "$B/wan-action-transfer.log" 2>&1
"$P" "$B/imagined_scores.py" --world "$B/wan-action.safetensors" --split val --output "$B/wan-action-val.csv" > "$B/wan-action-val.log" 2>&1

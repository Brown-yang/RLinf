set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4
while tmux has-session -t '=square_counterfactual_v1' 2>/dev/null; do sleep 3; done
test "$(wc -l < "$B/validation-action-labels.csv")" -eq 65
for count in 4 64; do
  if [[ "$count" == 64 ]]; then
    while tmux has-session -t '=square_wan64_v1' 2>/dev/null; do sleep 10; done
  fi
  "$P" -u "$B/action_transfer.py" --world "$B/wan$count.safetensors" --output "$B/wan$count-action-transfer.csv" > "$B/wan$count-action-transfer.log" 2>&1
done

set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=2
while tmux has-session -t '=square_fit_action_world_v1' 2>/dev/null; do sleep 10; done
test "$(wc -l < "$B/wan-action-val.csv")" -eq 33
for ckpt in wan64 wan-action; do
  "$P" "$B/action_transfer.py" --split test --world "$B/$ckpt.safetensors" --output "$B/$ckpt-action-test.csv" > "$B/$ckpt-action-test.log" 2>&1
  "$P" "$B/imagined_scores.py" --split test --steps 4 --world "$B/$ckpt.safetensors" --output "$B/$ckpt-time-test.csv" > "$B/$ckpt-time-test.log" 2>&1
done

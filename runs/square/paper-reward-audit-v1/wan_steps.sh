set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4
P=/home/wy2025030152/RLinf/.venv/bin/python
for steps in 12 20; do
  "$P" -u "$B/imagined_scores.py" --split val --world "$B/wan4.safetensors" --steps "$steps" --output "$B/wan4-val-$steps.csv" > "$B/wan4-val-$steps.log" 2>&1
done

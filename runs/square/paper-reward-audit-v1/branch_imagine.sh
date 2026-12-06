set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
for name in square_sft64_v1 square_wan4_v1 square_cal_grid_v1; do
  while tmux has-session -t "=$name" 2>/dev/null; do sleep 5; done
done
test -s "$B/sft64.pt" && test -s "$B/robot-64-calibrated.pt" && test -s "$B/wan4.safetensors"
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4
for arm in raw full; do /home/wy2025030152/RLinf/.venv/bin/python -u "$B/branch_imagine.py" --arm "$arm" --repeats 8 >"$B/branch-imagine-$arm.log" 2>&1; done

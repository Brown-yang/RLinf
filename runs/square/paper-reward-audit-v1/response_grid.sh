set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
while tmux has-session -t '=square_cal_grid_v1' 2>/dev/null; do sleep 5; done
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/response_grid.py" >"$B/response-grid.log" 2>&1

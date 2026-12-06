set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
while tmux has-session -t '=square_score_augment_v1' 2>/dev/null; do sleep 4; done
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/refit.py" > "$B/refit.log" 2>&1

set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/action_diagnostic.py" > "$B/action-diagnostic.log" 2>&1

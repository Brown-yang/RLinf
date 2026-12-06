set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4
/home/wy2025030152/RLinf/.venv/bin/python -u "$B/codec_audit.py" > "$B/codec-validation.log" 2>&1

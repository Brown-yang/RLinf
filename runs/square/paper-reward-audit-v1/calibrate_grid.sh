set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
A="$PWD/runs/square/baseline-preflight"
C="$PWD/runs/square/checklist-7da5cbff-TfHUlX"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
while tmux has-session -t '=square_wan4_v1' 2>/dev/null; do sleep 5; done
for count in 4 64; do
  ckpt="$B/robot-$count-calibrated.pt"
  "$P" -u examples/embodiment/square_object_credit.py calibrate --device cuda --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$A/norm_stats.json" --resume "$A/square_pi.pt" --relation "$B/robot-$count-web.pt" --data "$C/cached/train" --epochs 1 --output "$ckpt"
  "$P" "$B/relation_metrics.py" "$ckpt"
done

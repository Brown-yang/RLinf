set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B=runs/square/paper-reward-audit-v1
P=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
while [[ ! -s "$B/train-stats.json" ]]; do tmux has-session -t '=square_sft64_v1' 2>/dev/null || exit 1; sleep 5; done
"$P" "$B/relation_metrics.py" subset
for arm in scratch web; do
  for count in 4 64; do
    windows="$B/sft-train/windows"
    [[ "$count" != 4 ]] || windows="$B/low-windows"
    ckpt="$B/robot-$count-$arm.pt"
    flags=()
    [[ "$arm" != web ]] || flags=(--relation runs/square/checklist-7da5cbff-TfHUlX/web.pt)
    "$P" -u "$S" robot --device cuda --seed 42 --epochs 1 --data "$windows" "${flags[@]}" --output "$ckpt"
    "$P" "$B/relation_metrics.py" "$ckpt"
  done
done

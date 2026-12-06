set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for count in 4 64; do
  for arm in scratch web; do
    "$P" -u "$B/fit_displacement.py" --count "$count" --arm "$arm"
    "$P" -u "$B/relation_metrics.py" "$B/displacement-$count-$arm.pt"
  done
done

set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/deps/task-zoo:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=2
"$P" "$B/make_subset.py" --split test
"$P" -u examples/embodiment/square_object_credit.py export --data "$B/sft-test.hdf5" --split test --output "$B/sft-test"
mkdir -p "$B/heldout-motion"
"$P" "$B/persistence.py" --windows "$B/sft-test/windows" --output "$B/heldout-motion/persistence.csv"
for model in "$B"/robot-{4,64}-{scratch,web,calibrated}.pt "$B"/displacement-{4,64}-{scratch,web}.pt; do
  arm=$(basename "$model" .pt)
  "$P" "$B/relation_metrics.py" "$model" --windows "$B/sft-test/windows" --output "$B/heldout-motion/$arm.csv"
done

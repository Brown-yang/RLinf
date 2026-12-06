set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
P=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
"$P" "$B/make_subset.py"
"$P" -u "$S" export --data "$B/sft-train.hdf5" --split train --output "$B/sft-train" >"$B/sft-export.log" 2>&1
"$P" "$S" stats --data "$B/sft-train/windows" --output "$B/norm_stats.json"
"$P" -u "$S" sft --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$B/norm_stats.json" --device cuda --data "$B/sft-train/windows" --epochs 1 --seed 42 --output "$B/sft64.pt" >"$B/sft64.log" 2>&1

set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
P=/home/wy2025030152/RLinf/.venv/bin/python
D="$PWD/runs/square/deps"
export PYTHONPATH="$PWD:$D/site:$D/robosuite:$D/robomimic:$D/mimicgen:$D/deps/task-zoo:$D/task-zoo" MUJOCO_GL=egl OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
while tmux has-session -t '=square_wan64_v1' 2>/dev/null; do sleep 20; done
if [[ ! -s "$B/sft64-epoch4.pt" ]]; then
  "$P" -u examples/embodiment/square_object_credit.py sft --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --resume "$B/sft64.pt" --stats "$B/norm_stats.json" --device cuda --data "$B/sft-train/windows" --epochs 3 --seed 43 --output "$B/sft64-epoch4.partial.pt" > "$B/sft64-epoch4.log" 2>&1
  mv "$B/sft64-epoch4.partial.pt" "$B/sft64-epoch4.pt"
fi
"$P" -u "$B/eval_sft.py" --checkpoint "$B/sft64-epoch4.pt" --stats "$B/norm_stats.json" --output "$B/sft64-epoch4-eval.csv" > "$B/sft64-epoch4-eval.log" 2>&1

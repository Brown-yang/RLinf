set -eu
cd /home/wy2025030152/VLA-ObjectCredit
B="$PWD/runs/square/paper-reward-audit-v1"
C="$PWD/runs/square/checklist-7da5cbff-TfHUlX"
P=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
export PYTHONPATH="$PWD:/home/wy2025030152/WoVR_Plus_wm_training" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
for split in train heldout; do
 "$P" -u "$S" cache-pairs --device cuda --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world "$B/wan4.safetensors" --steps 4 --data "$C/pairs/$split" --output "$B/wan4-cache/$split"
done
while tmux has-session -t '=square_sft64_v1' 2>/dev/null; do sleep 5; done
test -s "$B/sft64.pt"
"$P" -u "$S" calibrate --device cuda --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$B/norm_stats.json" --resume "$B/sft64.pt" --relation "$B/robot-64-web.pt" --data "$B/wan4-cache/train" --epochs 1 --output "$B/wan4-sft64-calibrated.pt"

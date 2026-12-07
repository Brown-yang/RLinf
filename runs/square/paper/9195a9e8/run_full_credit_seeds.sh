#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/environment.sh"
relation="$B/robot-64-calibrated.pt"
for seed in 11 23 37; do
  id="full-credit-n2-s${seed}"
  ckpt="$F/checkpoints/$id/policy.pt"
  if [[ ! -s "$ckpt" ]]; then
    mkdir -p "$(dirname "$ckpt")"
    bash "$F/record.sh" "$id" "$P" -u "$REPO/examples/embodiment/square_object_credit.py" rl \
      --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT \
      --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" \
      --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B \
      --world "$B/wan64.safetensors" --relation "$relation" \
      --reward "$B/reward-aug.pt" --device cuda \
      --data "$F/data/high/starts" --weight 0.5 --horizon 50 --repeats 1 \
      --steps 4 --epochs 2 --ppo-epochs 1 --start-seed "$seed" --seed "$seed" \
      --metrics "$F/metrics/$id.jsonl" --output "$ckpt"
  fi
  bash "$F/record.sh" "eval-$id" "$P" "$F/paired_eval.py" "$ckpt" "$id"
done

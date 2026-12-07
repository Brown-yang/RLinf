#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/environment.sh"
WEB="$F/web-six-pilot/checkpoints/ordered.pt"
PI=/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT
for size in low high; do
  windows="$B/sft-train/windows"
  [[ "$size" != low ]] || windows="$B/low-windows"
  robot="$F/checkpoints/web-robot-$size.pt"
  calibrated="$F/checkpoints/web-calibrated-$size.pt"
  if [[ ! -s "$robot" ]]; then
    bash "$F/record.sh" "web-robot-$size" "$P" -u "$REPO/examples/embodiment/square_object_credit.py" robot --device cuda --seed 42 --epochs 1 --relation "$WEB" --data "$windows" --output "$robot"
  fi
  if [[ ! -s "$calibrated" ]]; then
    bash "$F/record.sh" "web-calibrate-$size" "$P" -u "$REPO/examples/embodiment/square_object_credit.py" calibrate --device cuda --policy "$PI" --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" --relation "$robot" --data "$F/cache/train_high" --epochs 1 --output "$calibrated"
  fi
done
for seed in 11 23 37; do
  id="web-credit-n2-s${seed}"
  ckpt="$F/checkpoints/$id/policy.pt"
  if [[ ! -s "$ckpt" ]]; then
    mkdir -p "$(dirname "$ckpt")"
    bash "$F/record.sh" "$id" "$P" -u "$REPO/examples/embodiment/square_object_credit.py" rl \
      --policy "$PI" --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" \
      --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B \
      --world "$B/wan64.safetensors" --relation "$F/checkpoints/web-calibrated-high.pt" \
      --reward "$B/reward-aug.pt" --device cuda --data "$F/data/high/starts" \
      --weight 0.5 --horizon 50 --repeats 1 --steps 4 --epochs 2 --ppo-epochs 1 \
      --start-seed "$seed" --seed "$seed" --metrics "$F/metrics/$id.jsonl" --output "$ckpt"
  fi
  bash "$F/record.sh" "eval-$id" "$P" "$F/paired_eval.py" "$ckpt" "$id"
done

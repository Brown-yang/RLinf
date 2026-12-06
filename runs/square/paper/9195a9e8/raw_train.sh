set -eu
source "$(dirname "$0")/environment.sh"
while [[ ! -e "$F/logs/test-expert.exit" || ! -e "$F/logs/robot-export.exit" ]]; do sleep 5; done
test "$(cat "$F/logs/test-expert.exit" "$F/logs/robot-export.exit" | tr -d '\n')" = 00
"$P" "$F/summarize_reward.py" >/dev/null
"$P" -c 'import json,sys; r=[s for s in json.load(open(sys.argv[1])) if s["source"]=="expert"]; assert len(r)==2 and all(s["gate"] for s in r),r' "$F/metrics/reward-summary.json"
test "$(ls "$F"/data/high/starts/*.npz | wc -l)" -eq 100
for settings in 'terminal 2 0' 'credit 2 0.5' 'terminal 53 0'; do
  read -r arm outer weight <<< "$settings"
  for seed in 11 23 37; do
    id="raw-$arm-n$outer-s$seed"
    dir="$F/checkpoints/$id"
    mkdir -p "$dir"
    if [[ ! -s "$dir/policy.pt" ]]; then
      bash "$F/record.sh" "$id" "$P" -u examples/embodiment/square_object_credit.py rl --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world "$B/wan64.safetensors" --reward "$B/reward-aug.pt" --device cuda --data "$F/data/high/starts" --weight "$weight" --horizon 50 --repeats 1 --steps 4 --epochs "$outer" --ppo-epochs 1 --start-seed "$seed" --seed "$seed" --metrics "$F/metrics/$id.jsonl" --output "$dir/partial.pt"
      mv "$dir/partial.pt" "$dir/policy.pt"
    fi
  done
done

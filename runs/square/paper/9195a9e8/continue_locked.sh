#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/environment.sh"
exec 8>"$F/logs/continue-locked.lock"
flock -n 8 || exit 0
while tmux has-session -t '=sq9195_locked_calibration' 2>/dev/null; do
  date -Is > "$F/logs/continue-locked.heartbeat"
  sleep 60
done
run() {
  local id=$1
  shift
  bash "$F/record.sh" "$id-$(date +%s)" "$@"
}
pipeline() {
  local s size mode id dir n weight attempt
  for s in 11 23 37; do
    for size in low high; do
      for mode in geometry response; do
        id="locked-web-$mode-$size-$s"
        [[ ! -s "$F/checkpoints/controls/$id.pt" ]] || continue
        flags=()
        if [[ $mode == geometry ]]; then flags=(--geometry-only); fi
        run "$id" "$P" "$REPO/examples/embodiment/square_object_credit.py" calibrate --device cuda --data "$F/cache/train_$size" --policy "$PI" --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" --relation "$F/checkpoints/controls/locked-web-$size-$s.pt" --seed "$s" --epochs 1 --output "$F/checkpoints/controls/$id.partial" "${flags[@]}" || return 1
        mv "$F/checkpoints/controls/$id.partial" "$F/checkpoints/controls/$id.pt" || return 1
      done
    done
  done
  for split in development reward_test; do
    for kind in response image; do
      script=measure_response.py
      [[ $kind != image ]] || script=measure_outputs.py
      run "$kind-verify-$split" "$P" "$F/$script" "$split" || return 1
    done
  done
  if [[ $(wc -l < "$F/metrics/branches-full.csv" 2>/dev/null || echo 0) -ne 201 ]]; then
    run locked-full-branches "$P" "$F/branch_audit.py" full --relation "$F/checkpoints/controls/locked-web-response-high-11.pt" || return 1
  fi
  for settings in 'terminal 2 0' 'credit 2 0.5' 'terminal 53 0'; do
    read -r arm n weight <<< "$settings"
    for s in 11 23 37; do
      id="locked-web-$arm-n$n-s$s"
      dir="$F/checkpoints/$id"
      mkdir -p "$dir" || return 1
      if [[ ! -s "$dir/policy.pt" ]]; then
        attempt=$(date +%s)
        run "$id" "$P" -u "$REPO/examples/embodiment/square_object_credit.py" rl --device cuda --policy "$PI" --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" --relation "$F/checkpoints/controls/locked-web-response-high-$s.pt" --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world "$B/wan64.safetensors" --reward "$B/reward-aug.pt" --data "$F/data/high/starts" --weight "$weight" --horizon 50 --repeats 1 --steps 4 --epochs "$n" --ppo-epochs 1 --start-seed "$s" --seed "$s" --metrics "$dir/$attempt.jsonl" --output "$dir/partial.pt" || return 1
        cp "$dir/$attempt.jsonl" "$F/metrics/$id.jsonl" && mv "$dir/partial.pt" "$dir/policy.pt" || return 1
      fi
      if [[ $(find "$F/metrics/eval/$id" -name '*.json' 2>/dev/null | wc -l) -ne 100 ]]; then
        run "eval-$id" "$P" "$F/paired_eval.py" "$dir/policy.pt" "$id" || return 1
      fi
    done
  done
  "$P" "$F/aggregate.py" && "$P" "$F/progress.py"
}
PI=/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT
for delay in 60 180 600; do
  if pipeline; then date -Is > "$F/logs/continue-locked.done"; exit 0; fi
  date -Is >> "$F/logs/continue-locked.errors"
  sleep "$delay"
done
exit 1

#!/usr/bin/env bash
set -euo pipefail
source "$(git rev-parse --show-toplevel)/runs/square/paper/9195a9e8/environment.sh"
pilot="$F/web-six-pilot"
export OMP_NUM_THREADS=1
"$P" "$F/web_pilot_eval.py" prepare
mkdir -p "$pilot/checkpoints"
for mode in ordered shuffled; do
  data=train
  if [[ "$mode" == shuffled ]]; then data=shuffled; fi
  "$P" -u examples/embodiment/square_object_credit.py web \
    --data "$pilot/windows/$data" --output "$pilot/checkpoints/$mode.pt" \
    --epochs 3 --lr 0.001 --seed 42 --device cpu | tee "$pilot/train-$mode.log"
done
"$P" "$F/web_pilot_eval.py" evaluate

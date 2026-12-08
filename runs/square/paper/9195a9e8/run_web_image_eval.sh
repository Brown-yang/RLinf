#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/environment.sh"
for split in development reward_test; do
  bash "$F/record.sh" "image-web-$split" "$P" -u "$F/measure_outputs.py" "$split"
done
"$P" "$F/aggregate.py"
"$P" "$F/progress.py"

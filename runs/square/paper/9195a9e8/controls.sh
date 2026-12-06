set -eu
source "$(dirname "$0")/environment.sh"
mkdir -p "$F/checkpoints/controls"
for arm in scratch absolute; do
 bash "$F/record.sh" "check-$arm" "$P" "$F/controls.py" "$arm" "$F/data/low/windows" "$F/checkpoints/controls/check-$arm.pt" --seed 11 --limit 1
done
for seed in 11 23 37; do
 for size in low high; do
  for arm in scratch absolute; do
   id="$arm-$size-$seed"
   bash "$F/record.sh" "$id" "$P" "$F/controls.py" "$arm" "$F/data/$size/windows" "$F/checkpoints/controls/$id.pt" --seed "$seed"
  done
 done
done

set -eu
source "$(dirname "$0")/environment.sh"
for stamp in landmark-fit holdout-windows absolute-high-37; do
 while [[ ! -f "$F/logs/$stamp.exit" ]]; do sleep 10; done
 test "$(cat "$F/logs/$stamp.exit")" = 0
done
while [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 15500 ]]; do sleep 20; done
bash "$F/record.sh" image-smoke "$P" "$F/measure_outputs.py" development --limit 1
for split in development reward_test; do
 bash "$F/record.sh" "image-$split" "$P" "$F/measure_outputs.py" "$split"
done

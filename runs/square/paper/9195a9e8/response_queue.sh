set -eu
source "$(dirname "$0")/environment.sh"
for stamp in cache-development cache-reward_test scratch-response-high-37; do
 while [[ ! -f "$F/logs/$stamp.exit" ]]; do sleep 30; done
 test "$(cat "$F/logs/$stamp.exit")" = 0
done
while [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 10000 ]]; do sleep 20; done
bash "$F/record.sh" response-smoke "$P" "$F/measure_response.py" development --raw-only --limit 1
for split in development reward_test; do
 bash "$F/record.sh" "response-$split" "$P" "$F/measure_response.py" "$split"
 bash "$F/record.sh" "image-calibrated-$split" "$P" "$F/measure_outputs.py" "$split"
done

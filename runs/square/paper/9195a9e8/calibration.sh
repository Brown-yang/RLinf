set -eu
source "$(dirname "$0")/environment.sh"
S="$REPO/examples/embodiment/square_object_credit.py"
for split in train_high development reward_test; do
 case "$split" in train_high) stamp=pairs-train;; development) stamp=pairs-development;; reward_test) stamp=pairs-holdout;; esac
 while [[ ! -f "$F/logs/$stamp.exit" ]]; do sleep 10; done
 test "$(cat "$F/logs/$stamp.exit")" = 0
 while [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 15500 ]]; do sleep 10; done
 bash "$F/record.sh" "cache-$split" "$P" "$S" cache-pairs --device cuda --data "$F/pairs/$split" --output "$F/cache/$split" --wan /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B --world "$B/wan64.safetensors" --steps 4 --seed 345934
done
mkdir -p "$F/cache/train_low"
"$P" - "$F" <<'PY'
import json,sys
from pathlib import Path
f=Path(sys.argv[1])
for demo in json.loads((f/'manifests/splits.json').read_text())['train_low']:
 for p in (f/'cache/train_high').glob(demo+'_*.npz'):
  if not (f/'cache/train_low'/p.name).exists():(f/'cache/train_low'/p.name).symlink_to(p)
PY
for seed in 11 23 37; do
 for size in low high; do
  base="$F/checkpoints/controls/scratch-$size-$seed.pt"
  for mode in geometry response; do
   flags=()
   if [[ "$mode" == geometry ]]; then flags=(--geometry-only); fi
   id="scratch-$mode-$size-$seed"
   bash "$F/record.sh" "$id" "$P" "$S" calibrate --device cuda --data "$F/cache/train_$size" --policy /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT --stats "$B/norm_stats.json" --resume "$B/sft64-epoch4.pt" --relation "$base" --seed "$seed" --epochs 1 --output "$F/checkpoints/controls/$id.pt" "${flags[@]}"
  done
 done
done

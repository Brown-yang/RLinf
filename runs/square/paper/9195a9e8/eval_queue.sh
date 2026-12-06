set -eu
source "$(dirname "$0")/environment.sh"
while tmux has-session -t '=sq9195_eval' 2>/dev/null; do sleep 15; done
for pattern in raw-terminal-n2 raw-credit-n2 raw-terminal-n53; do
 for seed in 11 23 37; do
  id="$pattern-s$seed"
  file="$F/checkpoints/$id/policy.pt"
  while [[ ! -s "$file" ]]; do
   if ! tmux has-session -t '=sq9195_raw' 2>/dev/null; then echo "Missing $file"; exit 1; fi
   sleep 15
  done
  bash "$F/record.sh" "eval-$id" "$P" "$F/paired_eval.py" "$file" "$id"
 done
done

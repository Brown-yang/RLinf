set -euxo pipefail
B=$(dirname "$(realpath "$0")")
D="$PWD/runs/square"
A="$D/baseline-preflight"
PY=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
PI=/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT
WAN=/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B
WOVR=/home/wy2025030152/WoVR_Plus_wm_training
deps="$D/deps"
export HF_ENDPOINT=https://hf-mirror.com PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$WOVR:$deps/site:$deps/robosuite:$deps/robomimic:$deps/mimicgen:$deps/task-zoo"
"$PY" -u "$S" smoke >"$B/smoke.log" 2>&1
"$PY" -u "$S" export --data "$A/subset.hdf5" --split train --output "$B/train" >"$B/export.log" 2>&1
"$PY" -u "$S" stats --data "$B/train/windows" --output "$B/norm_stats.json" >"$B/stats.log" 2>&1
cmp "$B/norm_stats.json" "$A/norm_stats.json"
P=(--policy "$PI" --stats "$B/norm_stats.json" --device cuda)
E=("${P[@]}" --data "$D/square_d0.hdf5" --horizon 16 --seed 42 --epochs 2)
"$PY" -u "$S" eval "${E[@]}" --resume "$A/square_pi.pt" >"$B/sft-eval.log" 2>&1
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -lms 250 >"$B/ppo-gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$PY" -u "$S" rl "${P[@]}" --resume "$A/square_pi.pt" --wan "$WAN" --world "$A/square_wan.safetensors" --reward "$A/reward.pt" --data "$B/train/starts" --weight 0 --horizon 2 --steps 4 --epochs 1 --output "$B/terminal.pt" >"$B/rl.log" 2>&1
kill "$monitor" 2>/dev/null || true
trap - EXIT
"$PY" - "$A/square_pi.pt" "$B/terminal.pt" <<'PY' >"$B/parameter-diff.log"
import sys
import torch
before, after = (torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in sys.argv[1:])
for name in before:
    if name.startswith(("value_head.", "action_out_proj.")):
        diff = (after[name].float() - before[name].float()).abs().max().item()
        if diff > 0:
            print(f"{name}: max abs change={diff:.9g}")
            break
else:
    raise SystemExit("No change in checked trainable parameters")
PY
"$PY" -u "$S" eval "${E[@]}" --resume "$B/terminal.pt" >"$B/terminal-eval.log" 2>&1
touch "$B/round1.done"

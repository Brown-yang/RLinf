#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D="$PWD/runs/square"
B="$D/baseline-preflight"
mkdir -p "$B"
PY=/home/wy2025030152/RLinf/.venv/bin/python
S=examples/embodiment/square_object_credit.py
DATA="$D/square_d0.hdf5"
PI=/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT
WAN=/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B
WOVR=/home/wy2025030152/WoVR_Plus_wm_training
deps="$D/deps"
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$WOVR:$deps/site:$deps/robosuite:$deps/robomimic:$deps/mimicgen:$deps/task-zoo"
if [[ ! -s "$DATA" ]]; then
    echo "Waiting for official dataset: $DATA"
    for ((i=0; i<120; i++)); do
        [[ -s "$DATA" ]] && break
        sleep 10
    done
fi
[[ -s "$DATA" ]]
if [[ ! -f "$B/export.done" ]]; then
    "$PY" - "$DATA" "$B/subset.hdf5" <<'PY'
import sys

import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as source:
    if "mask/train" in source:
        choices = [item.decode() for item in source["mask/train"][:2]]
    else:
        demos = sorted(source["data"])
        choices = np.random.default_rng(42).choice(demos, size=2, replace=False).tolist()
    print(f"Integration preflight training demonstrations: {choices}", flush=True)
    with h5py.File(sys.argv[2], "w") as target:
        demos = target.create_group("data")
        demos.attrs.update(source["data"].attrs)
        for name in choices:
            src = source["data"][name]
            dst = demos.create_group(name)
            dst.attrs.update(src.attrs)
            for field in ("states", "actions"):
                source.copy(src[field], dst, name=field)
        target.create_group("mask").create_dataset("train", data=np.asarray(choices, dtype="S"))
PY
    "$PY" -u "$S" export --data "$B/subset.hdf5" --split train --output "$B/train" >"$B/export.log" 2>&1
    touch "$B/export.done"
fi
if [[ ! -f "$B/stats.done" ]]; then
    "$PY" -u "$S" stats --data "$B/train/windows" --output "$B/norm_stats.json" >"$B/stats.log" 2>&1
    "$PY" - "$B" <<'PY' >"$B/windows.log"
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
paths = sorted((root / "train/windows").glob("*.npz"))
positive = []
negative = []
for path in paths:
    with np.load(path) as window:
        labels = window["success"]
        (positive if labels.any() else negative).append(path)
        print(path.name, int(labels.sum()), len(labels))
if not positive or not negative:
    raise RuntimeError("Expected both positive and negative windows")
out = root / "training-windows"
out.mkdir(exist_ok=True)
for path in positive[-2:] + negative[:2]:
    link = out / path.name
    if not link.exists():
        link.symlink_to(path)
PY
    touch "$B/stats.done"
fi
P=(--policy "$PI" --stats "$B/norm_stats.json" --device cuda)
run_stage() {
    local stage="$1"
    shift
    if [[ ! -f "$B/$stage.done" ]]; then
        echo "Running $stage"
        "$PY" -u "$@" >"$B/$stage.log" 2>&1
        touch "$B/$stage.done"
    fi
}
run_stage sft "$S" sft "${P[@]}" --data "$B/training-windows" --output "$B/square_pi.pt"
run_stage wan "$S" wan --wan "$WAN" --device cuda --data "$B/training-windows" --output "$B/square_wan.safetensors"
run_stage reward "$S" reward --device cuda --data "$B/training-windows" --output "$B/reward.pt"
E=("${P[@]}" --data "$DATA" --horizon 16 --seed 42 --epochs 2)
run_stage sft-eval "$S" eval "${E[@]}" --resume "$B/square_pi.pt"
run_stage rl "$S" rl "${P[@]}" --resume "$B/square_pi.pt" --wan "$WAN" --world "$B/square_wan.safetensors" --reward "$B/reward.pt" --data "$B/train/starts" --weight 0 --horizon 2 --steps 4 --epochs 1 --output "$B/terminal.pt"
run_stage terminal-eval "$S" eval "${E[@]}" --resume "$B/terminal.pt"

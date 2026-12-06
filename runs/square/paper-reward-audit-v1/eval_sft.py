# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    actor_sample,
    float_frames,
    make_actor,
    square_env,
    square_frame,
)

base = Path(__file__).resolve().parent
path = base.parent / "square_d0.hdf5"
old = base.parent / "baseline-preflight"
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, default=old / "square_pi.pt")
parser.add_argument("--stats", type=Path, default=old / "norm_stats.json")
parser.add_argument("--output", type=Path, default=base / "historical-sft-eval.csv")
args = parser.parse_args()
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(args.stats),
        resume=str(args.checkpoint),
        device="cuda",
    )
)
env = square_env(str(path))
used = set(sum(json.loads((base / "split.json").read_text()).values(), [])) | {
    f"demo_{i}" for i in [179, 795, 684, 137, 551, 46]
}
with h5py.File(path) as f, args.output.open("x") as output:
    w = csv.writer(output)
    w.writerow(["seed", "demo", "steps", "end_success", "ever_success"])
    ids = np.random.default_rng(707).choice(
        sorted(set(f["data"]) - used), 12, replace=False
    )
    for i, name in enumerate(ids):
        seed = [101, 202, 303][i // 4]
        random.seed(seed + i)
        np.random.seed(seed + i)
        torch.manual_seed(seed + i)
        rng = random.Random(seed + i)
        d = f["data"][name]
        env.reset()
        env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
        steps = 0
        ever = False
        done = False
        while steps < 400 and not done:
            image = float_frames([square_frame(env)], "cuda")[0]
            actions, _ = actor_sample(actor, image, rng.getrandbits(32), False)
            for cmd in actions.cpu().numpy():
                _, _, done, _ = env.step(cmd)
                steps += 1
                success = bool(env.is_success()["task"])
                ever |= success
                if done or steps >= 400:
                    break
        w.writerow([seed, name, steps, int(success), int(ever)])
        output.flush()
        print(name, steps, success, ever, flush=True)
env.env.close()

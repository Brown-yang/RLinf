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

"""Evaluate stochastic policy continuations at matched physical action boundaries."""

import argparse
import csv
import random
from pathlib import Path
from types import SimpleNamespace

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
parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=8)
args = parser.parse_args()
env = square_env(str(base.parent / "square_d0.hdf5"))
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(base / "norm_stats.json"),
        resume=str(base / "sft64.pt"),
        device="cuda",
    )
)
file = base / "branch-truth.csv"
if file.exists():
    with file.open() as f:
        done = {
            (r["demo"], int(r["boundary"]), int(r["rep"])) for r in csv.DictReader(f)
        }
else:
    done = set()
with file.open("a") as f:
    w = csv.writer(f)
    if not f.tell():
        w.writerow(
            [
                "demo",
                "boundary",
                "rep",
                "seed",
                "remaining_steps",
                "executed_steps",
                "success",
            ]
        )
    for demo_k, p in enumerate(sorted((base / "recoveries").glob("*.npz"))):
        with np.load(p) as z:
            for k, bound in enumerate((4, 12, 20)):
                for rep in range(args.repeats):
                    if (p.stem, k, rep) in done:
                        continue
                    seed = 910000 + demo_k * 1000 + k * 100 + rep
                    np.random.seed(seed)
                    random.seed(seed)
                    torch.manual_seed(seed)
                    rng = random.Random(seed)
                    env.reset()
                    env.reset_to({"model": str(z["xml"]), "states": z["initial"]})
                    for act in z["actions"][:bound]:
                        env.step(act)
                    if not np.allclose(
                        env.get_state()["states"], z["states"][k], atol=1e-8, rtol=0
                    ):
                        raise ValueError(f"Replay differs for {p.stem} boundary {k}")
                    remaining = 400 - int(z["step0"]) - bound
                    n = 0
                    terminal = False
                    while n < remaining and not terminal:
                        image = float_frames([square_frame(env)], "cuda")[0]
                        acts, _ = actor_sample(actor, image, rng.getrandbits(32), False)
                        for act in acts.cpu().numpy()[: remaining - n]:
                            _, _, terminal, _ = env.step(act)
                            n += 1
                            if terminal:
                                break
                    success = int(env.is_success()["task"])
                    w.writerow([p.stem, k, rep, seed, remaining, n, success])
                    f.flush()
                    print(p.stem, k, rep, n, success, flush=True)
env.env.close()

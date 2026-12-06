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

"""Sample policy continuations at two physical boundaries using disjoint model and simulator RNG."""

import argparse
import csv
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    History,
    TerminalSuccess,
    WanTransition,
    actor_sample,
    float_frames,
    load_weights,
    make_actor,
    square_env,
    square_frame,
    wan_config,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
parser = argparse.ArgumentParser()
parser.add_argument("arm", choices=["sim", "raw", "full"])
parser.add_argument("--relation", type=Path)
parser.add_argument("--limit", type=int, default=100)
parser.add_argument("--repeats", type=int)
args = parser.parse_args()
if args.arm == "full" and not args.relation:
    parser.error("Full requires calibrated relation checkpoint")
ids = json.loads((root / "manifests/splits.json").read_text())["credit_test"][
    : args.limit
]
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "sft64-epoch4.pt"),
        device="cuda",
    )
)
if args.arm == "sim":
    env = square_env(str(old.parent / "square_d0.hdf5"))
else:
    from wovrplus.pipelines.world_model import WorldModelPipeline

    from examples.embodiment.square_object_credit import RelationTransition

    cfg = wan_config(
        SimpleNamespace(
            wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
            world=str(old / "wan64.safetensors"),
            seed=11,
        )
    )
    relation = (
        load_weights(RelationTransition(), args.relation).cuda().eval()
        if args.relation
        else None
    )
    world = WanTransition(
        WorldModelPipeline.from_config(cfg).to("cuda").eval(), relation, 4
    )
    scorer = load_weights(TerminalSuccess(), old / "reward-aug.pt").cuda().eval()
out = root / "metrics" / f"branches-{args.arm}.csv"
completed = set()
if out.exists():
    with out.open() as stream:
        completed = {
            (r["demo"], int(r["side"]), int(r["rep"])) for r in csv.DictReader(stream)
        }
with torch.inference_mode(), out.open("a") as f:
    w = csv.writer(f, lineterminator="\n")
    if not f.tell():
        w.writerow(
            ["demo", "side", "rep", "seed", "remaining", "executed", "calls", "value"]
        )
    for i, name in enumerate(ids):
        path = root / "boundaries" / (name + ".npz")
        while not path.exists():
            failed = root / "logs/natural-boundaries.exit"
            if failed.exists():
                raise FileNotFoundError(path)
            time.sleep(10)
        with np.load(path) as z:
            for side in range(2):
                t = int(z["before"]) + 8 * side
                for rep in range(args.repeats or (32 if args.arm == "sim" else 1)):
                    if (name, side, rep) in completed:
                        continue
                    seed = (
                        (1490001 if args.arm == "sim" else 774001)
                        + i * 200
                        + side * 80
                        + rep
                    )
                    rng = random.Random(seed)
                    if args.arm == "sim":
                        np.random.seed(int(z["episode_seed"]))
                        env.reset()
                        env.reset_to({"model": str(z["xml"]), "states": z["initial"]})
                        for a in z["actions"][:t]:
                            env.step(a)
                        np.testing.assert_allclose(
                            env.get_state()["states"],
                            z["states"][side],
                            atol=1e-8,
                            rtol=0,
                        )
                        np.testing.assert_allclose(
                            square_frame(env).transpose(2, 0, 1),
                            z["history"][side, -1],
                            atol=1,
                            rtol=0,
                        )
                    else:
                        h = History(
                            torch.tensor(z["history"][side], device="cuda").float()
                            / 255,
                            torch.tensor(z["actions"][t - 4 : t], device="cuda"),
                        )
                    n = 0
                    done = False
                    calls = 0
                    while n < 400 - t and not done:
                        obs = (
                            float_frames([square_frame(env)], "cuda")[0]
                            if args.arm == "sim"
                            else h.images[-1]
                        )
                        acts, _ = actor_sample(actor, obs, rng.getrandbits(32), True)
                        if args.arm == "sim":
                            for a in acts.cpu().numpy():
                                _, _, done, _ = env.step(a)
                                n += 1
                                if done:
                                    break
                        else:
                            h = world.step(h, acts, rng.getrandbits(32))
                            n += 8
                            calls += 1
                    value = (
                        float(env.is_success()["task"])
                        if args.arm == "sim"
                        else scorer(h.images[-1:]).sigmoid().item()
                    )
                    w.writerow([name, side, rep, seed, 400 - t, n, calls, value])
                    f.flush()
if args.arm == "sim":
    env.env.close()

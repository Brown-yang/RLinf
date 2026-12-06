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

"""Estimate imagined boundary values over the same remaining task time as the simulator."""

import argparse
import csv
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from wovrplus.pipelines.world_model import WorldModelPipeline

from examples.embodiment.square_object_credit import (
    History,
    RelationTransition,
    TerminalSuccess,
    WanTransition,
    actor_sample,
    load_weights,
    make_actor,
    wan_config,
)

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=8)
parser.add_argument("--arm", choices=["raw", "full"], required=True)
args = parser.parse_args()
spec = SimpleNamespace(
    policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
    stats=str(base / "norm_stats.json"),
    resume=str(base / "sft64.pt"),
    device="cuda",
    wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
    world=str(base / "wan4.safetensors"),
    seed=42,
)
if args.arm == "full" and not (base / "wan4-sft64-calibrated.pt").is_file():
    raise FileNotFoundError(
        "Matched calibration checkpoint is required for the full arm"
    )
actor = make_actor(spec)
rel = (
    load_weights(RelationTransition(), base / "wan4-sft64-calibrated.pt").cuda().eval()
    if args.arm == "full"
    else None
)
transition = WanTransition(
    WorldModelPipeline.from_config(wan_config(spec)).to("cuda").eval(), rel, 4
)
score = load_weights(TerminalSuccess(), base / "reward-aug.pt").cuda().eval()
output = base / f"branch-imagine-{args.arm}.csv"
if output.exists():
    with output.open() as f:
        done = {
            (r["demo"], int(r["boundary"]), int(r["rep"])) for r in csv.DictReader(f)
        }
else:
    done = set()
with torch.inference_mode(), output.open("a") as f:
    w = csv.writer(f)
    if not f.tell():
        w.writerow(
            [
                "demo",
                "boundary",
                "rep",
                "seed",
                "remaining_steps",
                "calls",
                "terminal_score",
            ]
        )
    for j, p in enumerate(sorted((base / "recoveries").glob("*.npz"))):
        with np.load(p) as z:
            action = torch.tensor(z["actions"], device="cuda").float()
            history = History(
                torch.tensor(z["frames"][:5], device="cuda").float() / 255, action[:4]
            )
            boundary = [history]
            for k in (0, 1):
                boundary.append(
                    transition.step(
                        boundary[-1],
                        action[4 + k * 8 : 12 + k * 8],
                        54000 + j * 100 + k,
                    )
                )
            for k, h0 in enumerate(boundary):
                for rep in range(args.repeats):
                    if (p.stem, k, rep) in done:
                        continue
                    remaining = 400 - int(z["step0"]) - 4 - k * 8
                    seed = 910000 + j * 1000 + k * 100 + rep
                    rng = random.Random(seed)
                    h = h0
                    elapsed = 0
                    calls = 0
                    # Request the full decoded block so the final partial block can be scored exactly.
                    while elapsed < remaining:
                        acts, _ = actor_sample(
                            actor, h.images[-1], rng.getrandbits(32), False
                        )
                        n = min(8, remaining - elapsed)
                        if n == 8:
                            h = transition.step(h, acts, rng.getrandbits(32))
                            endpoint = h.images[-1:]
                        else:
                            from examples.embodiment.square_object_credit import (
                                float_frames,
                            )

                            clip = transition.pipe.generate(
                                h.sample(acts),
                                context_frames=5,
                                steps=4,
                                seed=rng.getrandbits(32),
                            )
                            frames = float_frames(clip[-8:], acts.device)
                            if rel is not None:
                                wanted = rel.predict(
                                    rel.locate(h.images)[None], acts[None]
                                )[0]
                                frames = rel.correct(frames, wanted)
                            endpoint = frames[n - 1 : n]
                        elapsed += n
                        calls += 1
                    w.writerow(
                        [
                            p.stem,
                            k,
                            rep,
                            seed,
                            remaining,
                            calls,
                            score(endpoint).sigmoid().item(),
                        ]
                    )
                    f.flush()

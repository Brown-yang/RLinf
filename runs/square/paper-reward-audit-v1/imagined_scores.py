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

"""Check the reward on matched simulated and Wan-generated endpoints."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from wovrplus.pipelines.world_model import WorldModelPipeline

from examples.embodiment.square_object_credit import (
    History,
    TerminalSuccess,
    WanTransition,
    load_weights,
    wan_config,
)

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--world",
    type=Path,
    default=base.parent / "baseline-preflight/square_wan.safetensors",
)
parser.add_argument("--output", type=Path, default=base / "imagined-scores.csv")
parser.add_argument("--split", choices=["val", "test"], default="test")
parser.add_argument("--steps", type=int, default=4)
args = parser.parse_args()
score = load_weights(TerminalSuccess(), base / "reward-aug.pt").cuda().eval()
cfg = wan_config(
    SimpleNamespace(
        wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
        world=str(args.world),
        seed=42,
    )
)
world = WanTransition(
    WorldModelPipeline.from_config(cfg).to("cuda").eval(), None, args.steps
)
with (
    torch.inference_mode(),
    h5py.File(base.parent / "square_d0.hdf5") as sim,
    args.output.open("x") as out,
):
    w = csv.writer(out)
    w.writerow(
        [
            "demo",
            "end",
            "label",
            "observed_score",
            "imagined_score",
            "observed_mae",
            "hold_last_mae",
        ]
    )
    for n, p in enumerate(sorted((base / args.split).glob("*.npz"))):
        with np.load(p) as z:
            ys = z["labels"]
            idx = z["idx"]
            ims = z["images"]
            hits = np.flatnonzero(ys)
            if not len(hits):
                continue
            for e in [hits[0] - 3, hits[-1]]:
                if e < 12 or idx[e] - idx[e - 12] != 12:
                    continue
                frames = torch.tensor(ims[e - 12 : e + 1], device="cuda").float() / 255
                actions = torch.tensor(
                    sim["data"][p.stem]["actions"][idx[e - 12] : idx[e]], device="cuda"
                ).float()
                pred = world.step(
                    History(frames[:5], actions[:4]), actions[4:], 42 + n
                ).images[-1]
                prob = (
                    score(torch.stack((frames[-1], pred))).sigmoid().flatten().tolist()
                )
                w.writerow(
                    [
                        p.stem,
                        int(idx[e]),
                        int(ys[e]),
                        *prob,
                        (pred - frames[-1]).abs().mean().item(),
                        (frames[4] - frames[-1]).abs().mean().item(),
                    ]
                )
                out.flush()

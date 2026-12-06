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

"""Compare simulated and predicted outcomes with shared history and generation noise."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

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

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--world", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--split", choices=["validation", "test"], default="validation")
args = parser.parse_args()
cfg = wan_config(
    SimpleNamespace(
        wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
        world=str(args.world),
        seed=42,
    )
)
world = WanTransition(WorldModelPipeline.from_config(cfg).to("cuda").eval(), None, 4)
score = load_weights(TerminalSuccess(), root / "reward-aug.pt").cuda().eval()
with torch.inference_mode(), args.output.open("x") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "arm",
            "success",
            "observed_score",
            "imagined_score",
            "pixel_mae",
            "observed_change",
            "imagined_change",
        ]
    )
    for i, p in enumerate(sorted((root / f"{args.split}-action-pairs").glob("*.npz"))):
        with np.load(p) as z:
            h = History(
                torch.as_tensor(z["history"], device="cuda").float() / 255,
                torch.as_tensor(z["past"], device="cuda"),
            )
            for k, arm in enumerate(("expert", "x_plus", "x_minus", "open")):
                y = torch.as_tensor(z["endpoints"][k], device="cuda").float() / 255
                a = torch.as_tensor(z["actions"][k], device="cuda")
                pred = world.step(h, a, 55000 + i).images[-1]
                if k == 0:
                    y0, pred0 = y, pred
                s = score(torch.stack([y, pred])).flatten().sigmoid().tolist()
                w.writerow(
                    [
                        p.stem,
                        arm,
                        int(z["success"][k]),
                        *s,
                        (pred - y).abs().mean().item(),
                        (y - y0).abs().mean().item(),
                        (pred - pred0).abs().mean().item(),
                    ]
                )
                out.flush()

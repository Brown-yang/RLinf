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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    RelationTransition,
    actor_sample,
    load_weights,
    make_actor,
    response_loss,
)

base = Path(__file__).resolve().parent
old = base.parent / "baseline-preflight"
cache = base.parent / "checklist-7da5cbff-TfHUlX/cached/heldout"
parser = argparse.ArgumentParser()
parser.add_argument("--cache", type=Path, default=cache)
parser.add_argument("--output", type=Path, default=base / "response-grid.csv")
args = parser.parse_args()
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "square_pi.pt"),
        device="cuda",
    )
).requires_grad_(False)
with torch.inference_mode(), args.output.open("w") as f:
    w = csv.writer(f)
    w.writerow(["training_demos", "arm", "pair", "smooth_l1"])
    for count in (4, 64):
        for arm in ("raw", "scratch", "web", "calibrated"):
            model = (
                None
                if arm == "raw"
                else load_weights(
                    RelationTransition(), base / f"robot-{count}-{arm}.pt"
                )
                .cuda()
                .eval()
            )
            for i, p in enumerate(sorted(args.cache.glob("*.npz"))):
                with np.load(p) as z:
                    d = {k: torch.from_numpy(z[k]).cuda().float() for k in z}
                frame = d["base"] / 255
                if model is not None:
                    xy = model.locate(d["history"].flatten(0, 1) / 255).reshape(
                        2, 5, 3, 2
                    )
                    rel = model.predict(xy, d["actions"])[:, -1]
                    frame = model.correct(frame, rel)

                def response(images):
                    return torch.stack(
                        [
                            actor_sample(actor, img, 42 + i, False)[0][:, :3].mean(0)
                            for img in images
                        ]
                    )[None]

                loss = response_loss(
                    response(frame), response(d["recorded"] / 255)
                ).item()
                w.writerow([count, arm, p.stem, loss])
                f.flush()

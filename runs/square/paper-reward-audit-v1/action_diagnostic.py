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

"""Compare held-out demonstrator commands with deployed policy outputs."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from examples.embodiment.square_object_credit import actor_sample, make_actor

base = Path(__file__).resolve().parent
old = base.parent / "baseline-preflight"
with (base / "action-diagnostic.csv").open("x") as out, torch.inference_mode():
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["policy", "window", "step", "axis", "expert", "predicted"])
    for policy, checkpoint, stats in [
        ("historical", old / "square_pi.pt", old / "norm_stats.json"),
        ("sft64", base / "sft64.pt", base / "norm_stats.json"),
    ]:
        actor = make_actor(
            SimpleNamespace(
                policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
                resume=checkpoint,
                stats=str(stats),
                device="cuda",
            )
        )
        for i, window in enumerate(sorted((old / "heldout/windows").glob("*.npz"))):
            with np.load(window) as data:
                image = torch.as_tensor(data["images"][0], device="cuda").float() / 255
                target = data["commands"][:8]
            sampled, _ = actor_sample(actor, image, 80000 + i, False)
            for step, (actual, predicted) in enumerate(
                zip(target, sampled.cpu().numpy())
            ):
                for axis, (a, p) in enumerate(zip(actual, predicted)):
                    w.writerow([policy, window.stem, step, axis, a, p])
        del actor
        out.flush()

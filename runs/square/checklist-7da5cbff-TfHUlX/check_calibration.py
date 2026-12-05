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
a = SimpleNamespace(
    policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
    stats=str(base / "norm_stats.json"),
    resume=str(base.parent / "baseline-preflight/square_pi.pt"),
    device="cuda",
)
actor = make_actor(a).requires_grad_(False)
with torch.inference_mode():
    for ckpt in ("relation.pt", "calibrated.pt"):
        model = load_weights(RelationTransition(), base / ckpt).cuda().eval()
        errors = []
        for i, file in enumerate(sorted((base / "cached/heldout").glob("*.npz"))):
            with np.load(file) as z:
                d = {k: torch.from_numpy(z[k]).cuda().float() for k in z}
            points = model.locate(d["history"].flatten(0, 1) / 255).reshape(2, 5, 3, 2)
            wanted = model.predict(points, d["actions"])[:, -1]

            def response(images):
                return torch.stack(
                    [
                        actor_sample(actor, f, 42 + i, False)[0][:, :3].mean(0)
                        for f in images
                    ]
                )[None]

            errors.append(
                response_loss(
                    response(model.correct(d["base"] / 255, wanted)),
                    response(d["recorded"] / 255),
                ).item()
            )
        print(ckpt, errors, np.mean(errors))

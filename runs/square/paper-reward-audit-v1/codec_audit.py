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

"""Isolate the video codec's contribution on observed validation trajectories."""

import csv
from pathlib import Path

import numpy as np
import torch
from wovrplus.models.loading import load_vae

from examples.embodiment.square_object_credit import TerminalSuccess, load_weights

base = Path(__file__).resolve().parent
vae = load_vae(
    "/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B"
).to("cuda")
model = load_weights(TerminalSuccess(), base / "reward-aug.pt").cuda().eval()
with (base / "codec-validation.csv").open("x") as out, torch.inference_mode():
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["demo", "end", "label", "observed_score", "decoded_score", "pixel_mae"])
    for p in sorted((base / "val").glob("*.npz")):
        with np.load(p) as z:
            hits = np.flatnonzero(z["labels"])
            if not len(hits):
                continue
            for e in (hits[0] - 3, hits[-1]):
                if e < 12 or z["idx"][e] - z["idx"][e - 12] != 12:
                    continue
                video = (
                    torch.as_tensor(z["images"][e - 12 : e + 1], device="cuda").float()
                    / 255
                )
                x = (video.permute(1, 0, 2, 3)[None] * 2 - 1).bfloat16()
                encoded = vae.encode(x, device="cuda")
                decoded = vae.decode(encoded, device="cuda")[0, :, -1].float()
                endpoint = ((decoded + 1) / 2).clamp(0, 1).mul(255).floor() / 255
                scores = (
                    model(torch.stack((video[-1], endpoint)))
                    .flatten()
                    .sigmoid()
                    .tolist()
                )
                w.writerow(
                    [
                        p.stem,
                        int(z["idx"][e]),
                        int(z["labels"][e]),
                        *scores,
                        (video[-1] - endpoint).abs().mean().item(),
                    ]
                )
                out.flush()

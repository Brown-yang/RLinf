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

"""A shared landmark heatmap reader trained on real robot projections only."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from examples.embodiment.square_object_credit import coordinates

root = Path(__file__).resolve().parent


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(5, 32, 5, padding=2, stride=2),
            nn.SiLU(),
            nn.Conv2d(32, 48, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(48, 48, 5, dilation=2, padding=4),
            nn.SiLU(),
            nn.Conv2d(48, 32, 7, padding=3),
            nn.SiLU(),
            nn.Conv2d(32, 3, 1),
        )

    def forward(self, x):
        x = F.interpolate(x, (96, 96), mode="bilinear", align_corners=True)
        grid = coordinates(96, 96, x).permute(2, 0, 1).expand(len(x), -1, -1, -1)
        return self.net(torch.cat([x, grid], dim=1))

    def locate(self, x):
        m = self(x)
        grid = coordinates(*m.shape[-2:], m).reshape(-1, 2)
        return m.flatten(2).softmax(-1) @ grid


def load(split, n_windows):
    names = json.loads((root / "manifests/splits.json").read_text())[
        {"high": "train_high"}.get(split, split)
    ]
    X = []
    Y = []
    for name in names:
        paths = sorted((root / "data" / split / "windows").glob(name + "_*.npz"))
        for i in np.linspace(0, len(paths) - 1, n_windows, dtype=int):
            with np.load(paths[i]) as z:
                for j in (0, 6, 12):
                    im = torch.tensor(z["images"][j : j + 1]).float() / 255
                    X.append(
                        F.interpolate(
                            im, (96, 96), mode="bilinear", align_corners=True
                        )[0]
                    )
                    Y.append(z["xy"][j])
    return torch.stack(X).cuda(), torch.tensor(np.stack(Y), device="cuda")


if __name__ == "__main__":
    torch.manual_seed(411)
    X, Y = load("high", 4)
    model = Reader().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    grid = coordinates(48, 48, X).reshape(1, 1, -1, 2)
    for step in range(1000):
        idx = torch.randint(len(X), (16,), device="cuda")
        m = model(X[idx]).flatten(2)
        targets = (-(grid - Y[idx, :, None]).square().sum(-1) / (0.04**2 * 2)).softmax(
            -1
        )
        loss = -(targets * m.log_softmax(-1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(model.state_dict(), root / "checkpoints/landmark-reader.pt")
    X, Y = load("development", 2)
    with torch.inference_mode():
        pred = torch.cat([model.locate(x) for x in X.split(32)])
    with (root / "metrics/reader-development.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["example", "role", "x_error", "y_error"])
        for i, a in enumerate((pred - Y).abs().cpu().numpy()):
            for name, (x, y) in zip(["hand", "part", "peg"], a):
                w.writerow([i, name, x, y])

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

"""Fit residual motion directly while preserving a trained image detector."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from examples.embodiment.square_object_credit import (
    RelationTransition,
    load_weights,
    relations,
)

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--count", choices=[4, 64], type=int, required=True)
parser.add_argument("--arm", choices=["scratch", "web"], required=True)
args = parser.parse_args()
torch.manual_seed(178)
folder = base / ("low-windows" if args.count == 4 else "sft-train/windows")
source = base / f"robot-{args.count}-{args.arm}.pt"
model = load_weights(RelationTransition(), source).cpu()
model.detector.requires_grad_(False)
hist = []
acts = []
targets = []
with torch.no_grad():
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as raw:
            xy = torch.as_tensor(raw["xy"])
            hist.append(model.locate(torch.as_tensor(raw["images"][:5]).float() / 255))
            acts.append(torch.as_tensor(raw["commands"][4:]))
            targets.append(relations(xy[5:]) - relations(xy[4]))
X = torch.stack(hist)
A = torch.stack(acts)
Y = torch.stack(targets)
torch.nn.init.zeros_(model.delta.weight)
torch.nn.init.zeros_(model.delta.bias)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=0.001
)
for epoch in range(20):
    for ids in torch.randperm(len(X)).split(32):
        delta = model.predict(X[ids], A[ids]) - relations(X[ids, -1])[:, None]
        loss = F.smooth_l1_loss(delta, Y[ids], beta=0.03)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
torch.save(model.state_dict(), base / f"displacement-{args.count}-{args.arm}.pt")

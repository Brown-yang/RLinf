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

"""Train capacity-matched position and relation transition controls on the locked split."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from examples.embodiment.square_object_credit import RelationTransition, relations


class AbsoluteTransition(RelationTransition):
    """Predict the three points first, then expose the same relative-coordinate interface."""

    def __init__(self):
        super().__init__()
        self.history = nn.GRU(6, 64, batch_first=True)
        self.delta = nn.Linear(64, 6)

    def positions(self, xy, actions):
        _, state = self.history(xy.flatten(-2))
        features, _ = self.commands(actions, state)
        increments = self.delta(features).reshape(xy.shape[0], -1, 3, 2)
        return xy[:, -1:] + increments.cumsum(dim=1)

    def predict(self, xy, actions):
        return relations(self.positions(xy, actions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["scratch", "absolute", "web", "shuffled"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = (
        AbsoluteTransition() if args.method == "absolute" else RelationTransition()
    ).cuda()
    if args.initial:
        model.load_state_dict(torch.load(args.initial, weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    files = sorted(args.data.glob("*.npz"))[: args.limit]
    if not files:
        raise ValueError(args.data)
    started = time.monotonic()
    with args.out.with_suffix(".csv").open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["step", "window", "loss", "parameters", "elapsed_seconds"])
        for step, i in enumerate(torch.randperm(len(files)).tolist(), 1):
            with np.load(files[i]) as z:
                truth = torch.tensor(z["xy"], device="cuda")
                act = torch.tensor(z["commands"][4:], device="cuda")
                points = model.locate(
                    torch.tensor(z["images"], device="cuda").float() / 255
                )
            if args.method == "absolute":
                pred = model.positions(points[None, :5], act[None])
                target = truth[None, 5:]
            else:
                pred = model.predict(points[None, :5], act[None])
                target = relations(truth[None, 5:])
            loss = F.smooth_l1_loss(points, truth) + F.smooth_l1_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            w.writerow(
                [
                    step,
                    files[i].stem,
                    loss.item(),
                    sum(p.numel() for p in model.parameters()),
                    time.monotonic() - started,
                ]
            )
    tmp = args.out.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(args.out)


if __name__ == "__main__":
    main()

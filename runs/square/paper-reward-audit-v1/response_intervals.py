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

"""Compute paired, demonstration-level bootstrap intervals for action-response loss."""

import argparse
import csv
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with args.data.open() as f:
    rows = list(csv.DictReader(f))
with args.output.open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "training_demos",
            "baseline",
            "comparison",
            "heldout_pairs",
            "mean_loss_difference",
            "bootstrap_lower",
            "bootstrap_upper",
        ]
    )
    for n in ("4", "64"):
        for first, second in [
            ("raw", "scratch"),
            ("scratch", "web"),
            ("web", "calibrated"),
            ("scratch", "calibrated"),
        ]:
            byarm = [
                {
                    r["pair"]: float(r["smooth_l1"])
                    for r in rows
                    if r["training_demos"] == n and r["arm"] == a
                }
                for a in (first, second)
            ]
            if byarm[0].keys() != byarm[1].keys() or not byarm[0]:
                raise ValueError(f"Incomplete pairing for {first} and {second}")
            delta = np.array([byarm[1][i] - byarm[0][i] for i in sorted(byarm[0])])
            mean = (
                np.random.default_rng(417)
                .choice(delta, size=(10000, len(delta)))
                .mean(1)
            )
            w.writerow(
                [
                    n,
                    first,
                    second,
                    len(delta),
                    delta.mean(),
                    *np.quantile(mean, [0.025, 0.975]),
                ]
            )

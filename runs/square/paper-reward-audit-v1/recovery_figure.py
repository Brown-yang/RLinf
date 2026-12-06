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

"""Show the actual boundary frames, measured geometric error, and simulator outcomes."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "recoveries/attempts.csv").open() as f:
    selected = [r for r in csv.DictReader(f) if int(r["accepted"])]
with (root / "branch-truth.csv").open() as f:
    truth = list(csv.DictReader(f))
fig, axes = plt.subplots(
    len(selected), 3, figsize=(8.8, 3.2 * len(selected)), squeeze=False
)
for i, row in enumerate(selected):
    with np.load(root / "recoveries" / (row["demo"] + ".npz")) as z:
        for k, (label, frame) in enumerate(
            zip(("Before deviation", "After deviation", "After recovery"), (4, 12, 20))
        ):
            ax = axes[i, k]
            ax.imshow(z["frames"][frame].transpose(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label)
            wins = [
                int(r["success"])
                for r in truth
                if r["demo"] == row["demo"] and int(r["boundary"]) == k
            ]
            ax.set_xlabel(
                f"{float(row[f'r{k}']) * 1000:.1f} mm  |  {sum(wins)}/{len(wins)} successes"
            )
            if k == 0:
                ax.set_ylabel(row["demo"])
fig.tight_layout()
fig.savefig(root / "simulator-recovery-cases.png", dpi=160)

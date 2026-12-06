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

"""Plot observed boundary-credit estimates versus continuation-generation calls."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "branch-truth.csv").open() as f:
    truth = list(csv.DictReader(f))
cases = sorted({r["demo"] for r in truth})
fig, axes = plt.subplots(len(cases), 2, figsize=(9, 3 * len(cases)), squeeze=False)
out = root / "tables/credit-sampling-budget.csv"
with out.open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "action",
            "method",
            "repeats_per_boundary",
            "continuation_calls",
            "sim_delta",
            "score_delta",
        ]
    )
    for i, case in enumerate(cases):
        for b, action in enumerate(("deviation", "recovery")):
            ax = axes[i, b]
            ax.set_title(f"{case} / {action}")
            ax.set_xlabel("Wan continuation calls (two boundaries)")
            ax.set_ylabel("Estimated change")
            sim = [
                [
                    int(r["success"])
                    for r in truth
                    if r["demo"] == case and int(r["boundary"]) == k
                ]
                for k in (b, b + 1)
            ]
            if not all(len(v) == 8 for v in sim):
                continue
            delta = np.mean(sim[1]) - np.mean(sim[0])
            ax.axhline(delta, ls="--", color="black", label="Simulator, 8 per boundary")
            for arm in ("raw", "full"):
                p = root / f"branch-imagine-{arm}.csv"
                if not p.exists():
                    continue
                with p.open() as rows:
                    observed = list(csv.DictReader(rows))
                # Only compare paired prefixes of completed repeat IDs.
                blocks = [
                    {
                        int(r["rep"]): r
                        for r in observed
                        if r["demo"] == case and int(r["boundary"]) == k
                    }
                    for k in (b, b + 1)
                ]
                scores = []
                costs = []
                for n in range(1, 9):
                    if not all(n - 1 in v for v in blocks):
                        break
                    cost = sum(int(v[j]["calls"]) for v in blocks for j in range(n))
                    estimate = np.mean(
                        [
                            float(blocks[1][j]["terminal_score"])
                            - float(blocks[0][j]["terminal_score"])
                            for j in range(n)
                        ]
                    )
                    scores.append(estimate)
                    costs.append(cost)
                    w.writerow([case, action, arm, n, cost, delta, estimate])
                if costs:
                    ax.plot(costs, scores, marker=".", label=arm)
            ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(root / "credit-sampling-budget.png", dpi=160)

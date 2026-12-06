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

"""Generate a held-out score distribution and a paired failure example."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
with (base / "imagined-scores.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
for ax, key, title in zip(
    axes, ["observed_score", "imagined_score"], ["Simulator frames", "Wan predictions"]
):
    for label, marker in [(0, "o"), (1, "s")]:
        scores = [float(r[key]) for r in rows if int(r["label"]) == label]
        ax.scatter(
            label + np.linspace(-0.075, 0.075, len(scores)),
            scores,
            marker=marker,
            s=18,
            alpha=0.7,
        )
    ax.axhline(0.898888, ls="--", color="0.4", lw=1)
    ax.set_xticks([0, 1], ["Near completion", "Completed"])
    ax.set_title(title)
    ax.set_xlim(-0.35, 1.35)
axes[0].set_ylabel("Predicted success probability")
fig.tight_layout()
fig.savefig(base / "heldout-score-transfer.png", dpi=160)
plt.close(fig)
with (base / "fresh-intervention-aug.csv").open() as f:
    rows = list(csv.DictReader(f))
bad = max((r for r in rows if int(r["label"]) == 0), key=lambda r: float(r["score"]))
with np.load(base / "augment/fresh" / (bad["demo"] + ".npz")) as z:
    k = int(bad["frame_or_offset_index"])
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, i, title in zip(
        axes, [0, k], ["Completed", f"Off peg, score {float(bad['score']):.3f}"]
    ):
        ax.imshow(z["images"][i].transpose(1, 2, 0))
        ax.axis("off")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(base / "heldout-offpeg-failure.png", dpi=160)
    plt.close(fig)

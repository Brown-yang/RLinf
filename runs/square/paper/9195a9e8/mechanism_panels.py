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

"""Render matched held-out endpoints and read out the frozen policy on each."""

import csv
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from readout import Reader

from examples.embodiment.square_object_credit import (
    RelationTransition,
    actor_sample,
    load_weights,
    make_actor,
    relations,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
arm = "locked-web-response-high-11"
out = root / "figures"
with (root / "progress/response-reward_test.csv").open() as f:
    scores = {(r["pair"], r["method"]): r for r in csv.DictReader(f)}
keys = sorted(k for k, m in scores if m == arm)
assert len(keys) == 64
gap = {
    k: float(scores[k, arm]["magnitude_error"])
    - float(scores[k, "raw"]["magnitude_error"])
    for k in keys
}
cases = [
    ("Improved", min(keys, key=gap.get)),
    ("Worsened", max(keys, key=gap.get)),
    ("Smallest change", min(keys, key=lambda k: abs(gap[k]))),
]
assert gap[cases[0][1]] < 0 < gap[cases[1][1]]
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "sft64-epoch4.pt"),
        device="cuda",
    )
).requires_grad_(False)
model = (
    load_weights(RelationTransition(), root / f"checkpoints/controls/{arm}.pt")
    .cuda()
    .eval()
)
reader = load_weights(Reader(), root / "checkpoints/landmark-reader.pt").cuda().eval()
records = []
with torch.inference_mode():
    for label, key in cases:
        with np.load(root / f"cache/reward_test/{key}.npz") as z:
            d = {k: torch.from_numpy(z[k]).cuda().float() for k in z.files}
        history = d["history"] / 255
        raw = d["base"] / 255
        xy = model.locate(history.flatten(0, 1)).reshape(2, 5, 3, 2)
        corrected = model.correct(raw, model.predict(xy, d["actions"])[:, -1])
        baseline = relations(reader.locate(history[:, -1]))
        fig, axes = plt.subplots(2, 3, figsize=(10, 8))
        fig.suptitle(
            f"{label}  |  {key}  |  change in response magnitude error {gap[key]:+.5f}"
        )
        for col, (method, frames) in enumerate(
            [
                ("Recorded", d["recorded"] / 255),
                ("Raw Wan", raw),
                ("Calibrated Wan", corrected),
            ]
        ):
            points = reader.locate(frames)
            disp = (relations(points) - baseline).cpu().numpy()
            cmds = []
            for side, img in enumerate(frames):
                seed = int(scores[key, arm]["policy_seed"])
                cmd = (
                    actor_sample(actor, img, seed, False)[0][:, :3]
                    .mean(0)
                    .cpu()
                    .numpy()
                )
                cmds.append(cmd)
                ax = axes[side, col]
                ax.imshow(img.permute(1, 2, 0).cpu().clamp(0, 1))
                ax.set_title(f"{method}  |  branch {side}")
                ax.set_xticks([])
                ax.set_yticks([])

                def fmt(v):
                    return ", ".join(f"{x:+.3f}" for x in v)

                ax.set_xlabel(
                    f"Part-hand: {fmt(disp[side, :2])}\nPart-target: {fmt(disp[side, 2:])}\nPolicy xyz: {fmt(cmd)}"
                )
                records.append(
                    [label, key, side, method, seed, gap[key], *disp[side], *cmd]
                )
            source, prefix = (
                ("raw", "ref") if col == 0 else ("raw" if col == 1 else arm, "pred")
            )
            np.testing.assert_allclose(
                cmds[1] - cmds[0],
                [float(scores[key, source][prefix + "_" + c]) for c in "xyz"],
                atol=1e-5,
            )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"mechanism-{key}.png", dpi=150)
        plt.close(fig)
with (out / "mechanism-cases.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "category",
            "pair",
            "branch",
            "method",
            "policy_seed",
            "change_in_magnitude_error",
            "part_hand_dx",
            "part_hand_dy",
            "part_target_dx",
            "part_target_dy",
            "action_x",
            "action_y",
            "action_z",
        ]
    )
    w.writerows(records)

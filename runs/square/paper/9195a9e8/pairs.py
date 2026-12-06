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

"""Build split-isolated measured-offset pairs with matched subsequent commands."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

root = Path(__file__).resolve().parent
dataset = root.parents[1] / "square_d0.hdf5"
parser = argparse.ArgumentParser()
parser.add_argument(
    "split", choices=["train_low", "train_high", "development", "reward_test"]
)
parser.add_argument("--limit", type=int)
args = parser.parse_args()
ids = json.loads((root / "manifests/splits.json").read_text())[args.split][: args.limit]
out = root / "pairs" / args.split
out.mkdir(parents=True, exist_ok=True)
env = square_env(str(dataset))
with h5py.File(dataset) as h:
    for i, name in enumerate(ids):
        d = h["data"][name]
        for j, back in enumerate((32, 20)):
            dest = out / f"{name}_{back}.npz"
            if dest.exists():
                continue
            axis = (i + j) % 2
            amp = (
                (0.25 if j == 0 else 0.45)
                if args.split == "reward_test"
                else (0.15 if j == 0 else 0.45)
            )
            t = len(d["actions"]) - back
            pair = []
            clipped = 0
            offsets = []
            for sign in (-1, 1):
                cmds = d["actions"][t : t + 12].astype("float32")
                raw = cmds[:4, axis] + sign * amp
                clipped += int(np.sum(abs(raw) > 1))
                cmds[:4, axis] = np.clip(raw, -1, 1)
                np.random.seed(345934 + i * 2 + j)
                env.reset()
                env.reset_to({"model": d.attrs["model_file"], "states": d["states"][t]})
                sim = env.env.sim
                gr = sim.model.site_name2id("gripper0_grip_site")
                part = sim.model.body_name2id("SquareNut_main")
                peg = sim.model.body_name2id("peg1")
                cam = sim.model.camera_name2id("agentview")
                frames = [square_frame(env).transpose(2, 0, 1).copy()]
                for a in cmds[:4]:
                    env.step(a)
                    frames.append(square_frame(env).transpose(2, 0, 1).copy())
                offsets.append(
                    (sim.data.site_xpos[gr] - sim.data.body_xpos[peg]).copy()
                )
                for a in cmds[4:]:
                    env.step(a)
                xyz = np.stack(
                    [
                        sim.data.site_xpos[gr],
                        sim.data.body_xpos[part],
                        sim.data.body_xpos[peg],
                    ]
                )
                local = (xyz - sim.data.cam_xpos[cam]) @ sim.data.cam_xmat[cam].reshape(
                    3, 3
                )
                xy = (
                    local[:, :2]
                    * [1, -1]
                    / -local[:, 2:]
                    / np.tan(np.deg2rad(sim.model.cam_fovy[cam]) / 2)
                ).astype("float32")
                pair.append(
                    (
                        frames,
                        cmds[:4],
                        cmds[4:],
                        square_frame(env).transpose(2, 0, 1).copy(),
                        xy,
                    )
                )
            np.testing.assert_equal(pair[0][2], pair[1][2])
            order = np.argsort(np.asarray(offsets)[:, axis])
            gap = offsets[1][axis] - offsets[0][axis]
            values = dict(
                zip(
                    ["history", "past_commands", "actions", "recorded", "next_xy"],
                    map(np.stack, zip(*(pair[k] for k in order))),
                )
            )
            np.savez_compressed(dest.with_suffix(".tmp.npz"), **values)
            with dest.with_suffix(".csv").open("w") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(
                    [
                        "demo",
                        "split",
                        "step",
                        "axis",
                        "amplitude",
                        "clipped_commands",
                        "signed_gap_m",
                        "expected_order",
                        "norm_gap_m",
                    ]
                )
                w.writerow(
                    [
                        name,
                        args.split,
                        t,
                        axis,
                        amp,
                        clipped,
                        gap,
                        gap > 0,
                        np.linalg.norm(offsets[1] - offsets[0]),
                    ]
                )
            dest.with_suffix(".tmp.npz").replace(dest)
env.env.close()

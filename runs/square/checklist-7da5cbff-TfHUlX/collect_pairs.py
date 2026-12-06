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

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

root = Path(__file__).resolve().parent
dataset = root.parent / "square_d0.hdf5"
parser = argparse.ArgumentParser(
    description="Replay paired lateral perturbations in Square"
)
parser.add_argument("--manifest", type=Path, help="JSON mapping from split to demo IDs")
parser.add_argument("--split", default="test")
parser.add_argument("--output", type=Path, default=root / "pairs")
args = parser.parse_args()
groups = {
    "train": ["demo_179", "demo_795"],
    "heldout": ["demo_684", "demo_137", "demo_551", "demo_46"],
}
if args.manifest:
    groups = {args.split: json.loads(args.manifest.read_text())[args.split]}
env = square_env(str(dataset))


def frame():
    return square_frame(env).transpose(2, 0, 1).copy()


def landmarks():
    sim = env.env.sim
    m, d = sim.model, sim.data
    cam = m.camera_name2id("agentview")
    xyz = np.stack(
        [
            d.site_xpos[m.site_name2id("gripper0_grip_site")],
            d.body_xpos[m.body_name2id("SquareNut_main")],
            d.body_xpos[m.body_name2id("peg1")],
        ]
    )
    local = (xyz - d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3, 3)
    return (
        local[:, :2] * [1, -1] / -local[:, 2:] / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2)
    ).astype("float32")


with h5py.File(dataset) as data:
    for split, ids in groups.items():
        folder = args.output / split
        folder.mkdir(exist_ok=True, parents=True)
        for idx in ids:
            demo = data[f"data/{idx}"]
            t = len(demo["actions"]) - 20
            pairs = []
            for sign in [-1, 1]:
                env.reset()
                env.reset_to(
                    {"model": demo.attrs["model_file"], "states": demo["states"][t]}
                )
                commands = demo["actions"][t : t + 12].astype("float32")
                commands[:4, 0] = np.clip(commands[:4, 0] + sign * 0.15, -1, 1)
                frames = [frame()]
                for cmd in commands[:4]:
                    env.step(cmd)
                    frames.append(frame())
                for cmd in commands[4:]:
                    env.step(cmd)
                pairs.append((frames, commands[:4], commands[4:], frame(), landmarks()))
            np.savez_compressed(
                folder / f"{idx}.npz",
                **dict(
                    zip(
                        ["history", "past_commands", "actions", "recorded", "next_xy"],
                        map(np.stack, zip(*pairs)),
                    )
                ),
            )
env.env.close()

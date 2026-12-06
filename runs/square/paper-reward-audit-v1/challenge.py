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

"""Pair completed frames with nearby off-peg placements at the same gripper pose."""

import csv
import json
from pathlib import Path

import h5py
import torch

from examples.embodiment.square_object_credit import (
    TerminalSuccess,
    load_weights,
    square_env,
    square_frame,
)

base = Path(__file__).resolve().parent
data = base.parent / "square_d0.hdf5"
env = square_env(str(data))
arm = load_weights(TerminalSuccess(), base / "reward-candidate.pt").cuda().eval()


def score():
    image = torch.tensor(square_frame(env).copy(), device="cuda").permute(2, 0, 1)[None]
    with torch.inference_mode():
        return arm(image.float() / 255).sigmoid().item()


with h5py.File(data) as h, (base / "off-peg-probe.csv").open("w") as output:
    w = csv.writer(output)
    w.writerow(["demo", "dx_m", "dy_m", "success", "score"])
    for name in json.loads((base / "split.json").read_text())["test"]:
        d = h["data"][name]
        env.reset()
        env.reset_to({"model": d.attrs["model_file"], "states": d["states"][-1]})
        env.step(d["actions"][-1])
        if not env.is_success()["task"]:
            continue
        sim = env.env.sim
        nut = next(n for n in env.env.nuts if n.name == "SquareNut")
        joint = nut.joints[0]
        orig = sim.data.get_joint_qpos(joint).copy()
        for dx, dy in [(0, 0), (0.06, 0), (-0.06, 0), (0, 0.06), (0, -0.06)]:
            pose = orig.copy()
            pose[:2] += [dx, dy]
            sim.data.set_joint_qpos(joint, pose)
            sim.forward()
            w.writerow([name, dx, dy, int(env.is_success()["task"]), score()])
env.env.close()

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

"""Probe restored demonstration state, controller drift, and Panda gripper polarity."""

import csv

import h5py
import numpy as np
from diagnose_timeout import old, out, position

from examples.embodiment.square_object_credit import square_env

path = old.parent / "square_d0.hdf5"
env = square_env(str(path))
records = []
with h5py.File(path) as h:
    for name in ("demo_879", "demo_693"):
        d = h["data"][name]
        for suffix in (0, 24, 8):
            start = 0 if suffix == 0 else len(d["actions"]) - suffix
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][start]})
            initial_state_error = np.max(
                np.abs(env.get_state()["states"] - d["states"][start])
            )
            for a in d["actions"][start:]:
                env.step(a)
            s = position(env)
            records.append(
                [
                    name,
                    start,
                    len(d["actions"]),
                    initial_state_error,
                    s["peg_xy"],
                    s["oz"],
                    s["on_peg"],
                    s["success"],
                    int(d["rewards"][-1]),
                ]
            )
        env.reset_to({"states": d["states"][-1]})
        s = position(env)
        records.append(
            [
                name,
                len(d["states"]) - 1,
                "saved_state",
                0,
                s["peg_xy"],
                s["oz"],
                s["on_peg"],
                s["success"],
                int(d["rewards"][-1]),
            ]
        )
    d = h["data/demo_967"]
    with (out / "gripper.csv").open("w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(
            ["command", "t", "finger_joint_1", "finger_joint_2", "aperture_proxy"]
        )
        for side in (-1, 1):
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
            for t in range(17):
                q = [
                    float(env.env.sim.data.get_joint_qpos(j))
                    for j in env.env.robots[0].gripper.joints
                ]
                w.writerow([side, t, *q, sum(abs(x) for x in q)])
                if t < 16:
                    env.step(np.array([0.0] * 6 + [side]))
env.env.close()
with (out / "expert_restore.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "start",
            "end",
            "restore_max_error",
            "nut_peg_xy",
            "nut_height",
            "on_peg",
            "success",
            "dataset_final_reward",
        ]
    )
    w.writerows(records)

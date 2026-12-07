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

"""Swap arm and gripper commands on the first two development layouts."""

import csv
import random
from types import SimpleNamespace

import h5py
import numpy as np
from diagnose_timeout import old, out, position

from examples.embodiment.square_object_credit import (
    actor_sample,
    float_frames,
    make_actor,
    square_env,
    square_frame,
)

path = old.parent / "square_d0.hdf5"
env = square_env(str(path))
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "sft64-epoch4.pt"),
        device="cuda",
    )
)
with h5py.File(path) as h, (out / "grasp_swap.csv").open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "seed",
            "expert_channels",
            "steps",
            "min_handle_m",
            "max_nut_rise_m",
            "first_bilateral_grasp",
            "first_grasp_and_lift",
        ]
    )
    for i, name in enumerate(("demo_967", "demo_139")):
        d = h["data"][name]
        for mode in ("arm", "gripper"):
            seed = 54100 + i
            np.random.seed(seed)
            rng = random.Random(seed)
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
            z0 = position(env)["oz"]
            minimum = float("inf")
            rise = 0
            grasp = None
            lift = None
            for t in range(120):
                if t % 8 == 0:
                    cmds = (
                        actor_sample(
                            actor,
                            float_frames([square_frame(env)], "cuda")[0],
                            rng.getrandbits(32),
                            False,
                        )[0]
                        .cpu()
                        .numpy()
                    )
                cmd = cmds[t % 8].copy()
                if mode == "arm":
                    cmd[:6] = d["actions"][t, :6]
                else:
                    cmd[6] = d["actions"][t, 6]
                env.step(cmd)
                s = position(env)
                minimum = min(minimum, s["handle_dist"])
                rise = max(rise, s["oz"] - z0)
                if s["grasp"] and grasp is None:
                    grasp = t + 1
                if s["grasp"] and s["oz"] - z0 >= 0.03 and lift is None:
                    lift = t + 1
            w.writerow([name, seed, mode, t + 1, minimum, rise, grasp, lift])
            f.flush()
env.env.close()

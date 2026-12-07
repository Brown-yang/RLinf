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

"""Evaluate the frozen SFT from real development grasp and transport boundaries."""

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
with h5py.File(path) as h, (out / "suffix.csv").open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "stage",
            "t",
            "rng_seed",
            "grasp",
            "height_above_start",
            "peg_xy",
            "prefix_position_max_error",
            "suffix_steps",
            "ever_success",
            "final_success",
            "last_peg_xy",
            "last_height",
            "expert_final_success",
        ]
    )
    for i, name in enumerate(("demo_967", "demo_139")):
        d = h["data"][name]
        records = [
            r
            for r in csv.DictReader((out / (name + ".csv")).open())
            if r["method"] == "expert"
        ]
        z0 = float(records[0]["oz"])
        for stage in ("lifted", "near"):
            row = next(
                (
                    r
                    for r in records
                    if int(r["grasp"])
                    and float(r["oz"]) - z0 >= 0.03
                    and (stage == "lifted" or float(r["peg_xy"]) < 0.04)
                ),
                None,
            )
            if row is None:
                continue
            t = int(row["t"])
            s = 54100 + i
            np.random.seed(s)
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
            for a in d["actions"][:t]:
                env.step(a)
            initial = position(env)
            err = max(
                abs(initial[k] - float(row[k]))
                for k in ("gx", "gy", "gz", "ox", "oy", "oz")
            )
            if err > 1e-6:
                raise ValueError(f"Prefix failed to reproduce: {err}")
            rng = random.Random(s)
            n = 0
            ever = False
            done = False
            while t + n < 400 and not done:
                acts = actor_sample(
                    actor,
                    float_frames([square_frame(env)], "cuda")[0],
                    rng.getrandbits(32),
                    False,
                )[0]
                for act in acts.cpu().numpy():
                    _, _, done, _ = env.step(act)
                    n += 1
                    ever |= bool(env.is_success()["task"])
                    if t + n == 400 or done:
                        break
            final = position(env)
            w.writerow(
                [
                    name,
                    stage,
                    t,
                    s,
                    initial["grasp"],
                    initial["oz"] - z0,
                    initial["peg_xy"],
                    err,
                    n,
                    int(ever),
                    final["success"],
                    final["peg_xy"],
                    final["oz"],
                    records[-1]["success"],
                ]
            )
            f.flush()
env.env.close()

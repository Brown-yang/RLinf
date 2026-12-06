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

"""Replay expert commands and the frozen SFT from matched development states, with videos."""

import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np

from examples.embodiment.square_object_credit import (
    actor_sample,
    float_frames,
    make_actor,
    square_env,
    square_frame,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
names = json.loads((root / "manifests/splits.json").read_text())["development"][:8]
env = square_env(str(old.parent / "square_d0.hdf5"))
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "sft64-epoch4.pt"),
        device="cuda",
    )
)
video = root / "video"
video.mkdir(exist_ok=True)
with (
    h5py.File(old.parent / "square_d0.hdf5") as h,
    (root / "metrics/development-replay.csv").open("x") as out,
):
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "method",
            "seed",
            "steps",
            "success",
            "ever_success",
            "timeout",
            "video",
        ]
    )
    for i, name in enumerate(names):
        d = h["data"][name]
        for arm in ("expert", "sft"):
            rng = random.Random(54100 + i)
            np.random.seed(54100 + i)
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
            path = video / f"{name}-{arm}.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (256, 256)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Video writer failed: {path}")
            ever = False
            done = False
            t = 0
            horizon = len(d["actions"]) if arm == "expert" else 400
            while t < horizon and not done:
                frame = square_frame(env)
                if arm == "sft":
                    cmds = (
                        actor_sample(
                            actor,
                            float_frames([frame], "cuda")[0],
                            rng.getrandbits(32),
                            False,
                        )[0]
                        .cpu()
                        .numpy()
                    )
                else:
                    cmds = d["actions"][t : t + 8]
                for cmd in cmds:
                    _, _, done, _ = env.step(cmd)
                    t += 1
                    if t % 2 == 0:
                        writer.write(cv2.cvtColor(square_frame(env), cv2.COLOR_RGB2BGR))
                    success = bool(env.is_success()["task"])
                    ever |= success
                    if t == horizon or done:
                        break
            writer.release()
            w.writerow(
                [
                    name,
                    arm,
                    54100 + i,
                    t,
                    int(success),
                    int(ever),
                    int(t == 400 and not success),
                    path.relative_to(root),
                ]
            )
            out.flush()
env.env.close()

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

"""Replay paired lateral deviations and corrections before a verified successful insertion."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

base = Path(__file__).resolve().parent
data = base.parent / "square_d0.hdf5"
out = base / "recoveries"
out.mkdir(exist_ok=True)
env = square_env(str(data))


def geometry():
    sim = env.env.sim
    p = sim.data.body_xpos[sim.model.body_name2id("SquareNut_main")]
    target = sim.data.body_xpos[sim.model.body_name2id("peg1")]
    return float(np.linalg.norm((p - target)[:2]))


def attempt(d, t, sign, amplitude):
    orig = d["actions"][t:].astype("float32")
    actual = orig.copy()
    actual[4:12, 0] = np.clip(actual[4:12, 0] + sign * amplitude, -1, 1)
    actual[12:20, 0] = np.clip(actual[12:20, 0] - sign * amplitude, -1, 1)
    env.reset()
    env.reset_to({"model": d.attrs["model_file"], "states": d["states"][t]})
    frames = []
    states = []
    dist = []
    for i, act in enumerate(actual):
        if i <= 20:
            frames.append(square_frame(env).transpose(2, 0, 1).copy())
        if i in (4, 12, 20):
            states.append(env.get_state()["states"].copy())
            dist.append(geometry())
        env.step(act)
    ok = bool(env.is_success()["task"])
    return (
        ok,
        dist,
        {
            "initial": d["states"][t],
            "xml": d.attrs["model_file"],
            "actions": actual,
            "original_actions": orig,
            "frames": np.stack(frames),
            "states": np.stack(states),
            "step0": t,
        },
    )


with h5py.File(data) as h, (out / "attempts.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        ["demo", "t", "sign", "amplitude", "success", "r0", "r1", "r2", "accepted"]
    )
    for demo in json.loads((base / "split.json").read_text())["test"]:
        d = h["data"][demo]
        accepted = False
        for back in (38, 48):
            t = len(d["actions"]) - back
            for sign in (1, -1):
                ok, dist, record = attempt(d, t, sign, 0.25)
                accepted = (
                    ok and dist[1] > dist[0] + 0.002 and dist[2] < dist[1] - 0.002
                )
                w.writerow([demo, t, sign, 0.25, int(ok), *dist, int(accepted)])
                f.flush()
                if accepted:
                    np.savez_compressed(out / (demo + ".npz"), **record)
                    break
            if accepted:
                break
env.env.close()

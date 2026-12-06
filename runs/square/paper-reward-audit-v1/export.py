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

import json
from pathlib import Path

import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

base = Path(__file__).resolve().parent
path = base.parent / "square_d0.hdf5"
env = square_env(str(path))
with h5py.File(path) as h:
    excluded = {f"demo_{i}" for i in [179, 795, 684, 137, 551, 46]}
    ids = (
        np.random.default_rng(20261206)
        .permutation(sorted(set(h["data"]) - excluded))[:96]
        .tolist()
    )
    splits = {"train": ids[:64], "val": ids[64:80], "test": ids[80:]}
    (base / "split.json").write_text(json.dumps(splits, indent=2))
    for group, names in splits.items():
        out = base / group
        out.mkdir(exist_ok=True)
        for name in names:
            dest = out / (name + ".npz")
            if dest.exists():
                continue
            d = h["data"][name]
            states = d["states"][:]
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": states[0]})
            idx = np.unique(
                np.r_[
                    np.arange(0, len(states), 12),
                    np.arange(max(0, len(states) - 32), len(states)),
                ]
            )
            frames = []
            labels = []
            for i in idx:
                env.reset_to({"states": states[i]})
                labels.append(bool(env.is_success()["task"]))
                frames.append(square_frame(env).transpose(2, 0, 1).copy())
            env.step(d["actions"][-1])
            labels.append(bool(env.is_success()["task"]))
            frames.append(square_frame(env).transpose(2, 0, 1).copy())
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, images=np.stack(frames), labels=labels, idx=np.r_[idx, len(states)]
            )
            tmp.replace(dest)
            print(group, name, len(labels), sum(labels), flush=True)
env.env.close()

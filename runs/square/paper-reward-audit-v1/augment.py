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

root = Path(__file__).resolve().parent
path = root.parent / "square_d0.hdf5"
env = square_env(str(path))
rng = np.random.default_rng(72911)
splits = json.loads((root / "split.json").read_text())
with h5py.File(path) as data:
    exclude = set(sum(splits.values(), [])) | {
        f"demo_{i}" for i in (179, 795, 684, 137, 551, 46)
    }
    # Exclude the twelve SFT evaluation layouts as well.
    others = sorted(set(data["data"]) - exclude)
    sft = set(np.random.default_rng(707).choice(others, 12, replace=False))
    splits["fresh"] = rng.choice(sorted(set(others) - sft), 16, replace=False).tolist()
    (root / "aug-split.json").write_text(json.dumps(splits, indent=2))
    for group in ("train", "val", "fresh"):
        out = root / "augment" / group
        out.mkdir(parents=True, exist_ok=True)
        for demo in splits[group]:
            d = data["data"][demo]
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][-1]})
            env.step(d["actions"][-1])
            if not env.is_success()["task"]:
                continue
            sim = env.env.sim
            joint = next(n for n in env.env.nuts if n.name == "SquareNut").joints[0]
            orig = sim.data.get_joint_qpos(joint).copy()
            offsets = [(0.0, 0.0)]
            for angle in rng.uniform(0, 2 * np.pi, 8):
                v = np.array([np.cos(angle), np.sin(angle)])
                offsets.append(v * rng.uniform(0.04, 0.075) / max(abs(v)))
            frames = []
            ys = []
            for dx, dy in offsets:
                q = orig.copy()
                q[:2] += [dx, dy]
                sim.data.set_joint_qpos(joint, q)
                sim.forward()
                frames.append(square_frame(env).transpose(2, 0, 1).copy())
                ys.append(bool(env.is_success()["task"]))
            np.savez_compressed(
                out / (demo + ".npz"), images=frames, labels=ys, offset=offsets
            )
            print(group, demo, sum(ys), flush=True)
env.env.close()

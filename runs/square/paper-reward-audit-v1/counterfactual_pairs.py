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

"""Replay alternative action chunks after the same observed four-command prefix."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

root = Path(__file__).resolve().parent
data = root.parent / "square_d0.hdf5"
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["val", "train", "test"], default="val")
args = parser.parse_args()
prefix = {"val": "validation", "train": "training", "test": "test"}[args.split]
out = root / f"{prefix}-action-pairs"
windows = root / "training-action-windows"
if args.split == "train":
    windows.mkdir(exist_ok=True)
out.mkdir(exist_ok=True)
env = square_env(str(data))
with h5py.File(data) as h, (root / f"{prefix}-action-labels.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["demo", "start", "arm", "success"])
    for p in sorted((root / args.split).glob("*.npz")):
        with np.load(p) as sample:
            hits = sample["idx"][sample["labels"]]
        if not len(hits):
            continue
        d = h["data"][p.stem]
        t = int(hits[0]) - 12
        original = np.asarray(d["actions"][t : t + 12], dtype=np.float32)
        history = None
        cmds = []
        targets = []
        labels = []
        for arm in ("expert", "x_plus", "x_minus", "open"):
            action = original.copy()
            if arm.startswith("x_"):
                action[4:, 0] = np.clip(
                    action[4:, 0] + (0.75 if arm == "x_plus" else -0.75), -1, 1
                )
            elif arm == "open":
                action[4:, 6] = -1
            np.random.seed(18042)
            env.reset()
            env.reset_to({"model": d.attrs["model_file"], "states": d["states"][t]})
            frames = [square_frame(env).transpose(2, 0, 1).copy()]
            for cmd in action[:4]:
                env.step(cmd)
                frames.append(square_frame(env).transpose(2, 0, 1).copy())
            state = env.get_state()["states"]
            if history is None:
                history = np.stack(frames)
                reference_state = state.copy()
            else:
                np.testing.assert_allclose(state, reference_state, rtol=0, atol=1e-8)
                np.testing.assert_allclose(frames, history, rtol=0, atol=1)
            for cmd in action[4:]:
                env.step(cmd)
                if args.split == "train":
                    frames.append(square_frame(env).transpose(2, 0, 1).copy())
            if args.split == "train":
                np.savez_compressed(
                    windows / f"{p.stem}-{arm}.npz",
                    images=np.stack(frames),
                    commands=action,
                )
            cmds.append(action[4:])
            targets.append(square_frame(env).transpose(2, 0, 1).copy())
            labels.append(int(env.is_success()["task"]))
            writer.writerow([p.stem, t, arm, labels[-1]])
        np.savez_compressed(
            out / p.name,
            history=history,
            past=original[:4],
            actions=cmds,
            endpoints=targets,
            success=labels,
        )
        f.flush()
env.env.close()

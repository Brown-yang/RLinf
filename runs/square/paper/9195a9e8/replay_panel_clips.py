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

"""Replay the selected matched branches and verify their cached endpoint pixels."""

import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

root = Path(__file__).resolve().parent
dataset = root.parents[1] / "square_d0.hdf5"
ids = json.loads((root / "manifests/splits.json").read_text())["reward_test"]
with (root / "figures/mechanism-cases.csv").open() as f:
    keys = sorted({row["pair"] for row in csv.DictReader(f)})
env = square_env(str(dataset))
with h5py.File(dataset) as h:
    for key in keys:
        demo, back = key.rsplit("_", 1)
        with np.load(root / f"pairs/reward_test/{key}.npz") as pair:
            d = h["data"][demo]
            t = len(d["actions"]) - int(back)
            clips = []
            for side in (0, 1):
                np.random.seed(345934 + 2 * ids.index(demo) + (int(back) == 20))
                env.reset()
                env.reset_to({"model": d.attrs["model_file"], "states": d["states"][t]})
                frames = [square_frame(env).copy()]
                for act in np.concatenate(
                    [pair["past_commands"][side], pair["actions"][side]]
                ):
                    env.step(act)
                    frames.append(square_frame(env).copy())
                np.testing.assert_array_equal(
                    frames[-1], pair["recorded"][side].transpose(1, 2, 0)
                )
                clips.append(frames)
        path = root / f"video/mechanism-{key}.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (512, 256)
        )
        assert writer.isOpened()
        for left, right in zip(*clips, strict=True):
            writer.write(
                cv2.cvtColor(np.concatenate([left, right], axis=1), cv2.COLOR_RGB2BGR)
            )
        writer.release()
        capture = cv2.VideoCapture(str(path))
        assert sum(1 for _ in iter(lambda: capture.read()[0], False)) == 13
        capture.release()
env.env.close()

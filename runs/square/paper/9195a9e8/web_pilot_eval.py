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

"""Rebuild six-frame Assembly101 pilot windows and score frozen Web checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    RelationTransition,
    load_weights,
    relations,
)

root = Path(__file__).resolve().parent / "web-six-pilot"


def prepare():
    recordings = {
        r["id"]: r
        for r in json.loads((root / "selection.json").read_text())["recordings"]
    }
    rng = np.random.default_rng(67231)
    rows = []
    for clip in json.loads((root / "quality.json").read_text()):
        if not clip["intervals"]:
            continue
        directory = root / clip["directory"]
        spec = json.loads((directory / "clip.json").read_text())
        source = spec["source_id"]
        split = recordings[source]["split"]
        with (directory / "tracks.csv").open() as f:
            points = list(csv.DictReader(f))
        assert [r["role"] for r in points] == ["hand", "part", "target"] * spec[
            "frames"
        ]
        xy = np.array(
            [[float(r["x_in_crop"]), float(r["y_in_crop"])] for r in points], np.float32
        ).reshape(-1, 3, 2)
        visible = np.array([int(r["visible"]) for r in points]).reshape(-1, 3)
        xy = (
            2
            * (xy + np.array(spec["crop"][:2], np.float32))
            / np.array([1919, 1079], np.float32)
            - 1
        )
        for start, end in clip["intervals"]:
            for i in range(start, end - 4):
                if not visible[i : i + 6].all():
                    continue
                fname = f"{source}_{spec['start']}_{i:03d}.npz"
                path = root / "windows" / split / fname
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, xy=xy[i : i + 6])
                if split == "train":
                    shuffled = root / "windows/shuffled" / fname
                    shuffled.parent.mkdir(exist_ok=True)
                    perm = np.r_[rng.permutation(4), 4, 5]
                    np.savez_compressed(shuffled, xy=xy[i : i + 6][perm])
                rows.append(
                    [
                        source,
                        split,
                        clip["directory"],
                        fname,
                        spec["start"] + i * spec["stride"],
                    ]
                )
    for folder, split in (
        ("train", "train"),
        ("shuffled", "train"),
        ("validation", "validation"),
    ):
        expected = {r[3] for r in rows if r[1] == split}
        observed = {p.name for p in (root / "windows" / folder).glob("*.npz")}
        if expected != observed:
            raise ValueError(f"{folder} window files differ from the reviewed manifest")
    with (root / "window_manifest.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["recording", "split", "clip", "file", "start_frame"])
        w.writerows(rows)


def evaluate():
    torch.manual_seed(42)
    models = {"random": RelationTransition().eval()}
    for name in ("ordered", "shuffled"):
        models[name] = load_weights(
            RelationTransition(), root / "checkpoints" / f"{name}.pt"
        ).eval()
    rows = []
    with (root / "window_manifest.csv").open() as f, torch.inference_mode():
        for row in csv.DictReader(f):
            if row["split"] != "validation":
                continue
            with np.load(root / "windows/validation" / row["file"]) as data:
                xy = torch.from_numpy(data["xy"])[None]
            last = relations(xy[:, -2])
            actual = relations(xy[:, -1]) - last
            predictions = {"hold": torch.zeros_like(actual)}
            predictions.update(
                {
                    name: model.predict(xy[:, :-1])[:, 0] - last
                    for name, model in models.items()
                }
            )
            for name, value in predictions.items():
                errors = (value - actual).abs().reshape(2, 2).mean(1).tolist()
                rows.append([row["recording"], row["file"], name, *errors])
    with (root / "heldout_windows.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["recording", "file", "method", "part_hand_mae", "part_target_mae"])
        w.writerows(rows)
    with (root / "heldout_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["recording", "method", "windows", "part_hand_mae", "part_target_mae"]
        )
        for method in ["hold", "random", "ordered", "shuffled"]:
            means = []
            n = 0
            for source in sorted({r[0] for r in rows}):
                errors = [r[3:] for r in rows if r[0] == source and r[2] == method]
                val = np.mean(errors, axis=0)
                means.append(val)
                n += len(errors)
                w.writerow([source, method, len(errors), *val])
            w.writerow(["recording_macro", method, n, *np.mean(means, axis=0)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "evaluate"])
    if parser.parse_args().stage == "prepare":
        prepare()
    else:
        evaluate()

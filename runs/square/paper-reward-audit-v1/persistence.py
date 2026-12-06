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

"""Measure the zero-displacement reference on the object ablation windows."""

import argparse
import csv
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--windows", type=Path, default=root.parent / "baseline-preflight/heldout/windows"
)
parser.add_argument("--output", type=Path, default=root / "persistence.csv")
args = parser.parse_args()
with args.output.open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["window", "step", "part_hand_mae", "part_peg_mae"])
    for p in sorted(args.windows.glob("*.npz")):
        with np.load(p) as f:
            xy = f["xy"]
        displacements = xy[5:] - xy[4]
        error = np.stack(
            [
                np.abs(displacements[:, 1] - displacements[:, i]).mean(-1)
                for i in [0, 2]
            ],
            axis=1,
        )
        for k, (hand, peg) in enumerate(error, 1):
            w.writerow([p.stem, k, hand, peg])

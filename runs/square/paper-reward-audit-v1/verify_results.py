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

"""Verify scene splits, complete paired samples, continuation budgets, and policy evaluation IDs."""

import csv
import itertools
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def rows(file):
    with (root / file).open() as f:
        return list(csv.DictReader(f))


split = json.loads((root / "aug-split.json").read_text())
for a, b in itertools.combinations(split, 2):
    if set(split[a]) & set(split[b]):
        raise ValueError(f"Overlapping trajectory IDs in {a} and {b}")
for tag, n in [("training", 64), ("validation", 16), ("test", 16)]:
    labels = rows(f"{tag}-action-labels.csv")
    expected = set(
        split[{"training": "train", "validation": "val", "test": "test"}[tag]]
    )
    keys = {(r["demo"], r["arm"]) for r in labels}
    if len(labels) != 4 * n or keys != set(
        itertools.product(expected, ["expert", "x_plus", "x_minus", "open"])
    ):
        raise ValueError(
            f"Incomplete or duplicated action intervention labels for {tag}"
        )
    if tag == "training":
        continue
    names = (
        [
            "wan4-action-transfer.csv",
            "wan64-action-transfer.csv",
            "wan-action-transfer.csv",
        ]
        if tag == "validation"
        else ["wan64-action-test.csv", "wan-action-action-test.csv"]
    )
    for name in names:
        predictions = rows(name)
        if len(predictions) != len(labels) or {
            (r["demo"], r["arm"], r["success"]) for r in predictions
        } != {(r["demo"], r["arm"], r["success"]) for r in labels}:
            raise ValueError(f"Prediction/label mismatch in {name}")
truth = rows("branch-truth.csv")


def branch_key(r):
    return (
        r["demo"],
        int(r["boundary"]),
        int(r["rep"]),
        int(r["seed"]),
        int(r["remaining_steps"]),
    )


if len(truth) != 48 or len({branch_key(r) for r in truth}) != 48:
    raise ValueError("Expected 48 unique simulator continuations")
for arm in ("raw", "full"):
    data = rows(f"branch-imagine-{arm}.csv")
    if len(data) != 48 or {branch_key(r) for r in data} != {
        branch_key(r) for r in truth
    }:
        raise ValueError(f"Expected the same 48 continuation keys for {arm}")
    if any(int(r["calls"]) != math.ceil(int(r["remaining_steps"]) / 8) for r in data):
        raise ValueError(f"Inconsistent measured continuation budget for {arm}")
reference = [(r["demo"], r["seed"]) for r in rows("historical-sft-eval.csv")]
if len(reference) != 12 or len(set(reference)) != 12:
    raise ValueError("Expected 12 distinct evaluation cases")
for file in [
    "sft64-eval.csv",
    "sft64-epoch4-eval.csv",
    "ppo-integration/terminal/eval.csv",
]:
    if [(r["demo"], r["seed"]) for r in rows(file)] != reference:
        raise ValueError(f"Unpaired policy evaluation for {file}")
response = rows("response-holdout.csv")
if len(response) != 128 or {
    (r["training_demos"], r["arm"], r["pair"]) for r in response
} != set(
    itertools.product(
        ["4", "64"], ["raw", "scratch", "web", "calibrated"], split["test"]
    )
):
    raise ValueError("Incomplete 16-demo ablation grid")
print(
    "Passed split isolation, intervention labels, 48 paired branches per method, measured calls, 12 paired policy evaluations, and 128 response records."
)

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

import csv
import json
from pathlib import Path

import numpy as np
from metrics import roc_auc_score

base = Path(__file__).resolve().parent


def read(part):
    with (base / (part + "-scores.csv")).open() as f:
        rows = list(csv.DictReader(f))
    return tuple(
        np.array([conv(row[col]) for row in rows])
        for col, conv in [
            ("demo", str),
            ("success", int),
            ("near_negative", int),
            ("score", float),
        ]
    )


_, y, h, s = read("val")
thresholds = np.unique(s)
j = [(s[y == 1] >= t).mean() - (s[h == 1] >= t).mean() for t in thresholds]
threshold = float(thresholds[np.argmax(j)])
d, y, h, s = read("test")
groups = np.unique(d)


def summary(idx):
    yy, hh, ss = y[idx], h[idx], s[idx]
    mask = (yy + hh) > 0
    if not yy.any() or not hh.any():
        return [np.nan] * 3
    return [
        roc_auc_score(yy[mask], ss[mask]),
        (ss[yy == 1] >= threshold).mean(),
        (ss[hh == 1] >= threshold).mean(),
    ]


rng = np.random.default_rng(887)
boots = [
    summary(
        np.concatenate(
            [
                np.flatnonzero(d == g)
                for g in rng.choice(groups, len(groups), replace=True)
            ]
        )
    )
    for _ in range(2000)
]
result = {
    "validation_threshold": threshold,
    "test_demos": len(groups),
    "metrics_names": ["near_auc", "sensitivity", "near_false_positive_rate"],
    "estimates": summary(np.arange(len(d))),
    "bootstrap95": np.nanquantile(boots, [0.025, 0.975], axis=0).tolist(),
}
(base / "test-operating-point.json").write_text(json.dumps(result, indent=2))
print(result)

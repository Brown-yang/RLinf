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

"""Measure global and within-scene discrimination on complete transfer experiments."""

import csv
from pathlib import Path

import numpy as np
from metrics import roc_auc_score

root = Path(__file__).resolve().parent
sources = [
    ("sim-action-test", "wan64-action-test.csv", 64, "success", "observed_score"),
    ("wan64-action-test", "wan64-action-test.csv", 64, "success", "imagined_score"),
    (
        "wan-interventions-action-test",
        "wan-action-action-test.csv",
        64,
        "success",
        "imagined_score",
    ),
    ("wan64-time-test", "wan64-time-test.csv", 32, "label", "imagined_score"),
    (
        "wan-interventions-time-test",
        "wan-action-time-test.csv",
        32,
        "label",
        "imagined_score",
    ),
    (
        "wan-interventions-action-validation",
        "wan-action-transfer.csv",
        64,
        "success",
        "imagined_score",
    ),
    (
        "wan-interventions-time-validation",
        "wan-action-val.csv",
        32,
        "label",
        "imagined_score",
    ),
    ("historical-test", "imagined-scores.csv", 32, "label", "imagined_score"),
    ("codec-validation", "codec-validation.csv", 32, "label", "decoded_score"),
    ("sim-validation", "codec-validation.csv", 32, "label", "observed_score"),
    ("wan4-4", "wan4-val-scores.csv", 32, "label", "imagined_score"),
    ("wan4-12", "wan4-val-12.csv", 32, "label", "imagined_score"),
    ("wan4-20", "wan4-val-20.csv", 32, "label", "imagined_score"),
    ("wan64-4", "wan64-val-4.csv", 32, "label", "imagined_score"),
    ("wan64-20", "wan64-val-20.csv", 32, "label", "imagined_score"),
    (
        "sim-action-validation",
        "wan4-action-transfer.csv",
        64,
        "success",
        "observed_score",
    ),
    (
        "wan4-action-validation",
        "wan4-action-transfer.csv",
        64,
        "success",
        "imagined_score",
    ),
    (
        "wan64-action-validation",
        "wan64-action-transfer.csv",
        64,
        "success",
        "imagined_score",
    ),
]
with (root / "tables/reward-transfer-summary.csv").open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "condition",
            "demos",
            "endpoints",
            "positives",
            "tp",
            "fp",
            "pooled_auc",
            "informative_scenes",
            "within_scene_auc",
            "bootstrap_low",
            "bootstrap_high",
        ]
    )
    for name, file, expected, yk, sk in sources:
        if not (root / file).exists():
            continue
        with (root / file).open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected:
            continue
        y = np.array([int(r[yk]) for r in rows])
        s = np.array([float(r[sk]) for r in rows])
        ids = np.array([r["demo"] for r in rows])
        scores = []
        for demo in sorted(set(ids)):
            mask = ids == demo
            if len(set(y[mask])) == 2:
                scores.append(roc_auc_score(y[mask], s[mask]))
        rng = np.random.default_rng(744)
        boots = rng.choice(scores, size=(10000, len(scores))).mean(1)
        w.writerow(
            [
                name,
                len(set(ids)),
                len(s),
                sum(y),
                sum((s >= 0.8988881707191467) & (y == 1)),
                sum((s >= 0.8988881707191467) & (y == 0)),
                roc_auc_score(y, s),
                len(scores),
                np.mean(scores),
                *np.quantile(boots, [0.025, 0.975]),
            ]
        )

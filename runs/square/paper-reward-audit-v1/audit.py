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
from pathlib import Path

import numpy as np
import torch
from metrics import average_precision_score, roc_auc_score

from examples.embodiment.square_object_credit import TerminalSuccess, load_weights

base = Path(__file__).resolve().parent
old = base.parent / "baseline-preflight"
model = load_weights(TerminalSuccess(), old / "reward.pt").cuda().eval()
rows = {}
labels = []
scores = []
with torch.inference_mode():
    for p in sorted((old / "heldout/windows").glob("*.npz")):
        demo, offset = p.stem.rsplit("_", 1)
        with np.load(p) as z:
            labs = z["success"].astype(int)
            probs = (
                model(torch.tensor(z["images"], device="cuda").float() / 255)
                .sigmoid()
                .flatten()
                .tolist()
            )
            for i, (y, s) in enumerate(zip(labs, probs)):
                key = (demo, int(offset) + i)
                if key in rows:
                    assert rows[key][0] == y and abs(rows[key][1] - s) < 1e-5
                rows[key] = (y, s)
                labels.append(y)
                scores.append(s)
first = {
    d: min(i for (demo, i), (y, s) in rows.items() if demo == d and y)
    for d in {d for d, i in rows}
    if any(y for (demo, i), (y, s) in rows.items() if demo == d)
}
with (base / "historical-scores.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["demo", "frame", "success", "score", "within_8_before_first_success"])
    for (d, i), (y, s) in sorted(rows.items()):
        w.writerow([d, i, y, s, int(d in first and 0 < first[d] - i <= 8 and not y)])
for name, items in [
    ("window frames", list(zip(labels, scores))),
    ("unique frames", list(rows.values())),
    (
        "near completion",
        [
            (y, s)
            for (d, i), (y, s) in rows.items()
            if y or (d in first and 0 < first[d] - i <= 8)
        ],
    ),
]:
    y, s = np.array(items).T
    print(
        name,
        len(y),
        int(y.sum()),
        "predicted success",
        int((s >= 0.5).sum()),
        "ROC-AUC",
        roc_auc_score(y, s),
        "AP",
        average_precision_score(y, s),
        "range",
        s.min(),
        s.max(),
    )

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
import torch
from metrics import roc_auc_score

from examples.embodiment.square_object_credit import TerminalSuccess, load_weights

base = Path(__file__).resolve().parent
model = load_weights(TerminalSuccess(), base / "reward-candidate.pt").cuda()
rng = np.random.default_rng(774)
torch.manual_seed(774)


def load(directory, perturbed):
    X = []
    Y = []
    H = []
    keys = []
    for p in sorted(directory.glob("*.npz")):
        with np.load(p) as d:
            y = d["labels"]
            X.append(d["images"])
            Y.extend(y)
            if perturbed:
                H.extend(~y)
                ids = np.arange(len(y))
            else:
                ids = d["idx"]
                hits = ids[y]
                H.extend(
                    (~y) & (ids < hits[0]) & (ids >= hits[0] - 8)
                    if len(hits)
                    else np.zeros(len(y), bool)
                )
            keys.extend((p.stem, int(i)) for i in ids)
    return (
        torch.tensor(np.concatenate(X), device="cuda"),
        np.array(Y),
        np.array(H),
        keys,
    )


def score(data):
    x, y, h, _ = data
    with torch.inference_mode():
        s = (
            torch.cat(
                [model(xi.float() / 255).flatten().sigmoid() for xi in x.split(64)]
            )
            .cpu()
            .numpy()
        )
    mask = y | h
    return s, float(roc_auc_score(y[mask], s[mask]))


tr = load(base / "train", False)
ta = load(base / "augment/train", True)
val = load(base / "val", False)
va = load(base / "augment/val", True)
opt = torch.optim.AdamW(model.parameters(), lr=0.0004)
best = -1
for step in range(1, 1601):
    inputs = []
    labels = []
    for dataset, group, n in [
        (tr, 1, 8),
        (tr, 2, 4),
        (tr, 0, 4),
        (ta, 1, 8),
        (ta, 2, 8),
    ]:
        x, y, h, _ = dataset
        mask = y if group == 1 else h if group == 2 else ~(y | h)
        idx = rng.choice(np.flatnonzero(mask), n)
        inputs.append(x[idx])
        labels.extend(y[idx])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(torch.cat(inputs).float() / 255).flatten(),
        torch.as_tensor(np.asarray(labels), device="cuda").float(),
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        auc = [score(data)[1] for data in [val, va]]
        print(step, auc, flush=True)
        if min(auc) > best:
            best = min(auc)
            torch.save(model.state_dict(), base / "reward-aug.pt")
model.load_state_dict(torch.load(base / "reward-aug.pt", weights_only=True))
scores = [score(data)[0] for data in [val, va]]
# Equal weight to the two validation challenges when selecting the decision threshold.
cand = np.unique(np.concatenate(scores))


def youden(t):
    return np.mean(
        [
            (s[data[1]] >= t).mean() - (s[data[2]] >= t).mean()
            for data, s in zip((val, va), scores)
        ]
    )


th = float(max(cand, key=youden))
report = {}
for name, data in [
    ("test-natural", load(base / "test", False)),
    ("fresh-intervention", load(base / "augment/fresh", True)),
]:
    s, auc = score(data)
    _, y, h, keys = data
    report[name] = {
        "threshold": th,
        "auc": auc,
        "positive": int(y.sum()),
        "negative": int(h.sum()),
        "tp": int((s[y] >= th).sum()),
        "fp": int((s[h] >= th).sum()),
    }
    with (base / (name + "-aug.csv")).open("w") as f:
        w = csv.writer(f)
        w.writerow(["demo", "frame_or_offset_index", "label", "hard_negative", "score"])
        for key, label, hard, v in zip(keys, y, h, s):
            w.writerow([*key, int(label), int(hard), v])
print(report, flush=True)
(base / "aug-report.json").write_text(json.dumps(report, indent=2))

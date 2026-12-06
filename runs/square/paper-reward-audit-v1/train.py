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
from metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from examples.embodiment.square_object_credit import TerminalSuccess

base = Path(__file__).resolve().parent
split = json.loads((base / "split.json").read_text())
torch.manual_seed(20261206)
rng = np.random.default_rng(20261206)


def dataset(key):
    images = []
    ys = []
    hard = []
    refs = []
    for demo in split[key]:
        with np.load(base / key / (demo + ".npz")) as z:
            y = z["labels"]
            idx = z["idx"]
            success = idx[y]
            near = (
                np.zeros_like(y)
                if len(success) == 0
                else (~y) & (idx < success[0]) & (idx >= success[0] - 8)
            )
            hard.extend(near)
            ys.extend(y)
            images.append(z["images"])
            refs.extend((demo, int(i)) for i in idx)
    return (
        torch.from_numpy(np.concatenate(images)).cuda(),
        np.asarray(ys),
        np.asarray(hard),
        refs,
    )


model = TerminalSuccess().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=0.001)


def measure(data):
    x, y, h, _ = data
    with torch.no_grad():
        s = (
            torch.cat([model(v.float() / 255).flatten().sigmoid() for v in x.split(32)])
            .cpu()
            .numpy()
        )
    m = y | h
    return s, {
        "auc": roc_auc_score(y, s),
        "near_auc": roc_auc_score(y[m], s[m]),
        "ap": average_precision_score(y, s),
        "n": len(y),
        "positive": int(y.sum()),
        "near_negative": int(h.sum()),
    }


tr = dataset("train")
val = dataset("val")
x, y, h, _ = tr
best = -1
for step in range(1, 601):
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(mask), size=n)
            for mask, n in [(y, 16), (h, 8), (~(y | h), 8)]
        ]
    )
    loss = F.binary_cross_entropy_with_logits(
        model(x[idx].float() / 255).flatten(),
        torch.tensor(y[idx], device="cuda").float(),
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        _, metrics = measure(val)
        print(step, metrics, flush=True)
        if metrics["near_auc"] > best:
            best = metrics["near_auc"]
            torch.save(model.state_dict(), base / "reward-candidate.pt")
model.load_state_dict(torch.load(base / "reward-candidate.pt", weights_only=True))
for key, data in [("val", val), ("test", dataset("test"))]:
    s, metrics = measure(data)
    x, y, h, refs = data
    print(key, metrics, flush=True)
    with (base / (key + "-scores.csv")).open("w") as f:
        w = csv.writer(f)
        w.writerow(["demo", "frame", "success", "near_negative", "score"])
        for (d, i), label, near, score in zip(refs, y, h, s):
            w.writerow([d, i, int(label), int(near), score])
    (base / (key + "-metrics.json")).write_text(json.dumps(metrics, indent=2))

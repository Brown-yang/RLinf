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
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

out = Path(__file__).resolve().parent / "manifests"
square = out.parents[2]
old = square / "paper-reward-audit-v1"
prior = json.loads((old / "aug-split.json").read_text())
used = set(sum(prior.values(), [])) | {
    f"demo_{i}" for i in (179, 795, 684, 137, 551, 46)
}
with (old / "historical-sft-eval.csv").open() as f:
    used.update(r["demo"] for r in csv.DictReader(f))
with (
    h5py.File(square / "square_d0.hdf5") as h,
    (out / "demonstrations.csv").open("x") as f,
):
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "actions",
            "positive_reward_transitions",
            "initial_state_sha256",
            "xml_sha256",
        ]
    )
    initial = {}
    for name, d in h["data"].items():
        state = hashlib.sha256(d["states"][0].tobytes()).hexdigest()
        initial[name] = state
        w.writerow(
            [
                name,
                len(d["actions"]),
                int((d["rewards"][:] > 0).sum()),
                state,
                hashlib.sha256(d.attrs["model_file"].encode()).hexdigest(),
            ]
        )
    names = (
        np.random.default_rng(919509).permutation(sorted(set(initial) - used)).tolist()
    )
high = prior["train"] + names[:36]
groups = {
    "train_high": high,
    "development": names[36:68],
    "reward_test": names[68:100],
    "credit_test": names[100:200],
    "eval": names[200:300],
    "historical_excluded": sorted(used - set(high)),
}
assert len(set(sum(groups.values(), []))) == sum(map(len, groups.values()))
groups["train_low"] = high[:20]
(out / "splits.json").write_text(json.dumps(groups, indent=2))
with (out / "eval_starts.jsonl").open("x") as f:
    for i, name in enumerate(groups["eval"]):
        print(
            json.dumps(
                {
                    "demo": name,
                    "initial_state_sha256": initial[name],
                    "seed": 950000 + i,
                }
            ),
            file=f,
        )

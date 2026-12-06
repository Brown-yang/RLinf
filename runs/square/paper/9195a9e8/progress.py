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

"""Snapshot completed rows and per-job evidence for lightweight progress publication."""

import csv
import json
from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parent
out = root / "progress"
out.mkdir(exist_ok=True)
for filename in ["branches-sim.csv", "branches-raw.csv", "branches-full.csv"]:
    src = root / "metrics" / filename
    if src.exists():
        copyfile(src, out / filename)
for file in (root / "tables").glob("*"):
    if file.suffix in [".csv", ".tex"]:
        copyfile(file, out / file.name)
for name in ["boundaries.jsonl"]:
    copyfile(root / "manifests" / name, out / name)
episodes = [
    json.loads(p.read_text()) for p in sorted((root / "metrics/eval").glob("*/*.json"))
]
with (out / "policy-episodes.jsonl").open("w") as f:
    for r in episodes:
        print(json.dumps(r), file=f)
with (out / "ppo-updates.jsonl").open("w") as f:
    for p in sorted((root / "metrics").glob("raw-*.jsonl")):
        for line in p.read_text().splitlines():
            if line.endswith("}"):
                print(json.dumps({"run_id": p.stem, **json.loads(line)}), file=f)
with (out / "runs.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["run_id", "start", "end", "exit_code", "sha", "command"])
    for p in sorted((root / "logs").glob("*.start")):

        def get(s):
            q = p.with_suffix(s)
            return q.read_text().strip() if q.is_file() else ""

        w.writerow(
            [
                p.stem,
                get(".start"),
                get(".end"),
                get(".exit"),
                get(".sha"),
                get(".command"),
            ]
        )
with (out / "pair_manifest.csv").open("w") as f:
    w = None
    for p in sorted((root / "pairs").glob("*/*.csv")):
        with p.open() as g:
            r = csv.DictReader(g)
            for row in r:
                if w is None:
                    w = csv.DictWriter(
                        f, fieldnames=["pair_id", *row], lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow({"pair_id": p.stem, **row})

for split in ["development", "reward_test"]:
    for family in ["response", "image"]:
        files = sorted((root / "metrics" / f"{family}-{split}").glob("*.csv"))
        if files:
            with (out / f"{family}-{split}.csv").open("w") as dest:
                for index, path in enumerate(files):
                    with path.open() as src:
                        header = next(src)
                        if index == 0:
                            dest.write(header)
                        dest.writelines(src)
for figure in ["credit-scatter.png", "policy-budget.png"]:
    path = root / "figures" / figure
    if path.exists():
        copyfile(path, out / figure)

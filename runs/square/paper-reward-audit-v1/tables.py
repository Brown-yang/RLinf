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

"""Summarize only observed outcomes from the server records."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

base = Path(__file__).resolve().parent
out = base / "tables"
out.mkdir(exist_ok=True)


def read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, columns, rows):
    with (out / (name + ".csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)

    def esc(x):
        return str(x).replace("_", r"\_")

    with (out / (name + ".tex")).open("w") as f:
        print(
            r"\begin{tabular}{" + "l" * len(columns) + "}",
            r"\toprule",
            sep="\n",
            file=f,
        )
        for row in [columns, *rows]:
            print(" & ".join(map(esc, row)) + r" \\", file=f)
        print(r"\bottomrule", r"\end{tabular}", sep="\n", file=f)


rows = []
persistence = read(base / "persistence.csv")
if persistence:
    rows.append(
        [
            "--",
            "Zero displacement",
            len(persistence),
            *[
                f"{np.mean([float(r[key]) for r in persistence]):.5f}"
                for key in ("part_hand_mae", "part_peg_mae")
            ],
            "--",
            "--",
        ]
    )
for count in [4, 64]:
    responses = read(base / "response-grid.csv")
    for arm in ["raw", "scratch", "web", "calibrated"]:
        data = read(base / f"robot-{count}-{arm}.csv")
        resp = [
            float(r["smooth_l1"])
            for r in responses
            if r["arm"] == arm and int(r["training_demos"]) == count
        ]
        if not data and not resp:
            continue
        mae = [
            f"{np.mean([float(r[key]) for r in data]):.5f}" if data else "--"
            for key in ("part_hand_mae", "part_peg_mae")
        ]
        rows.append(
            [
                count,
                arm,
                len(data),
                *mae,
                len(resp),
                f"{np.mean(resp):.7f}" if resp else "--",
            ]
        )
write(
    "table-III-components",
    ["Demos", "Method", "Steps", "Hand MAE", "Peg MAE", "Pairs", "Response loss"],
    rows,
)
# Trajectory-level holdout collected independently of the four historical response pairs.
motion_dir = base / "heldout-motion"
heldout_responses = read(base / "response-holdout.csv")
motion_rows = []
supplement = []
for name in [
    "persistence",
    "raw",
    *[
        f"{family}-{n}-{arm}"
        for family, arms in [
            ("robot", ("scratch", "web", "calibrated")),
            ("displacement", ("scratch", "web")),
        ]
        for n in (4, 64)
        for arm in arms
    ],
]:
    data = read(motion_dir / (name + ".csv"))
    if data and len({r["window"].rsplit("_", 1)[0] for r in data}) != 16:
        continue
    if name == "raw":
        resp = [
            float(r["smooth_l1"])
            for r in heldout_responses
            if r["training_demos"] == "4" and r["arm"] == "raw"
        ]
    elif name.startswith("robot-"):
        _, count, arm = name.split("-")
        resp = [
            float(r["smooth_l1"])
            for r in heldout_responses
            if r["training_demos"] == count and r["arm"] == arm
        ]
    else:
        resp = []
    if not data and len(resp) != 16:
        continue
    mae = [
        f"{np.mean([float(r[key]) for r in data]):.5f}" if data else "--"
        for key in ("part_hand_mae", "part_peg_mae")
    ]
    row = [
        name,
        len(data),
        *mae,
        len(resp),
        f"{np.mean(resp):.7f}" if len(resp) == 16 else "--",
    ]
    if name == "persistence" or name.startswith("displacement-"):
        supplement.append(row[:4])
    if not name.startswith("displacement-"):
        motion_rows.append(row)
if motion_rows:
    write(
        "table-III-16-demo-holdout",
        ["Method", "Steps", "Hand MAE", "Peg MAE", "Pairs", "Response loss"],
        motion_rows,
    )
if supplement:
    write(
        "supplement-direct-displacement",
        ["Method", "Steps", "Hand MAE", "Peg MAE"],
        supplement,
    )
rows = []
for ckpt, path in [
    ("Historical SFT", base / "historical-sft-eval.csv"),
    ("64-demo SFT", base / "sft64-eval.csv"),
    ("64-demo SFT, four epochs", base / "sft64-epoch4-eval.csv"),
]:
    data = read(path)
    for seed in sorted({r["seed"] for r in data}):
        selected = [r for r in data if r["seed"] == seed]
        rows.append(
            [
                ckpt,
                seed,
                len(selected),
                sum(int(r["end_success"]) for r in selected),
                sum(int(r["ever_success"]) for r in selected),
            ]
        )
write(
    "table-II-policy",
    ["Policy", "Eval seed", "Episodes", "Terminal successes", "Ever successful"],
    rows,
)
rows = []
truth = read(base / "branch-truth.csv")
for arm in ["raw", "full"]:
    imagined = read(base / f"branch-imagine-{arm}.csv")
    for demo in sorted({r["demo"] for r in truth}):
        for k, kind in enumerate(["deviation", "recovery"]):
            est = []
            n = []
            for data, key in [(truth, "success"), (imagined, "terminal_score")]:
                vals = [
                    [
                        float(r[key])
                        for r in data
                        if r["demo"] == demo and int(r["boundary"]) == b
                    ]
                    for b in [k, k + 1]
                ]
                n.extend(map(len, vals))
                if all(len(v) == 8 for v in vals):
                    if key == "success":
                        intervals = [
                            binomtest(int(sum(v)), len(v)).proportion_ci(0.975)
                            for v in vals
                        ]
                        # Simultaneous exact intervals give a conservative 95% delta interval.
                        lo = intervals[1].low - intervals[0].high
                        hi = intervals[1].high - intervals[0].low
                    est.append(np.mean(vals[1]) - np.mean(vals[0]))
            if len(est) == 2:
                rows.append(
                    [
                        arm,
                        demo,
                        kind,
                        *n,
                        *[f"{v:.6g}" for v in est],
                        f"{lo:.4f}",
                        f"{hi:.4f}",
                        (
                            "tie"
                            if est[0] == 0
                            else str(int(np.sign(est[0]) == np.sign(est[1])))
                        ),
                    ]
                )
write(
    "table-I-credit",
    [
        "Method",
        "Case",
        "Action",
        "Sim before",
        "Sim after",
        "Wan before",
        "Wan after",
        "Sim delta",
        "Wan delta",
        "Sim CI low",
        "Sim CI high",
        "Sign match",
    ],
    rows,
)
trialdb = base / "real-layouts.sqlite"
if trialdb.is_file():
    import sqlite3

    with sqlite3.connect(f"file:{trialdb}?mode=ro", uri=True) as db:
        real = [
            [a, n, "--" if wins is None else wins]
            for a, n, wins in db.execute(
                "SELECT policy,COUNT(success),SUM(success) FROM trials GROUP BY policy"
            )
        ]
    write("table-IV-real", ["Policy", "Executed", "Successes"], real)

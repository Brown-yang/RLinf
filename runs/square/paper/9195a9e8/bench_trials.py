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

"""Register three-policy physical layouts and summarize only operator-observed trials."""

import argparse
import csv
import itertools
import json
import random
import sqlite3
from pathlib import Path

from scipy.stats import binomtest

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["plan", "record", "summary"])
parser.add_argument("--db", type=Path, required=True)
parser.add_argument("--output", type=Path)
parser.add_argument("--record", type=Path)
args = parser.parse_args()
if args.action != "plan" and not args.db.exists():
    parser.error("Missing trial database")
with sqlite3.connect(args.db) as db:
    if args.action == "plan":
        db.execute(
            "CREATE TABLE trials(layout TEXT, policy TEXT, position INTEGER, record TEXT, PRIMARY KEY(layout,policy))"
        )
        rng = random.Random(14019)
        orders = list(itertools.permutations(["sft", "terminal", "full"])) * 5
        rng.shuffle(orders)
        with args.output.open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["layout", "policy", "position"])
            for i, order in enumerate(orders, 1):
                for j, arm in enumerate(order, 1):
                    key = [f"L{i:03}", arm, j]
                    w.writerow(key)
                    db.execute("INSERT INTO trials VALUES(?,?,?,NULL)", key)
    elif args.action == "record":
        record = json.loads(args.record.read_text())
        for k in [
            "layout",
            "policy",
            "checkpoint",
            "task",
            "operator",
            "video_id",
            "initial_photo",
            "initial_pose",
            "deployment_version",
            "acceptance",
        ]:
            if not record.get(k):
                parser.error(f"Missing {k}")
        for k in ["finished", "deviated", "recovered", "timeout", "intervention"]:
            if type(record.get(k)) is not bool:
                parser.error(f"Expected Boolean {k}")
        if record["recovered"] and not (record["finished"] and record["deviated"]):
            parser.error("Recovery requires deviation and completion")
        if record["finished"] and (record["intervention"] or record["timeout"]):
            parser.error("Assisted or timed-out trials cannot be marked finished")
        updated = db.execute(
            "UPDATE trials SET record=? WHERE layout=? AND policy=? AND record IS NULL",
            (json.dumps(record), record["layout"], record["policy"]),
        ).rowcount
        if updated != 1:
            parser.error("Unknown or previously recorded layout-policy trial")
    else:
        with args.output.open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "policy",
                    "outcome",
                    "numerator",
                    "denominator",
                    "rate",
                    "lower_95",
                    "upper_95",
                ]
            )
            for arm in ["sft", "terminal", "full"]:
                rows = [
                    json.loads(r[0])
                    for r in db.execute(
                        "SELECT record FROM trials WHERE policy=? AND record IS NOT NULL",
                        (arm,),
                    )
                ]
                for label in ["finished", "deviated", "recovered"]:
                    n = (
                        sum(r["deviated"] for r in rows)
                        if label == "recovered"
                        else len(rows)
                    )
                    wins = sum(r[label] for r in rows)
                    ci = binomtest(wins, n).proportion_ci() if n else ["NA", "NA"]
                    w.writerow(
                        [
                            arm,
                            label,
                            wins if n else "NA",
                            n,
                            wins / n if n else "NA",
                            *ci,
                        ]
                    )

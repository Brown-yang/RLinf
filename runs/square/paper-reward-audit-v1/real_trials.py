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

"""Prepare paired bench trials and record operator-observed assembly outcomes."""

import argparse
import csv
import json
import random
import sqlite3
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("action", choices=["plan", "record", "summary"])
parser.add_argument("--db", type=Path, required=True)
parser.add_argument("--layouts", type=int)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--layout")
parser.add_argument("--policy", choices=["baseline", "full"])
parser.add_argument("--success", type=int, choices=[0, 1])
parser.add_argument(
    "--pose-json",
    help="Measured layout and reset tolerances in the bench coordinate system",
)
parser.add_argument("--checkpoint")
parser.add_argument("--log", help="Actual episode log or video path")
args = parser.parse_args()
if args.action != "plan" and not args.db.is_file():
    parser.error("Missing trial database")
with sqlite3.connect(args.db) as db:
    if args.action == "plan":
        if not args.layouts or args.layouts < 1:
            parser.error("Expected positive --layouts")
        db.execute(
            "CREATE TABLE trials(layout TEXT, policy TEXT, run_order INTEGER, success INTEGER, pose TEXT, checkpoint TEXT, log TEXT, PRIMARY KEY(layout,policy))"
        )
        rng = random.Random(args.seed)
        for i in range(args.layouts):
            arms = ["baseline", "full"]
            rng.shuffle(arms)
            db.executemany(
                "INSERT INTO trials(layout,policy,run_order) VALUES(?,?,?)",
                [(f"L{i + 1:03d}", arm, order + 1) for order, arm in enumerate(arms)],
            )
        with args.db.with_suffix(".csv").open("x") as f:
            w = csv.writer(f)
            w.writerow(["layout", "policy", "within_layout_order"])
            w.writerows(
                db.execute(
                    "SELECT layout,policy,run_order FROM trials ORDER BY layout,run_order"
                )
            )
    elif args.action == "record":
        if None in (
            args.layout,
            args.policy,
            args.success,
            args.pose_json,
            args.checkpoint,
            args.log,
        ):
            parser.error(
                "Record requires layout, policy, success, measured pose, checkpoint and log"
            )
        pose = json.loads(args.pose_json)
        if not isinstance(pose, dict) or not pose:
            parser.error("Expected a nonempty measured pose object")
        n = db.execute(
            "UPDATE trials SET success=?,pose=?,checkpoint=?,log=? WHERE layout=? AND policy=? AND success IS NULL",
            (
                args.success,
                args.pose_json,
                args.checkpoint,
                args.log,
                args.layout,
                args.policy,
            ),
        ).rowcount
        if n != 1:
            parser.error("Unknown trial or already recorded")
    else:
        for row in db.execute(
            "SELECT policy,COUNT(success),SUM(success) FROM trials GROUP BY policy"
        ):
            print(row)
        print(
            "completed pairs, mean paired success difference:",
            db.execute(
                "SELECT COUNT(*),AVG(f.success-b.success) FROM trials f JOIN trials b USING(layout) WHERE f.policy='full' AND b.policy='baseline' AND f.success IS NOT NULL AND b.success IS NOT NULL"
            ).fetchone(),
        )

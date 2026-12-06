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

"""Resolve matched PPO budgets into complete training runs."""

import argparse
import csv
import math
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--horizon", type=int, required=True)
parser.add_argument("--repeats", type=int, required=True)
parser.add_argument("--ppo-epochs", type=int, required=True)
parser.add_argument("--fixed-rollouts", type=int, required=True)
parser.add_argument("--call-budget", type=int)
parser.add_argument("--seeds", type=int, nargs="+", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
h = args.horizon
r = args.repeats
if min(h, r, args.ppo_epochs, args.fixed_rollouts) <= 0:
    parser.error("Horizon, repeats, epochs and rollouts must be positive")
credit_calls = h + r * h * (h + 1) // 2
unit = math.lcm(h, credit_calls)
budget = args.call_budget if args.call_budget is not None else unit
if budget <= 0 or budget % unit:
    parser.error(f"Exact equal-call comparisons require a positive multiple of {unit}")
if len(set(args.seeds)) != len(args.seeds):
    parser.error("Training seeds must be distinct")
with args.output.open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "comparison",
            "arm",
            "seed",
            "horizon",
            "repeats",
            "weight",
            "use_relation",
            "rollouts",
            "optimizer_updates",
            "planned_wan_calls",
        ]
    )
    for seed in args.seeds:
        for arm, rel, credit in [
            ("terminal", False, False),
            ("relation", True, False),
            ("credit", False, True),
            ("full", True, True),
        ]:
            per = credit_calls if credit else h
            for comparison, n in [
                ("updates", args.fixed_rollouts),
                ("calls", budget // per),
            ]:
                w.writerow(
                    [
                        comparison,
                        arm,
                        seed,
                        h,
                        r,
                        0.5 if credit else 0,
                        int(rel),
                        n,
                        n * args.ppo_epochs,
                        n * per,
                    ]
                )

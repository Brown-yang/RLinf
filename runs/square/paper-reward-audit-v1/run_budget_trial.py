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

"""Run one planned PPO trial and evaluate it on the shared 12 simulator initial states."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", required=True, type=Path)
parser.add_argument("--comparison", required=True, choices=["calls", "updates"])
parser.add_argument(
    "--arm", required=True, choices=["terminal", "relation", "credit", "full"]
)
parser.add_argument("--seed", required=True, type=int)
parser.add_argument("--world", required=True, type=Path)
parser.add_argument("--relation", required=True, type=Path)
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--reward", required=True, type=Path)
parser.add_argument("--steps", required=True, type=int)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument(
    "--describe",
    action="store_true",
    help="Print the resolved commands without launching the models",
)
args = parser.parse_args()
with args.plan.open() as f:
    selection = [
        r
        for r in csv.DictReader(f)
        if (r["comparison"], r["arm"], int(r["seed"]))
        == (args.comparison, args.arm, args.seed)
    ]
if len(selection) != 1:
    parser.error("Expected exactly one matching budget row")
r = selection[0]
out = args.out.resolve()
epochs = int(r["rollouts"])
ppo_epochs, rem = divmod(int(r["optimizer_updates"]), epochs)
if rem or ppo_epochs < 1:
    parser.error("Plan contains a fractional number of updates per rollout")
train = [
    sys.executable,
    "-u",
    str(repo / "examples/embodiment/square_object_credit.py"),
    "rl",
    "--device",
    "cuda",
    "--policy",
    "/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
    "--stats",
    str(root / "norm_stats.json"),
    "--resume",
    str(args.checkpoint.resolve()),
    "--wan",
    "/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
    "--world",
    str(args.world.resolve()),
    "--reward",
    str(args.reward.resolve()),
    "--data",
    str(root / "sft-train/starts"),
    "--weight",
    r["weight"],
    "--steps",
    str(args.steps),
    "--seed",
    str(args.seed),
    "--start-seed",
    str(args.seed),
    "--repeats",
    r["repeats"],
    "--horizon",
    r["horizon"],
    "--epochs",
    str(epochs),
    "--ppo-epochs",
    str(ppo_epochs),
    "--metrics",
    str(out / "updates.jsonl"),
    "--output",
    str(out / "policy.pt"),
]
if int(r["use_relation"]):
    train += ["--relation", str(args.relation.resolve())]
evaluation = [
    sys.executable,
    "-u",
    str(root / "eval_sft.py"),
    "--checkpoint",
    str(out / "policy.pt"),
    "--stats",
    str(root / "norm_stats.json"),
    "--output",
    str(out / "eval.csv"),
]
if args.describe:
    print(json.dumps({"plan": r, "train": train, "eval": evaluation}, indent=2))
    sys.exit(0)
out.mkdir(parents=True, exist_ok=False)
base_deps = repo / "runs/square/deps"
env = os.environ.copy()
env.update(
    {
        "PYTHONPATH": os.pathsep.join(
            map(
                str,
                [
                    repo,
                    "/home/wy2025030152/WoVR_Plus_wm_training",
                    *[
                        base_deps / p
                        for p in (
                            "site",
                            "robosuite",
                            "robomimic",
                            "mimicgen",
                            "deps/task-zoo",
                            "task-zoo",
                        )
                    ],
                ],
            )
        ),
        "MUJOCO_GL": "egl",
        "OMP_NUM_THREADS": "4",
    }
)
meta = {
    "plan": r,
    "commands": [train, evaluation],
    "sha": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip(),
}


def save():
    (out / "run.json").write_text(json.dumps(meta, indent=2))


save()
for name, cmd in [("training", train), ("evaluation", evaluation)]:
    started = time.monotonic()
    with (out / f"{name}.log").open("w") as log:
        result = subprocess.run(
            cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    meta[name] = {
        "elapsed_seconds": time.monotonic() - started,
        "exit_code": result.returncode,
    }
    save()
    result.check_returncode()
    if name == "training":
        final = json.loads((out / "updates.jsonl").read_text().splitlines()[-1])
        if (final["wan_calls"], final["optimizer_updates"]) != (
            int(r["planned_wan_calls"]),
            int(r["optimizer_updates"]),
        ):
            raise ValueError(
                f"Measured updates or generation calls differ from plan: {final}"
            )

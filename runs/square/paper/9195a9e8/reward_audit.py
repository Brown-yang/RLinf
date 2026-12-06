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

"""Score recorded simulator states and policy rollouts with the frozen image scorer."""

import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from PIL import Image

from examples.embodiment.square_object_credit import (
    TerminalSuccess,
    actor_sample,
    float_frames,
    load_weights,
    make_actor,
    square_env,
    square_frame,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
path = old.parent / "square_d0.hdf5"
parser = argparse.ArgumentParser()
parser.add_argument("split", choices=["development", "reward_test"])
parser.add_argument("source", choices=["expert", "policy"])
parser.add_argument("--limit", type=int)
args = parser.parse_args()
ids = json.loads((root / "manifests/splits.json").read_text())[args.split]
if args.source == "policy":
    ids = ids[:8]
if args.limit:
    ids = ids[: args.limit]
tag = f"{args.split}-{args.source}" + ("-smoke" if args.limit else "")
out = root / "metrics" / tag
out.mkdir(exist_ok=True)
score = load_weights(TerminalSuccess(), old / "reward-aug.pt").cuda().eval()
if args.source == "policy":
    actor = make_actor(
        SimpleNamespace(
            policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
            stats=str(old / "norm_stats.json"),
            resume=str(old / "sft64-epoch4.pt"),
            device="cuda",
        )
    )
env = square_env(str(path))
with torch.inference_mode(), h5py.File(path) as h:
    for i, name in enumerate(ids):
        dest = out / (name + ".csv")
        if dest.exists():
            continue
        d = h["data"][name]
        rng = random.Random(54100 + i)
        np.random.seed(54100 + i)
        env.reset()
        env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
        sim = env.env.sim
        obj = sim.model.body_name2id("SquareNut_main")
        peg = sim.model.body_name2id("peg1")
        observations = []

        def sample(t):
            delta = sim.data.body_xpos[obj] - sim.data.body_xpos[peg]
            y = int(env.is_success()["task"])
            observations.append(
                (
                    t,
                    y,
                    int(not y and max(abs(delta[:2])) < 0.03),
                    square_frame(env).copy(),
                )
            )

        if args.source == "expert":
            for t, state in enumerate(d["states"]):
                env.reset_to({"states": state})
                sample(t)
            env.step(d["actions"][-1])
            sample(t + 1)
        else:
            t = 0
            sample(t)
            done = False
            while t < 400 and not done:
                acts, _ = actor_sample(
                    actor,
                    float_frames([observations[-1][3]], "cuda")[0],
                    rng.getrandbits(32),
                    False,
                )
                for a in acts.cpu().numpy():
                    _, _, done, _ = env.step(a)
                    t += 1
                    if done or t == 400:
                        break
                sample(t)
        with dest.with_suffix(".tmp").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                ["split", "source", "demo", "step", "label", "hard_negative", "score"]
            )
            worst = -1
            for j in range(0, len(observations), 32):
                chunk = observations[j : j + 32]
                probs = (
                    score(float_frames([x[3] for x in chunk], "cuda"))
                    .flatten()
                    .sigmoid()
                    .tolist()
                )
                for (t, y, hard, image), s in zip(chunk, probs, strict=True):
                    w.writerow([args.split, args.source, name, t, y, hard, s])
                    error = abs(y - s)
                    if error > worst:
                        worst = error
                        worst_image = image
            Image.fromarray(worst_image).save(out / (name + "-max-error.png"))
        dest.with_suffix(".tmp").replace(dest)
env.env.close()

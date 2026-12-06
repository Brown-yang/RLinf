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

"""Collect a prespecified random action per policy episode with exact physical boundaries."""

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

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
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int)
args = parser.parse_args()
ids = json.loads((root / "manifests/splits.json").read_text())["credit_test"][
    : args.limit
]
dst = root / "boundaries"
dst.mkdir(exist_ok=True)
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "sft64-epoch4.pt"),
        device="cuda",
    )
)
scorer = load_weights(TerminalSuccess(), old / "reward-aug.pt").cuda().eval()
path = old.parent / "square_d0.hdf5"
env = square_env(str(path))
with torch.inference_mode(), h5py.File(path) as data:
    for i, name in enumerate(ids):
        out = dst / (name + ".npz")
        if out.exists():
            continue
        seed = 449001 + i
        rng = random.Random(seed)
        k = random.Random(170091 + i).randrange(1, 50)
        np.random.seed(seed)
        d = data["data"][name]
        initial = d["states"][0]
        env.reset()
        env.reset_to({"model": d.attrs["model_file"], "states": initial})
        sim = env.env.sim
        nut = sim.model.body_name2id("SquareNut_main")
        peg = sim.model.body_name2id("peg1")
        cmds = []
        contexts = []
        states = []
        dist = []
        done = False
        for j in range(50):
            im = square_frame(env)
            dist.append(
                float(
                    np.linalg.norm(
                        (sim.data.body_xpos[nut] - sim.data.body_xpos[peg])[:2]
                    )
                )
            )
            if j == k:
                states.append(env.get_state()["states"].copy())
            act, info = actor_sample(
                actor, float_frames([im], "cuda")[0], rng.getrandbits(32), True
            )
            if j == k:
                critic = float(info["prev_values"].mean().item())
            for a in act.cpu().numpy():
                _, _, done, _ = env.step(a)
                cmds.append(a.copy())
                if j in (k - 1, k) and len(cmds) % 8 in (4, 5, 6, 7, 0):
                    contexts.append(square_frame(env).transpose(2, 0, 1).copy())
                if done:
                    break
            if j == k:
                states.append(env.get_state()["states"].copy())
            if done:
                break
        final = float_frames([square_frame(env)], "cuda")
        dist.append(
            float(
                np.linalg.norm((sim.data.body_xpos[nut] - sim.data.body_xpos[peg])[:2])
            )
        )
        if len(contexts) != 10 or len(states) != 2:
            raise ValueError(f"Incomplete scheduled pair: {name}/{k}")
        np.savez_compressed(
            dst / (name + ".tmp.npz"),
            xml=d.attrs["model_file"],
            initial=initial,
            actions=np.stack(cmds),
            states=np.stack(states),
            history=np.stack(contexts).reshape(2, 5, 3, 256, 256),
            distance=dist,
            before=8 * k,
            success=bool(env.is_success()["task"]),
            critic=critic,
            terminal_score=scorer(final).sigmoid().item(),
            episode_seed=seed,
        )
        (dst / (name + ".tmp.npz")).replace(out)
env.env.close()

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

"""Evaluate a checkpoint on immutable state hashes and emit atomic per-episode records."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    actor_sample,
    float_frames,
    make_actor,
    square_env,
    square_frame,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("run_id")
parser.add_argument("--limit", type=int)
args = parser.parse_args()
ids = [
    json.loads(line)
    for line in (root / "manifests/eval_starts.jsonl").read_text().splitlines()
][: args.limit]
out = root / "metrics/eval" / args.run_id
out.mkdir(parents=True, exist_ok=True)
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(args.checkpoint),
        device="cuda",
    )
)
dataset = old.parent / "square_d0.hdf5"
env = square_env(str(dataset))
with h5py.File(dataset) as f:
    for case in ids:
        name, seed = case["demo"], case["seed"]
        dest = out / (name + ".json")
        if dest.exists():
            continue
        rng = random.Random(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        d = f["data"][name]
        env.reset()
        state = d["states"][0]
        assert (
            hashlib.sha256(state.tobytes()).hexdigest() == case["initial_state_sha256"]
        )
        env.reset_to({"model": d.attrs["model_file"], "states": state})
        np.testing.assert_allclose(env.get_state()["states"], state, atol=1e-8, rtol=0)
        n = 0
        ever = False
        done = False
        while n < 400 and not done:
            a, _ = actor_sample(
                actor,
                float_frames([square_frame(env)], "cuda")[0],
                rng.getrandbits(32),
                False,
            )
            for cmd in a.cpu().numpy():
                _, _, done, _ = env.step(cmd)
                n += 1
                success = bool(env.is_success()["task"])
                ever |= success
                if n == 400 or done:
                    break
        record = dict(
            **case,
            run_id=args.run_id,
            checkpoint=str(args.checkpoint),
            steps=n,
            success=success,
            ever_success=ever,
            timeout=n == 400 and not success,
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(dest)
env.env.close()

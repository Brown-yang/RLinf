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

"""Evaluate each model on all eight rendered frames with one frozen landmark reader."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from controls import AbsoluteTransition
from readout import Reader
from wovrplus.pipelines.world_model import WorldModelPipeline

from examples.embodiment.square_object_credit import (
    History,
    RelationTransition,
    float_frames,
    load_weights,
    relations,
    wan_config,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
parser = argparse.ArgumentParser()
parser.add_argument("split", choices=["development", "reward_test"])
parser.add_argument("--limit", type=int)
args = parser.parse_args()
src = root / "data" / args.split / "windows"
names = sorted({p.stem.rsplit("_", 1)[0] for p in src.glob("*.npz")})[: args.limit]
dest = root / "metrics" / ("image-" + args.split)
dest.mkdir(exist_ok=True)
rawdir = root / "generated" / args.split
rawdir.mkdir(parents=True, exist_ok=True)
reader = load_weights(Reader(), root / "checkpoints/landmark-reader.pt").cuda().eval()
models = {}
for p in sorted((root / "checkpoints/controls").glob("*.pt")):
    if p.stem.startswith("check-"):
        continue
    cls = AbsoluteTransition if p.stem.startswith("absolute-") else RelationTransition
    models[p.stem] = load_weights(cls(), p).cuda().eval()
pipe = None
with torch.inference_mode():
    for demo in names:
        paths = sorted(src.glob(demo + "_*.npz"))
        stats = []
        for p in paths:
            with np.load(p) as z:
                xy = z["xy"]
            stats.append(
                (
                    np.linalg.norm(xy[-1] - xy[4], axis=1).mean(),
                    np.linalg.norm(xy[-1, 1] - xy[-1, 2]),
                )
            )
        remaining = set(range(len(paths)))
        for category in ["moving", "near", "static"]:
            k = min(
                remaining,
                key=lambda i: (
                    -stats[i][0]
                    if category == "moving"
                    else stats[i][1]
                    if category == "near"
                    else stats[i][0],
                    i,
                ),
            )
            remaining.remove(k)
            p = paths[k]
            with np.load(p) as z:
                images = torch.as_tensor(z["images"], device="cuda").float() / 255
                actions = torch.as_tensor(z["commands"], device="cuda")
                xy = torch.as_tensor(z["xy"], device="cuda")
            cache = rawdir / (p.stem + ".npz")
            if not cache.exists():
                if pipe is None:
                    cfg = wan_config(
                        SimpleNamespace(
                            wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
                            world=str(old / "wan64.safetensors"),
                            seed=11,
                        )
                    )
                    pipe = WorldModelPipeline.from_config(cfg).to("cuda").eval()
                seed = 78111 + int(demo.split("_")[-1]) * 10000 + k
                clip = pipe.generate(
                    History(images[:5], actions[:4]).sample(actions[4:]),
                    context_frames=5,
                    steps=4,
                    seed=seed,
                )
                raw = float_frames(clip[-8:], "cuda")
                np.savez_compressed(
                    cache.with_suffix(".tmp.npz"),
                    rgb=raw.mul(255).round().byte().cpu().numpy(),
                )
                cache.with_suffix(".tmp.npz").replace(cache)
            else:
                with np.load(cache) as z:
                    raw = torch.as_tensor(z["rgb"], device="cuda").float() / 255
            baseline = relations(reader.locate(images[4:5]))
            target = relations(xy[5:]) - relations(xy[4])
            for arm in ["recorded", "hold-last", "raw", *models]:
                file = dest / f"{p.stem}-{arm}.csv"
                if file.exists():
                    continue
                if arm == "recorded":
                    pred = images[5:]
                elif arm == "hold-last":
                    pred = images[4:5].expand_as(raw)
                elif arm == "raw":
                    pred = raw
                else:
                    model = models[arm]
                    desired = model.predict(
                        model.locate(images[:5])[None], actions[None, 4:]
                    )[0]
                    pred = model.correct(raw, desired)
                errors = (
                    (relations(reader.locate(pred)) - baseline - target)
                    .abs()
                    .reshape(8, 2, 2)
                    .mean(-1)
                )
                pixel = (pred - images[5:]).abs().mean((1, 2, 3))
                tmp = file.with_suffix(".tmp")
                with tmp.open("w") as f:
                    w = csv.writer(f, lineterminator="\n")
                    w.writerow(
                        [
                            "demo",
                            "window",
                            "stratum",
                            "method",
                            "step",
                            "hand_mae",
                            "peg_mae",
                            "pixel_mae",
                        ]
                    )
                    for j, v in enumerate(errors.tolist()):
                        w.writerow(
                            [demo, p.stem, category, arm, j + 1, *v, pixel[j].item()]
                        )
                tmp.replace(file)

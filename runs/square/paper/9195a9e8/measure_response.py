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

"""Read paired endpoint responses with the common frozen policy and policy noise."""

import argparse
import csv
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from controls import AbsoluteTransition
from readout import Reader

from examples.embodiment.square_object_credit import (
    RelationTransition,
    actor_sample,
    load_weights,
    make_actor,
    relations,
    response_loss,
)

root = Path(__file__).resolve().parent
old = root.parent.parent / "paper-reward-audit-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "reward_test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument(
        "--calibrated-only",
        action="store_true",
        help="Compare raw Wan with geometry and response calibrated checkpoints.",
    )
    args = parser.parse_args()
    with (root / "logs" / f"measure-response-{args.split}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        measure(args)


def measure(args):

    actor = make_actor(
        SimpleNamespace(
            policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
            stats=str(old / "norm_stats.json"),
            resume=str(old / "sft64-epoch4.pt"),
            device="cuda",
        )
    ).requires_grad_(False)
    reader = (
        load_weights(Reader(), root / "checkpoints/landmark-reader.pt").cuda().eval()
    )
    models = {"raw": None}
    if not args.raw_only:
        for p in sorted((root / "checkpoints/controls").glob("*.pt")):
            if p.stem.startswith("check-") or (
                args.calibrated_only
                and not p.stem.startswith(("scratch-geometry-", "scratch-response-"))
            ):
                continue
            cls = (
                AbsoluteTransition
                if p.stem.startswith("absolute-")
                else RelationTransition
            )
            models[p.stem] = load_weights(cls(), p).cuda().eval()
    output = root / "metrics" / ("response-" + args.split)
    output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for p in sorted((root / "cache" / args.split).glob("*.npz"))[: args.limit]:
            if all((output / f"{p.stem}-{arm}.csv").is_file() for arm in models):
                continue
            name, offset = p.stem.rsplit("_", 1)
            seed = 851000 + int(name.split("_")[-1]) * 500 + int(offset)
            with np.load(p) as z:
                d = {k: torch.from_numpy(z[k]).cuda().float() for k in z}
            with (root / "pairs" / args.split / p.with_suffix(".csv").name).open() as f:
                amplitude = next(csv.DictReader(f))["amplitude"]

            def respond(frames):
                return torch.stack(
                    [
                        actor_sample(actor, img, seed, False)[0][:, :3].mean(0)
                        for img in frames
                    ]
                )

            real = respond(d["recorded"] / 255)
            target = real[1] - real[0]
            for arm, model in models.items():
                dest = output / f"{p.stem}-{arm}.csv"
                if dest.exists():
                    continue
                frame = d["base"] / 255
                if model is not None:
                    xy = model.locate(d["history"].flatten(0, 1) / 255).reshape(
                        2, 5, 3, 2
                    )
                    frame = model.correct(frame, model.predict(xy, d["actions"])[:, -1])
                acts = respond(frame)
                delta = acts[1] - acts[0]
                geom = (
                    (relations(reader.locate(frame)) - relations(d["next_xy"]))
                    .abs()
                    .reshape(2, 2, 2)
                    .mean((0, 2))
                )
                with dest.with_suffix(".tmp").open("w") as f:
                    w = csv.writer(f, lineterminator="\n")
                    w.writerow(
                        [
                            "demo",
                            "pair",
                            "amplitude",
                            "method",
                            "policy_seed",
                            "smooth_l1",
                            "ref_norm",
                            "pred_norm",
                            "dot",
                            "magnitude_error",
                            "hand_mae",
                            "peg_mae",
                            "ref_x",
                            "ref_y",
                            "ref_z",
                            "pred_x",
                            "pred_y",
                            "pred_z",
                        ]
                    )
                    w.writerow(
                        [
                            name,
                            p.stem,
                            amplitude,
                            arm,
                            seed,
                            response_loss(acts[None], real[None]).item(),
                            target.norm().item(),
                            delta.norm().item(),
                            (target @ delta).item(),
                            abs(target.norm() - delta.norm()).item(),
                            *geom.tolist(),
                            *target.tolist(),
                            *delta.tolist(),
                        ]
                    )
                dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()

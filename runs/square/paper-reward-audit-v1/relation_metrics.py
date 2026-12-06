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

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    HISTORY,
    RelationTransition,
    load_weights,
    relations,
)

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument(
    "--windows", type=Path, default=base.parent / "baseline-preflight/heldout/windows"
)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
if args.source == "subset":
    names = json.loads((base / "split.json").read_text())["train"][:4]
    out = base / "low-windows"
    out.mkdir(exist_ok=True)
    for name in names:
        for p in (base / "sft-train/windows").glob(name + "_*.npz"):
            link = out / p.name
            if not link.exists():
                link.symlink_to(p)
else:
    ckpt = Path(args.source)
    model = load_weights(RelationTransition(), ckpt).cuda().eval()
    with (
        torch.inference_mode(),
        (args.output or ckpt.with_suffix(".csv")).open("w") as out,
    ):
        w = csv.writer(out)
        w.writerow(["window", "step", "part_hand_mae", "part_peg_mae"])
        for p in sorted(args.windows.glob("*.npz")):
            with np.load(p) as z:
                xy = torch.tensor(z["xy"], device="cuda")
                imgs = torch.tensor(z["images"][:HISTORY], device="cuda").float() / 255
                a = torch.tensor(z["commands"][HISTORY - 1 :], device="cuda")
            pts = model.locate(imgs)
            pred = model.predict(pts[None], a[None])[0] - relations(pts[-1])
            target = relations(xy[HISTORY:]) - relations(xy[HISTORY - 1])
            err = (pred - target).abs().reshape(-1, 2, 2).mean(-1).cpu().numpy()
            for step, (hand, peg) in enumerate(err, 1):
                w.writerow([p.stem, step, hand, peg])

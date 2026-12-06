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

"""Load a Square checkpoint and export one action block for a recorded camera image."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from examples.embodiment.square_object_credit import actor_sample, make_actor

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", required=True, type=Path)
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--stats", default=base / "norm_stats.json", type=Path)
parser.add_argument(
    "--model", default="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT"
)
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
with Image.open(args.image) as img:
    rgb = np.asarray(img.convert("RGB")).copy()
actor = make_actor(
    SimpleNamespace(
        policy=args.model, stats=str(args.stats), resume=args.checkpoint, device="cuda"
    )
)
with torch.inference_mode():
    block, _ = actor_sample(
        actor,
        torch.as_tensor(rgb, device="cuda").permute(2, 0, 1).float() / 255,
        args.seed,
        False,
    )
    if block.shape != (8, 7) or not torch.isfinite(block).all():
        raise ValueError("Expected eight finite seven-channel actions")
with args.output.open("x") as out:
    json.dump(
        {
            "checkpoint": str(args.checkpoint.resolve()),
            "stats": str(args.stats.resolve()),
            "camera": str(args.image.resolve()),
            "image_shape": list(rgb.shape),
            "seed": args.seed,
            "actions": block.tolist(),
        },
        out,
        indent=2,
    )

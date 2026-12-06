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

"""Export a development window, overlay projected landmarks and repeat its Wan transfer."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw
from wovrplus.pipelines.world_model import WorldModelPipeline

from examples.embodiment.square_object_credit import (
    History,
    WanTransition,
    export_windows,
    wan_config,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
name = json.loads((root / "manifests/splits.json").read_text())["development"][0]
path = root / "window.hdf5"
with h5py.File(old.parent / "square_d0.hdf5") as h, h5py.File(path, "x") as target:
    data = target.create_group("data")
    data.attrs.update(h["data"].attrs)
    original = h["data"][name]
    d = data.create_group(name)
    d.attrs.update(original.attrs)
    for k in ["states", "actions"]:
        d[k] = original[k][:13]
    d.attrs["num_samples"] = 13
export_windows(
    SimpleNamespace(
        data=str(path),
        output=root / "sample",
        split=None,
        gripper_site="gripper0_grip_site",
        part_body="SquareNut_main",
        target_body="peg1",
    )
)
(file,) = (root / "sample/windows").glob("*.npz")
with np.load(file) as z:
    source = z["images"]
    xy = z["xy"]
    actions = torch.from_numpy(z["commands"]).cuda()
im = Image.fromarray(source[4].transpose(1, 2, 0))
draw = ImageDraw.Draw(im)
for role, point, col in zip(["hand", "nut", "peg"], xy[4], ["cyan", "yellow", "red"]):
    x, y = (point + 1) * 127.5
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=col, width=2)
    draw.text((x + 4, y), role, fill=col)
im.save(root / "figures/projections.png")
cfg = wan_config(
    SimpleNamespace(
        wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
        world=str(old / "wan64.safetensors"),
        seed=11,
    )
)
world = WanTransition(WorldModelPipeline.from_config(cfg).to("cuda").eval(), None, 4)
with torch.inference_mode():
    hist = History(torch.tensor(source[:5], device="cuda").float() / 255, actions[:4])
    one = world.step(hist, actions[4:], 12).images
    two = world.step(hist, actions[4:], 12).images
    err = (one - two).abs().max().item()
    Image.fromarray((one[-1].permute(1, 2, 0) * 255).byte().cpu().numpy()).save(
        root / "figures/wan-end.png"
    )
    assert err == 0, err
(root / "metrics/window.json").write_text(
    json.dumps(
        {
            "demo": name,
            "seed": 12,
            "max_repeat_error": err,
            "first_command": actions[4].tolist(),
        }
    )
)

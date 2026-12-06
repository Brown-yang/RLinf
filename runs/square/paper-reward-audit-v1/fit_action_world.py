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

"""Adapt the Wan action projection on simulated interventions with FP32 optimizer weights."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from wovrplus.training.module import WorldModelTrainingModule

from examples.embodiment.square_object_credit import History, wan_config

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
torch.manual_seed(103)
cfg = wan_config(
    SimpleNamespace(
        wan="/home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B",
        world=str(root / "wan64.safetensors"),
        seed=103,
    )
)
cfg["training"]["trainable"] = ["action"]
model = WorldModelTrainingModule(cfg).to("cuda").train()
params = [p for p in model.parameters() if p.requires_grad]
masters = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
opt = torch.optim.AdamW(masters, lr=1e-4)
files = sorted((root / "training-action-windows").glob("*.npz"))
if not files:
    raise ValueError("Expected training action windows")
for epoch in range(1 if args.smoke else 2):
    losses = []
    order = torch.randperm(len(files)).tolist()
    if args.smoke:
        order = order[:1]
    for index in order:
        with np.load(files[index]) as z:
            rgb = z["images"]
            cmd = torch.tensor(z["commands"], device="cuda")
        h = History(torch.tensor(rgb[:5], device="cuda").float() / 255, cmd[:4])
        sample = h.sample(cmd[4:])
        sample["video"][5:] = [Image.fromarray(x.transpose(1, 2, 0)) for x in rgb[5:]]
        model.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        loss = model(sample)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss for {files[index]}")
        loss.backward()
        for master, p in zip(masters, params, strict=True):
            master.grad = p.grad.detach().float()
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        with torch.no_grad():
            for p, master in zip(params, masters, strict=True):
                p.copy_(master)
        losses.append(loss.item())
    print(
        f"epoch={epoch + 1} windows={len(losses)} mean_loss={np.mean(losses):.6f}",
        flush=True,
    )
if not args.smoke:
    state = model.export_trainable_state_dict(model.state_dict())
    temp = root / "wan-action.partial.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in state.items()}, str(temp))
    temp.replace(root / "wan-action.safetensors")

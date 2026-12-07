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

"""Compare frozen SFT commands against expert blocks at saved development states."""

import csv
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch
from diagnose_timeout import old, out, root

from examples.embodiment.square_object_credit import (
    PROMPT,
    actor_sample,
    float_frames,
    make_actor,
    square_env,
    square_frame,
)

path = old.parent / "square_d0.hdf5"
env = square_env(str(path))
actor = make_actor(
    SimpleNamespace(
        policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
        stats=str(old / "norm_stats.json"),
        resume=str(old / "sft64-epoch4.pt"),
        device="cuda",
    )
)
with h5py.File(path) as h, (out / "teacher_forced.csv").open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "demo",
            "t",
            "n",
            "xyz_mae",
            "rotation_mae",
            "grip_sign_agree",
            "expert_close_fraction",
            "policy_close_fraction",
            "cosine_mean_translation",
            "grip_roundtrip_max",
            "action_roundtrip_max",
            "hdf_camera_mae",
            "flipped_hdf_camera_mae",
            "direct_vs_repacked_main_max",
        ]
    )
    for i, r in enumerate(
        csv.DictReader((root / "metrics/development-replay.csv").open())
    ):
        if r["method"] != "expert":
            continue
        name = r["demo"]
        d = h["data"][name]
        env.reset_to({"model": d.attrs["model_file"], "states": d["states"][0]})
        for t in range(0, len(d["states"]) - actor.action_horizon + 1, 8):
            env.reset_to({"states": d["states"][t]})
            image = square_frame(env)
            rgb = torch.as_tensor(image.copy())[None]
            expert = torch.from_numpy(
                d["actions"][t : t + actor.action_horizon]
            ).float()[None]
            batch = actor.input_transform(
                {
                    "observation/image": rgb,
                    "observation/wrist_image": torch.zeros_like(rgb),
                    "observation/state": torch.zeros(1, 8),
                    "prompt": [PROMPT],
                    "actions": expert,
                }
            )
            transformed = actor.env_obs_to_observation(
                {
                    "main_images": rgb,
                    "wrist_images": torch.zeros_like(rgb),
                    "states": torch.zeros(1, 8),
                    "task_descriptions": [PROMPT],
                }
            )
            training_obs = actor._observation_to_device(batch)
            camera_error = max(
                (training_obs.images[k].cpu().float() - v.cpu().float())
                .abs()
                .max()
                .item()
                for k, v in transformed.images.items()
            )
            act, _ = actor_sample(
                actor, float_frames([image], "cuda")[0], 84000 + i * 500 + t, False
            )
            predicted = act.cpu().numpy()
            truth = expert.numpy()[0, :8]
            error = np.abs(predicted - truth)
            a = predicted[:, :3].mean(0)
            b = truth[:, :3].mean(0)
            back = (
                actor.output_transform(
                    {"state": batch["state"], "actions": batch["actions"]}
                )["actions"]
                .cpu()
                .numpy()[0]
            )
            rt = np.abs(back - truth)
            native = d["obs/agentview_image"][t].astype(float)
            down = cv2.resize(
                image, (native.shape[1], native.shape[0]), interpolation=cv2.INTER_AREA
            ).astype(float)
            w.writerow(
                [
                    name,
                    t,
                    len(error),
                    error[:, :3].mean(),
                    error[:, 3:6].mean(),
                    (np.sign(truth[:, 6]) == np.sign(predicted[:, 6])).mean(),
                    (truth[:, 6] > 0).mean(),
                    (predicted[:, 6] > 0).mean(),
                    np.dot(a, b) / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b)),
                    rt[:, 6].max(),
                    rt.max(),
                    np.abs(native - down).mean(),
                    np.abs(native[::-1] - down).mean(),
                    camera_error,
                ]
            )
        f.flush()
env.env.close()

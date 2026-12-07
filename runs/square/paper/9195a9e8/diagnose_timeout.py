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

"""Instrument paired development replays and compare against the original videos."""

import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch

from examples.embodiment.square_object_credit import (
    PROMPT,
    actor_sample,
    float_frames,
    make_actor,
    square_env,
    square_frame,
    uint8_frames,
)

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
out = root / "timeout-diagnosis"


def position(env):
    base = env.env
    sim = base.sim
    nut = next(n for n in base.nuts if n.name == "SquareNut")

    def point(name):
        return sim.data.site_xpos[sim.model.site_name2id(name)].copy()

    grip = point("gripper0_grip_site")
    handle = point(nut.important_sites["handle"])
    obj = sim.data.body_xpos[base.obj_body_id[nut.name]].copy()
    peg = sim.data.body_xpos[base.peg1_body_id]
    return dict(
        zip(
            ("gx", "gy", "gz", "hx", "hy", "hz", "ox", "oy", "oz"),
            [*grip, *handle, *obj],
        )
    ) | {
        "handle_dist": np.linalg.norm(grip - handle),
        "peg_xy": np.linalg.norm(obj[:2] - peg[:2]),
        "grasp": int(base._check_grasp(base.robots[0].gripper, nut.contact_geoms)),
        "on_peg": int(base.on_peg(obj, 0)),
        "success": int(env.is_success()["task"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    h = h5py.File(old.parent / "square_d0.hdf5")
    env = square_env(str(old.parent / "square_d0.hdf5"))
    actor = make_actor(
        SimpleNamespace(
            policy="/home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT",
            stats=str(old / "norm_stats.json"),
            resume=str(old / "sft64-epoch4.pt"),
            device="cuda",
        )
    )
    names = json.loads((root / "manifests/splits.json").read_text())["development"][
        : args.limit
    ]
    for i, name in enumerate(names):
        dst = out / (name + ".csv")
        if dst.exists():
            continue
        d = h["data"][name]
        rows = []
        for arm in ("stored", "expert", "sft"):
            rng = random.Random(54100 + i)
            np.random.seed(54100 + i)
            env.reset()
            start = {"model": d.attrs["model_file"], "states": d["states"][0]}
            env.reset_to(start)
            initerr = np.abs(env.get_state()["states"] - start["states"]).max()
            frame = square_frame(env)
            with np.load(root / "data/development/starts" / (name + ".npz")) as z:
                pixelerr = np.abs(
                    frame.astype(float) - z["images"][0].transpose(1, 2, 0)
                ).mean()
            if arm == "sft":
                rgb = uint8_frames(float_frames([frame], "cuda"))
                actions = torch.from_numpy(
                    d["actions"][: actor.action_horizon]
                ).float()[None]
                batch = actor.input_transform(
                    {
                        "observation/image": rgb,
                        "observation/wrist_image": torch.zeros_like(rgb),
                        "observation/state": torch.zeros(1, 8),
                        "prompt": [PROMPT],
                        "actions": actions,
                    }
                )
                decoded = actor.output_transform(
                    {"state": batch["state"], "actions": batch["actions"]}
                )["actions"]
                rt = (decoded.cpu() - actions[:, : len(decoded[0])]).abs()
                (out / (name + "-interface.json")).write_text(
                    json.dumps(
                        {
                            "initial_state_max_error": float(initerr),
                            "camera_export_mae": float(pixelerr),
                            "rgb_roundtrip_max": int(
                                np.abs(rgb.numpy()[0].astype(int) - frame).max()
                            ),
                            "action_roundtrip_max": rt.amax((0, 1)).tolist(),
                            "model_horizon": actor.action_horizon,
                            "executed_chunk": 8,
                        }
                    )
                    + "\n"
                )
            cap = (
                cv2.VideoCapture(str(root / "video" / f"{name}-{arm}.mp4"))
                if arm != "stored"
                else None
            )
            for t in range((400 if arm == "sft" else len(d["actions"])) + 1):
                if arm == "stored":
                    if t == len(d["states"]):
                        break
                    env.reset_to({"states": d["states"][t]})
                row = dict(demo=name, method=arm, t=t, **position(env))
                row.update(
                    state_max_dev=float(
                        np.abs(env.get_state()["states"] - d["states"][t]).max()
                    )
                    if t < len(d["states"])
                    else "",
                    video_mae="",
                    chunk_offset="",
                    **{f"u{j}": "" for j in range(7)},
                )
                if cap is not None and t and t % 2 == 0:
                    ok, video = cap.read()
                    if ok and t % 8 == 0:
                        row["video_mae"] = np.abs(
                            cv2.cvtColor(video, cv2.COLOR_BGR2RGB).astype(float)
                            - square_frame(env)
                        ).mean()
                rows.append(row)
                if t == (400 if arm == "sft" else len(d["actions"])):
                    break
                if arm == "sft":
                    if t % 8 == 0:
                        cmds = (
                            actor_sample(
                                actor,
                                float_frames([square_frame(env)], "cuda")[0],
                                rng.getrandbits(32),
                                False,
                            )[0]
                            .cpu()
                            .numpy()
                        )
                        assert cmds.shape == (8, 7)
                    cmd = cmds[t % 8]
                else:
                    cmd = d["actions"][t]
                row.update({f"u{j}": float(a) for j, a in enumerate(cmd)})
                row["chunk_offset"] = t % 8
                if arm != "stored":
                    env.step(cmd)
            if cap is not None:
                cap.release()
        with dst.with_suffix(".tmp").open("w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        dst.with_suffix(".tmp").replace(dst)
    env.env.close()
    h.close()


if __name__ == "__main__":
    main()

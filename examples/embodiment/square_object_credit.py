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

"""Object-centric action credit for MimicGen Square_D0.

Single-process research example on RLinf (28dea4ba). Requires the native
RLinf OpenPI environment and WoVR_Plus_wm_training (7f564555) on PYTHONPATH.
For simulation use the robomimic and robosuite revisions in WMPO install.sh.
The relation module is adapted from Brown-yang/WMPO, reproduce-mimicgen branch.

Quick start from the RLinf repository root (bash):
    S=examples/embodiment/square_object_credit.py
    python "$S" smoke
    export PYTHONPATH="$PWD:/path/to/WoVR_Plus_wm_training:${PYTHONPATH:-}"
    python "$S" export --data square_d0.hdf5 --split train --output train
    python "$S" stats --data train/windows --output norm_stats.json
    P=(--policy /models/pi05 --stats "$PWD/norm_stats.json" --device cuda)
    W=(--wan /models/Wan2.2-TI2V-5B --device cuda)
    python "$S" sft "${P[@]}" --data train/windows --output square_pi.pt
    python "$S" wan "${W[@]}" --data train/windows --output square_wan.safetensors
    python "$S" reward --device cuda --data train/windows --output reward.pt
    python "$S" web --data tracked_web --output web.pt
    python "$S" robot --relation web.pt --data train/windows --output relation.pt
    python "$S" cache-pairs "${W[@]}" --world square_wan.safetensors --data pairs --output cache
    python "$S" calibrate "${P[@]}" --resume square_pi.pt --data cache --relation relation.pt --output calibrated.pt
    R=("${P[@]}" "${W[@]}" --resume square_pi.pt --world square_wan.safetensors --reward reward.pt --data train/starts)
    python "$S" rl "${R[@]}" --weight 0 --output terminal.pt
    python "$S" rl "${R[@]}" --relation calibrated.pt --weight 0.5 --output credit.pt
    python "$S" eval "${P[@]}" --resume credit.pt --data square_d0.hdf5 --epochs 50

Provide a native RLinf-compatible pi0.5 checkpoint with its tokenizer assets.
Commands use short development defaults; pass --epochs, --horizon (chunks),
--repeats and --steps explicitly for experiments. Use the same time limit and
seeds across evaluation arms. The task-specific action and state statistics
must be reused for SFT, calibration, RL and evaluation. Only the fixed external
camera carries information: the wrist image and proprioceptive state are zero
in all phases. Supply an explicit HDF5 split or separate by demonstration
before exporting. Do not fit the terminal classifier on the test split.

Data contracts (one NPZ per window, ordered gripper/part/target, normalized
image x right and y down). Camera RGB is uint8 CHW. The export command derives
2-D tracks from MuJoCo body/site origins and camera calibration, including
occluded centers; verify their projection on your camera before experiments.
For real data provide matched tracks from annotation or an external tracker.
    tracked_web: xy [H+1,3,2]; hand can stand in for gripper. No actions.
    train/windows: images [13,3,S,S], xy [13,3,2], commands [12,7],
        success [13] from the simulator. Include positive and negative labels.
        Command i carries frame i to i+1. S must be divisible by 32.
    train/starts: images [1,3,S,S], sampled initial frames only.
    pairs: history [2,5,3,S,S], past_commands [2,4,7], actions [2,8,7],
        recorded [2,3,S,S], next_xy [2,3,2]. Supply two measured trials with
        opposite small offsets for the same relation, in negative/positive
        order. Record each actual 8-command chunk and its observed endpoint.
        cache-pairs generates the matching raw Wan endpoint for each trial.
        No final test trials or self-generated targets in training pairs.

In imagination the relation network warps decoded frames before the next
decision. Finite differences of the frozen policy's response mismatch provide
a gradient in the four predicted relation coordinates. The raw Wan weights are
fixed in calibration. Branches use the current policy and the remaining time
budget. Their terminal classifier scores are averaged, then adjacent boundary
values are differenced. This is model-based progress under the current policy,
with sampling and reward-model error. --weight 0 bypasses branching. The
return-only and credit variants share PPO replay, reward model and horizon.
Also run --relation calibrated.pt --weight 0 and --weight 0.5 without
--relation to isolate the transition from credit. Evaluate each saved policy
in MimicGen; the imagined score is a learned proxy, not simulator success.
"""

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

PROMPT = "Insert the square into the stick"
HISTORY, CHUNK = 5, 8


def coordinates(height, width, like):
    y = torch.linspace(-1, 1, height, device=like.device, dtype=like.dtype)
    x = torch.linspace(-1, 1, width, device=like.device, dtype=like.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def relations(xy):
    """Ordered roles: manipulator (hand or gripper), workpiece, target."""
    hand, part, target = xy.unbind(-2)
    return torch.cat((part - hand, part - target), -1)


class RelationTransition(nn.Module):
    def __init__(self, action_dim=7, hidden=64):
        super().__init__()
        self.detector = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 3, 1),
        )
        self.history = nn.GRU(4, hidden, batch_first=True)
        self.commands = nn.GRU(action_dim, hidden, batch_first=True)
        self.delta = nn.Linear(hidden, 4)

    def locate(self, images):
        maps = self.detector(images)
        weights = maps.flatten(2).softmax(dim=-1)
        grid = coordinates(*maps.shape[-2:], maps).reshape(-1, 2)
        return weights @ grid

    def predict(self, xy, actions=None):
        rel = relations(xy)
        _, state = self.history(rel)
        if actions is None:
            # Shared motion readout; Web clips supply no robot commands.
            return rel[:, -1:] + self.delta(state.transpose(0, 1))
        features, _ = self.commands(actions, state)
        return rel[:, -1:] + self.delta(features).cumsum(dim=1)

    def correct(self, images, wanted):
        """Condition the decoded Wan frames with a local displacement field."""
        points = self.locate(images)
        hand, part, target = points.unbind(1)
        desired_part = target + wanted[:, 2:]
        desired_hand = desired_part - wanted[:, :2]
        dest = torch.stack((desired_hand, desired_part), dim=1)
        shift = dest - torch.stack((hand, part), dim=1)
        grid = coordinates(*images.shape[-2:], images)
        distance = (grid[None, None] - dest[:, :, None, None]).square().sum(-1)
        weights = (-distance / (2 * 0.18**2)).exp()
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
        field = torch.einsum("bkhw,bkd->bhwd", weights, shift)
        return F.grid_sample(
            images, grid[None] - field, padding_mode="border", align_corners=True
        )


def web_motion_loss(model, window):
    """Forecast role motion and relative motion between two annotated landmarks."""
    xy = window["xy"][None]
    loss = F.smooth_l1_loss(model.predict(xy[:, :-1])[:, 0], relations(xy[:, -1]))
    if "landmark_xy" not in window:
        return loss
    landmarks = window["landmark_xy"]
    if landmarks.shape != (HISTORY + 1, 2, 3, 2):
        raise ValueError("Expected landmark_xy[6,2,3,2]")
    tracks = landmarks.transpose(0, 1)
    pred = model.predict(tracks[:, :-1])[:, 0]
    actual = relations(tracks[:, -1])
    endpoints = F.smooth_l1_loss(pred, actual)
    span = F.smooth_l1_loss(pred[1] - pred[0], actual[1] - actual[0])
    return (loss + endpoints + span) / 3


def response_loss(imagined, recorded):
    """Axis 1 is the paired perturbation, ordered negative then positive."""
    if imagined.shape != recorded.shape or imagined.ndim < 3 or imagined.shape[1] != 2:
        raise ValueError("Expected paired responses of shape [batch, 2, ...]")
    return F.smooth_l1_loss(
        imagined[:, 1] - imagined[:, 0], (recorded[:, 1] - recorded[:, 0]).detach()
    )


def uint8_frames(images):
    return images.detach().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu()


def float_frames(images, device):
    array = np.stack([np.asarray(image, dtype=np.uint8) for image in images])
    return torch.from_numpy(array).permute(0, 3, 1, 2).to(device).float() / 255


@dataclass(frozen=True)
class History:
    images: torch.Tensor  # [5,3,H,W] in [0,1]
    commands: torch.Tensor  # [4,7], each command leads to the following frame

    @classmethod
    def start(cls, frame):
        return cls(frame.expand(HISTORY, -1, -1, -1), frame.new_zeros(HISTORY - 1, 7))

    def sample(self, actions):
        if actions.shape != (CHUNK, 7):
            raise ValueError("Expected one chunk of eight seven-dimensional commands")
        frames = [Image.fromarray(row.numpy()) for row in uint8_frames(self.images)]
        if any(n % 32 for n in frames[0].size):
            raise ValueError("Wan needs camera dimensions divisible by 32")
        # One arriving command per frame. The oldest frame has no predecessor here.
        commands = torch.cat((actions.new_zeros(1, 7), self.commands, actions))
        video = frames + [Image.new("RGB", frames[0].size) for _ in range(CHUNK)]
        return {"video": video, "action": commands, "prompt": PROMPT}


class TerminalSuccess(nn.Sequential):
    """Fit to simulator success flags or recorded end-state inspections."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 24, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(24, 48, 5, 2, 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 16, 1),
        )


class WanTransition:
    def __init__(self, pipe, relation, steps):
        self.pipe, self.relation, self.steps = pipe, relation, steps
        self.generation_calls = 0

    @torch.no_grad()
    def step(self, history, actions, seed):
        clip = self.pipe.generate(
            history.sample(actions), context_frames=HISTORY, steps=self.steps, seed=seed
        )
        self.generation_calls += 1
        if len(clip) != HISTORY + CHUNK:
            raise ValueError("Unexpected Wan decoded clip length")
        frames = float_frames(clip[-CHUNK:], actions.device)
        if self.relation is not None:
            points = self.relation.locate(history.images)
            wanted = self.relation.predict(points[None], actions[None])[0]
            frames = self.relation.correct(frames, wanted)
        return History(frames[-HISTORY:], actions[-(HISTORY - 1) :])


def make_actor(args):
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi import get_model

    cfg = OmegaConf.load(Path(__file__).parent / "config/model/pi0_5.yaml")
    cfg.model_path = args.policy
    if args.stats:
        cfg.openpi_data = {"norm_stats_path": args.stats}
    cfg.num_action_chunks = CHUNK
    cfg.add_value_head = True
    cfg.openpi.torch_compile = False
    actor = get_model(cfg, torch_dtype=torch.bfloat16).to(args.device).eval()
    if args.resume:
        actor.load_state_dict(
            torch.load(args.resume, map_location="cpu", weights_only=True)
        )
    return actor


def actor_sample(actor, image, seed, training):
    # Same camera contract during SFT, simulation, calibration and imagination.
    rgb = uint8_frames(image[None])
    obs = {
        "main_images": rgb,
        "wrist_images": torch.zeros_like(rgb),
        "states": torch.zeros(1, 8),
        "task_descriptions": [PROMPT],
    }
    rng = torch.Generator(device=image.device).manual_seed(seed)
    actions, info = actor.predict_action_batch(
        obs, mode="train" if training else "eval", compute_values=training, rng=rng
    )
    return torch.as_tensor(actions, device=image.device).reshape(-1, 7)[:CHUNK].clamp(
        -1, 1
    ), info


def wan_config(args):
    return {
        "model": {
            "family": "vector",
            "dtype": "bfloat16",
            "model_dir": args.wan,
            "action_dim": 7,
            "use_text": False,
            "action_mode": "adaln",
            "checkpoint": args.world,
        },
        "training": {
            "trainable": ["dit"],
            "gradient_checkpointing": True,
            "gradient_checkpointing_offload": False,
            "low_noise_offset": 50,
            "seed": args.seed,
        },
        "data": {"context_frames": HISTORY, "horizon_frames": CHUNK},
    }


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def train_offline(args, files):
    from itertools import chain

    actor = None
    if args.stage == "wan":
        from wovrplus.training.module import WorldModelTrainingModule

        model = WorldModelTrainingModule(wan_config(args)).to(args.device).train()
    elif args.stage == "reward":
        model = TerminalSuccess().to(args.device)
    else:
        model = RelationTransition().to(args.device)
        if args.relation:
            load_weights(model, args.relation)
        if args.stage == "calibrate":
            actor = make_actor(args).requires_grad_(False)
    # Calibration estimates a black-box gradient in the four relative coordinates.
    # Keep the local warp geometry fixed during that stage.
    params = (
        chain(
            model.history.parameters(),
            model.commands.parameters(),
            model.delta.parameters(),
        )
        if actor is not None
        else (p for p in model.parameters() if p.requires_grad)
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.0
        for index in torch.randperm(len(files)).tolist():
            with np.load(files[index], allow_pickle=False) as window:
                d = {
                    key: torch.from_numpy(window[key]).to(args.device).float()
                    for key in window.files
                }
            if args.stage == "wan":
                rgb, action = d["images"] / 255, d["commands"]
                if len(rgb) != HISTORY + CHUNK or action.shape != (len(rgb) - 1, 7):
                    raise ValueError(
                        "Wan window requires 13 frames and 12 intervening commands"
                    )
                sample = History(rgb[:HISTORY], action[: HISTORY - 1]).sample(
                    action[HISTORY - 1 :]
                )
                sample["video"][HISTORY:] = [
                    Image.fromarray(x.numpy()) for x in uint8_frames(rgb[HISTORY:])
                ]
                loss = model(sample)
            elif args.stage == "reward":
                logits = model(d["images"] / 255).flatten()
                loss = F.binary_cross_entropy_with_logits(
                    logits, d["success"].reshape_as(logits)
                )
            elif args.stage == "web":
                loss = web_motion_loss(model, d)
            elif args.stage == "robot":
                xy, rgb, action = d["xy"], d["images"] / 255, d["commands"]
                if xy.shape != (HISTORY + CHUNK, 3, 2) or action.shape != (
                    HISTORY + CHUNK - 1,
                    7,
                ):
                    raise ValueError(
                        "Robot window requires 13 object observations and 12 commands"
                    )
                detected = model.locate(rgb)
                pred = model.predict(
                    detected[None, :HISTORY], action[None, HISTORY - 1 :]
                )[0]
                loss = F.smooth_l1_loss(detected, xy) + F.smooth_l1_loss(
                    pred, relations(xy[HISTORY:])
                )
            else:
                seed = args.seed + index

                def response(frames, seed=seed):
                    return torch.stack(
                        [
                            actor_sample(actor, x, seed, False)[0][:, :3].mean(0)
                            for x in frames
                        ]
                    )

                loss = calibration_loss(
                    model, response, d, args.epsilon, geometry_only=args.geometry_only
                )
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {files[index]}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach().item()
        print(f"{args.stage} epoch={epoch + 1} mean_loss={total / len(files):.6f}")
    if args.stage == "wan":
        from safetensors.torch import save_file

        state = model.export_trainable_state_dict(model.state_dict())
        save_file({k: v.cpu().contiguous() for k, v in state.items()}, args.output)
    else:
        torch.save(model.state_dict(), args.output)


def calibration_loss(model, response, data, epsilon, *, geometry_only=False):
    history = data["history"] / 255
    if history.shape[:2] != (2, HISTORY) or data["actions"].shape != (2, CHUNK, 7):
        raise ValueError("Expected matched offset pair with five history frames each")
    points = model.locate(history.flatten(0, 1)).detach().reshape(2, HISTORY, 3, 2)
    wanted = model.predict(points, data["actions"])[:, -1]
    geometry = F.smooth_l1_loss(wanted, relations(data["next_xy"]))
    if geometry_only:
        return geometry
    base = data["base"] / 255
    with torch.no_grad():
        target = response(data["recorded"] / 255)[None]

        def mismatch(rel):
            return response_loss(response(model.correct(base, rel))[None], target)

        detached = wanted.detach()
        gradient = torch.zeros_like(detached)
        for idx in range(detached.numel()):
            offset = torch.zeros_like(detached)
            offset.view(-1)[idx] = epsilon
            gradient.view(-1)[idx] = (
                mismatch(detached + offset) - mismatch(detached - offset)
            ) / (2 * epsilon)
        measured = mismatch(detached)
    return geometry + measured + ((wanted - detached) * gradient).sum()


def rollout(start, horizon, draw, transition, score, rng, keep=False):
    states, replay = [start], []
    for _ in range(horizon):
        cmd, info = draw(states[-1], rng.getrandbits(32))
        after = transition(states[-1], cmd, rng.getrandbits(32))
        if keep:
            replay.append(info)
            states.append(after)
        else:
            states[0] = after
    return states, replay, float(score(states[-1]))


def boundary_values(states, terminal, repeats, draw, transition, score, rng):
    values = []
    for t, start in enumerate(states[:-1]):
        remaining = len(states) - 1 - t
        results = [
            rollout(start, remaining, draw, transition, score, rng)[2]
            for _ in range(repeats)
        ]
        values.append(sum(results) / repeats)
    return values + [terminal]


def run_rl(args, files):
    from wovrplus.pipelines.world_model import WorldModelPipeline

    started = time.monotonic()
    metrics_path = Path(args.metrics) if args.metrics else None
    if metrics_path:
        metrics_path.touch(exist_ok=False)
    actor = make_actor(args)
    pipe = (
        WorldModelPipeline.from_config(wan_config(args))
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )
    relation = (
        load_weights(RelationTransition(), args.relation).to(args.device).eval()
        if args.relation
        else None
    )
    world = WanTransition(pipe, relation, args.steps)
    reward = (
        load_weights(TerminalSuccess(), args.reward)
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )

    vla_samples = 0
    replay_forwards = 0

    def draw(h, seed):
        nonlocal vla_samples
        vla_samples += 1
        return actor_sample(actor, h.images[-1], seed, True)

    def score(h):
        return reward(h.images[-1:]).sigmoid().item()

    optimizer = torch.optim.AdamW(
        (p for p in actor.parameters() if p.requires_grad), lr=args.lr
    )
    rng = random.Random(args.seed)
    starts = random.Random(args.start_seed) if args.start_seed is not None else rng
    for epoch in range(args.epochs):
        window_path = starts.choice(files)
        with np.load(window_path, allow_pickle=False) as window:
            start = History.start(
                torch.from_numpy(window["images"][0]).to(args.device).float() / 255
            )
        with torch.no_grad():
            states, replay, terminal = rollout(
                start, args.horizon, draw, world.step, score, rng, True
            )
            values = (
                boundary_values(
                    states, terminal, args.repeats, draw, world.step, score, rng
                )
                if args.weight
                else [0.0] * len(states)
            )
        for _ in range(args.ppo_epochs):
            optimizer.zero_grad()
            for t, info in enumerate(replay):
                pred = actor(forward_inputs=info["forward_inputs"], compute_values=True)
                replay_forwards += 1
                base = terminal - info["prev_values"].detach().flatten()
                advantage = (1 - args.weight) * base + args.weight * (
                    values[t + 1] - values[t]
                )
                # One ratio per executed chunk, restricted to its seven action dimensions.
                log_ratio = (pred["logprobs"] - info["prev_logprobs"]).flatten(1).sum(1)
                ratio = log_ratio.clamp(-20, 20).exp()
                policy_loss = -torch.minimum(
                    ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                ).mean()
                critic_loss = (pred["values"] - terminal).square().mean()
                ((policy_loss + 0.5 * critic_loss) / len(replay)).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
        if metrics_path:
            # Scalar conversion synchronizes the final device update before timing.
            last_critic_loss = critic_loss.detach().item()
            with metrics_path.open("a") as stream:
                record = {
                    "rollouts": epoch + 1,
                    "optimizer_updates": (epoch + 1) * args.ppo_epochs,
                    "wan_calls": world.generation_calls,
                    "denoising_steps": world.generation_calls * args.steps,
                    "vla_samples": vla_samples,
                    "ppo_replay_forwards": replay_forwards,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(
                        args.device
                    )
                    if torch.device(args.device).type == "cuda"
                    else None,
                    "elapsed_seconds": time.monotonic() - started,
                    "start": window_path.name,
                    "seed": args.seed,
                    "start_seed": args.start_seed,
                    "terminal_score": terminal,
                    "boundary_values": values,
                    "critic_loss": last_critic_loss,
                }
                stream.write(json.dumps(record) + "\n")
        print(
            f"update={epoch + 1} imagined_terminal_score={terminal:.4f} boundary_values={values}"
        )
    torch.save(actor.state_dict(), args.output)


def square_env(path):
    import mimicgen  # noqa: F401 -- registers Square_D0
    import robomimic.utils.env_utils as env_utils
    import robomimic.utils.file_utils as file_utils
    import robomimic.utils.obs_utils as obs_utils

    meta = file_utils.get_env_metadata_from_dataset(dataset_path=path)
    if meta["env_name"].lower() != "square_d0":
        raise ValueError("Expected Square_D0 environment metadata")
    obs_utils.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": ["robot0_eef_pos"]}}
    )
    return env_utils.create_env_from_metadata(
        env_meta=meta, render=False, render_offscreen=True, use_image_obs=False
    )


def square_frame(env):
    return env.render(mode="rgb_array", camera_name="agentview", height=256, width=256)


def export_windows(args):
    """Replay the saved simulation states, preserving the demonstration XML."""
    import h5py

    output = Path(args.output)
    for folder in ("windows", "starts"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    env = square_env(args.data)
    try:
        with h5py.File(args.data, "r") as data:
            demo_ids = (
                [s.decode() for s in data["mask"][args.split][:]]
                if args.split
                else sorted(data["data"])
            )
            for demo_id in demo_ids:
                demo = data["data"][demo_id]
                env.reset()
                env.reset_to(
                    {"model": demo.attrs["model_file"], "states": demo["states"][0]}
                )
                sim = env.env.sim
                model = sim.model
                cam = model.camera_name2id("agentview")
                grip = model.site_name2id(args.gripper_site)
                part = model.body_name2id(args.part_body)
                target = model.body_name2id(args.target_body)
                focal = 1 / np.tan(np.deg2rad(model.cam_fovy[cam]) / 2)
                frames, tracks, success = [], [], []
                actions = demo["actions"][:].astype(np.float32)
                if actions.ndim != 2 or actions.shape[1] != 7:
                    raise ValueError(f"{demo_id}: expected seven normalized actions")
                for state in demo["states"]:
                    env.reset_to({"states": state})
                    sim_data = sim.data
                    xyz = np.stack(
                        (
                            sim_data.site_xpos[grip],
                            sim_data.body_xpos[part],
                            sim_data.body_xpos[target],
                        )
                    )
                    camera = (xyz - sim_data.cam_xpos[cam]) @ sim_data.cam_xmat[
                        cam
                    ].reshape(3, 3)
                    if np.any(camera[:, 2] >= 0):
                        raise ValueError("A tracked body is behind agentview")
                    xy = camera[:, :2] * [focal, -focal] / -camera[:, 2:]
                    tracks.append(xy.astype(np.float32))
                    frames.append(
                        np.asarray(square_frame(env)).transpose(2, 0, 1).copy()
                    )
                    success.append(env.is_success()["task"])
                np.savez_compressed(
                    output / "starts" / f"{demo_id}.npz", images=np.stack(frames[:1])
                )
                for i in range(0, len(frames) - HISTORY - CHUNK + 1, CHUNK):
                    stop = i + HISTORY + CHUNK
                    np.savez_compressed(
                        output / "windows" / f"{demo_id}_{i:05}.npz",
                        images=np.stack(frames[i:stop]),
                        xy=np.stack(tracks[i:stop]),
                        commands=actions[i : stop - 1],
                        success=np.asarray(success[i:stop]),
                    )
    finally:
        env.env.close()


def cache_pairs(args, files):
    from wovrplus.pipelines.world_model import WorldModelPipeline

    pipe = (
        WorldModelPipeline.from_config(wan_config(args))
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(files):
        with np.load(path, allow_pickle=False) as raw:
            pair = {
                k: raw[k]
                for k in ("history", "past_commands", "actions", "recorded", "next_xy")
            }
        if pair["history"].shape[:2] != (2, HISTORY) or pair["past_commands"].shape != (
            2,
            HISTORY - 1,
            7,
        ):
            raise ValueError(
                "Expected two synchronized windows and their past commands"
            )
        ends = []
        for rgb, past, actions in zip(
            pair["history"], pair["past_commands"], pair["actions"], strict=True
        ):
            history = History(
                torch.as_tensor(rgb, device=args.device).float() / 255,
                torch.as_tensor(past, device=args.device).float(),
            )
            raw = WanTransition(pipe, None, args.steps).step(
                history,
                torch.as_tensor(actions, device=args.device).float(),
                args.seed + index,
            )
            ends.append(uint8_frames(raw.images[-1:])[0].permute(2, 0, 1).numpy())
        np.savez_compressed(destination / path.name, **pair, base=np.stack(ends))


def evaluate(args):
    env = square_env(args.data)
    actor = make_actor(args)
    rng = random.Random(args.seed)
    successes = 0
    try:
        for _ in range(args.epochs):
            env.reset()
            done = False
            for _ in range(args.horizon):
                image = square_frame(env)
                frame = float_frames([image], args.device)[0]
                actions, _ = actor_sample(actor, frame, rng.getrandbits(32), False)
                for cmd in actions.cpu().numpy():
                    _, _, done, _ = env.step(cmd)
                    success = env.is_success()["task"]
                    if done:
                        break
                if done:
                    break
            successes += int(success)
    finally:
        env.env.close()
    print(f"Square_D0 successes={successes}/{args.epochs}")


def train_policy(args, files):
    from rlinf.models.embodiment.base_policy import ForwardType

    actor = make_actor(args)
    optimizer = torch.optim.AdamW(
        (p for p in actor.parameters() if p.requires_grad), lr=args.lr
    )
    for epoch in range(args.epochs):
        total = 0.0
        for index in torch.randperm(len(files)).tolist():
            with np.load(files[index], allow_pickle=False) as window:
                rgb = torch.from_numpy(window["images"][:1]).permute(0, 2, 3, 1)
                actions = torch.from_numpy(window["commands"][: actor.action_horizon])[
                    None
                ].float()
            if actions.shape != (1, actor.action_horizon, 7):
                raise ValueError("Expected a complete policy action horizon")
            batch = actor.input_transform(
                {
                    "observation/image": rgb,
                    "observation/wrist_image": torch.zeros_like(rgb),
                    "observation/state": torch.zeros(1, 8),
                    "prompt": [PROMPT],
                    "actions": actions,
                }
            )
            target = batch.pop("actions")
            loss = actor(
                forward_type=ForwardType.SFT,
                data=(batch, target),
                use_action_chunk_loss=True,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"sft epoch={epoch + 1} mean_loss={total / len(files):.5f}")
    torch.save(actor.state_dict(), args.output)


def write_stats(files, output):
    import json

    chunks = []
    for path in files:
        with np.load(path, allow_pickle=False) as window:
            chunks.append(window["commands"])
    commands = np.concatenate(chunks)
    if commands.ndim != 2 or commands.shape[1] != 7 or not np.isfinite(commands).all():
        raise ValueError("Expected finite seven-dimensional commands")
    # A constant state is supplied in every phase. Unit scales preserve zero.
    stats = {
        "state": {
            "mean": [0.0] * 8,
            "std": [1.0] * 8,
            "q01": [-1.0] * 8,
            "q99": [1.0] * 8,
        },
        "actions": {
            "mean": commands.mean(0).tolist(),
            "std": commands.std(0).tolist(),
            "q01": np.quantile(commands, 0.01, axis=0).tolist(),
            "q99": np.quantile(commands, 0.99, axis=0).tolist(),
        },
    }
    Path(output).write_text(json.dumps({"norm_stats": stats}, indent=2))


def smoke():
    """Exercise the research code on CPU using synthetic geometry and a test policy."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    torch.set_num_threads(1)
    torch.manual_seed(19)
    history = History.start(torch.rand(3, 32, 32))
    actions = torch.linspace(-1.0, 1.0, CHUNK * 7).reshape(CHUNK, 7)
    sample = history.sample(actions)
    assert len(sample["video"]) == 13 and not np.asarray(sample["video"][-1]).any()
    torch.testing.assert_close(sample["action"][HISTORY:], actions)

    class Replay:
        def generate(self, sample, context_frames, steps, seed):
            assert context_frames == 5
            return sample["video"][:5] + [sample["video"][4]] * CHUNK

    relation = RelationTransition()
    transition = WanTransition(Replay(), relation, 2)
    after = transition.step(history, actions, 1)
    assert transition.generation_calls == 1
    assert after.images.shape == history.images.shape
    torch.testing.assert_close(after.commands, actions[-4:])
    torch.testing.assert_close(history.commands, torch.zeros(4, 7))
    points = torch.rand(1, 6, 3, 2) - 0.5
    torch.testing.assert_close(relations(points), relations(points + 0.25))
    data = {
        "history": torch.rand(2, 5, 3, 32, 32) * 255,
        "actions": torch.rand(2, 8, 7),
        "next_xy": torch.rand(2, 3, 2) - 0.5,
        "base": torch.rand(2, 3, 32, 32) * 255,
        "recorded": torch.rand(2, 3, 32, 32) * 255,
    }

    def response(x):
        return (x * torch.linspace(-1, 1, 32)).mean((-1, -2)) * 100

    # Remove the supervised geometry gradient so this probes the response term alone.
    xy = relation.locate(data["history"].flatten(0, 1) / 255).reshape(2, 5, 3, 2)
    desired = relation.predict(xy, data["actions"])[:, -1].detach()
    data["next_xy"] = torch.stack(
        (
            desired[:, 2:] - desired[:, :2],
            desired[:, 2:],
            torch.zeros_like(desired[:, :2]),
        ),
        dim=1,
    )
    loss_geometry = calibration_loss(relation, None, data, 0.02, geometry_only=True)
    assert torch.isfinite(loss_geometry)
    calibration_loss(relation, response, data, 0.02).backward()
    assert (
        torch.isfinite(relation.delta.weight.grad).all()
        and relation.delta.weight.grad.abs().sum() > 0
    )
    calls = []

    def draw(state, seed):
        calls.append(seed)
        return 1, None

    def step(state, action, seed):
        return state + action

    # The first chunk moved away from the target; the second repaired the error.
    values = boundary_values(
        [1, 0, 2], 1.0, 3, draw, step, lambda x: x >= 2, random.Random(2)
    )
    assert values == [1.0, 0.0, 1.0] and len(set(calls)) == 9
    with TemporaryDirectory() as directory:
        root = Path(directory)
        web, robot = root / "web.npz", root / "robot.npz"
        np.savez(web, xy=points[0].numpy())
        np.savez(
            robot,
            xy=np.random.uniform(-0.5, 0.5, (13, 3, 2)).astype("float32"),
            images=np.random.randint(0, 256, (13, 3, 32, 32), dtype="uint8"),
            commands=np.random.uniform(-1, 1, (12, 7)).astype("float32"),
            success=np.arange(13) > 8,
        )
        args = SimpleNamespace(
            stage="web",
            device="cpu",
            relation=None,
            lr=0.001,
            epochs=1,
            output=str(root / "web.pt"),
        )
        paired = torch.stack((points[0], points[0].clone()), dim=1)
        paired[-1, 1, 1, 0] += 0.4
        single = {"xy": points[0]}
        assert not torch.isclose(
            web_motion_loss(relation, single),
            web_motion_loss(relation, {**single, "landmark_xy": paired}),
        )
        paired_file = root / "bar.npz"
        np.savez(paired_file, xy=points[0].numpy(), landmark_xy=paired.numpy())
        train_offline(args, [web, paired_file])
        args.stage, args.relation, args.output = (
            "robot",
            args.output,
            str(root / "robot.pt"),
        )
        train_offline(args, [robot])
        args.stage, args.output = "reward", str(root / "reward.pt")
        train_offline(args, [robot])
        load_weights(TerminalSuccess(), args.output)
        write_stats([robot], root / "stats.json")
        assert (root / "stats.json").is_file()
    print(
        "PASS: action/frame alignment, branch isolation, relative motion, response gradient, signed credit, offline fitting"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage",
        choices=[
            "smoke",
            "export",
            "web",
            "robot",
            "wan",
            "reward",
            "stats",
            "sft",
            "cache-pairs",
            "calibrate",
            "rl",
            "eval",
        ],
    )
    parser.add_argument("--data")
    for flag in [
        "output",
        "policy",
        "resume",
        "wan",
        "world",
        "relation",
        "reward",
        "stats",
        "split",
    ]:
        parser.add_argument("--" + flag)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start-seed", type=int, help="Independent PPO initialization sampling seed"
    )
    parser.add_argument(
        "--metrics", help="New JSONL file for measured PPO updates, calls and time"
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--horizon", type=int, default=16, help="Action chunks per episode"
    )
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--weight", type=float, default=0.5, help="0 selects terminal-only PPO"
    )
    parser.add_argument("--gripper-site", default="gripper0_grip_site")
    parser.add_argument("--part-body", default="SquareNut_main")
    parser.add_argument("--target-body", default="peg1")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Fit only the geometric term during response calibration",
    )
    parser.add_argument("--epsilon", type=float, default=0.02)
    args = parser.parse_args()
    if args.stage == "smoke":
        smoke()
        return
    if not args.data:
        parser.error("This stage requires --data")
    required = {
        "export": [],
        "stats": [],
        "sft": ["policy", "stats"],
        "cache-pairs": ["wan", "world"],
        "web": [],
        "robot": [],
        "reward": [],
        "wan": ["wan"],
        "calibrate": ["relation", "policy"],
        "eval": ["policy"],
        "rl": ["wan", "world", "policy", "reward"],
    }[args.stage]
    if args.stage != "eval":
        required.append("output")
    for key in required:
        if not getattr(args, key):
            parser.error(f"{args.stage} requires --{key}")
    if (
        min(
            args.ppo_epochs,
            args.horizon,
            args.repeats,
            args.steps,
            args.epochs,
            args.epsilon,
            args.lr,
        )
        <= 0
        or not 0 <= args.weight <= 1
    ):
        parser.error(
            "Counts, epsilon and learning rate must be positive; weight must be in [0,1]"
        )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.stage == "export":
        export_windows(args)
        return
    if args.stage == "eval":
        evaluate(args)
        return
    files = sorted(Path(args.data).glob("*.npz"))
    if not files:
        parser.error("Expected a directory of NPZ windows")
    if args.stage == "stats":
        write_stats(files, args.output)
    elif args.stage == "sft":
        train_policy(args, files)
    elif args.stage == "cache-pairs":
        cache_pairs(args, files)
    elif args.stage == "rl":
        run_rl(args, files)
    else:
        train_offline(args, files)


if __name__ == "__main__":
    main()

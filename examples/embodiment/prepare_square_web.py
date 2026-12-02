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

"""Prepare real videos for square_object_credit.py web (Assembly101 / CoTracker3).

From RLinf root, in an environment with torch, torchvision, numpy and Pillow:

    git clone https://github.com/facebookresearch/co-tracker.git ../co-tracker
    git -C ../co-tracker checkout 82e02e8029753ad4ef13cf06be7f4fc5facdda4d
    python -m pip install einops opencv-python-headless
    export PYTHONPATH="$PWD/../co-tracker:${PYTHONPATH:-}"
    mkdir -p web-assets
    curl -fL https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth -o web-assets/scaled_offline.pth
    P=examples/embodiment/prepare_square_web.py
    python "$P" demo --directory web-assets
    python "$P" track --manifest web-assets/demo.json --checkpoint web-assets/scaled_offline.pth --device cpu --output tracked-demo
    python examples/embodiment/square_object_credit.py web --data tracked-demo/train --output web.pt

The demo downloads the publicly displayed Assembly101 project-site montage and
writes a reproducible three-point annotation for one fixed camera. For a full
dataset, request access at https://huggingface.co/datasets/cvml-nus/assembly101
and download individual recordings using an approved Hugging Face account:
    SEQ=nusar-2021_action_both_9011-a01_9011_user_id_2021-02-01_153724
    hf download cvml-nus/assembly101 "recordings/$SEQ/C10095_rgb.mp4" --repo-type dataset --local-dir assembly101
For these single-camera files omit the demo montage crop. Inspect the exact
query frame before entering pixel coordinates, e.g. for frame zero:
    ffmpeg -i "assembly101/recordings/$SEQ/C10095_rgb.mp4" -frames:v 1 query.png
The dataset and the majority of CoTracker are distributed on noncommercial
terms. See the official dataset card and the tracker repository license.
Offline servers can stage the media, checkpoint and tracker checkout in advance.
Only 'demo' needs network access. Source footage / weights are not redistributed.

For custom videos use a JSON list following demo.json. video paths are relative
to the manifest; source_id groups an entire recording session (all views/clips)
in exactly one split. Use train, val or test. Select a short continuous shot,
supply first source frame (zero-based), sample count and source-frame stride.
crop is optional [left, top, width, height]. Query pixels hand/part/target
are in the CROPPED first frame, x right, y down. Use a repeatable landmark on
each role, preferably corresponding to the robot-side labels. Querying a hand
landmark is a proxy for the gripper; identity assignment needs human review.
Set the stride for comparable time intervals across Web and robot footage.

Output: split/*.npz, xy[6,3,2] float32 normalized to [-1,1], five history
frames plus one target, compatible with 'web'. Window exports require all
three points to be visible and in bounds throughout. review/*.jpg overlays
the tracks on sampled frames for inspection; manifest.json and report.json
record sources, sampling, QC counts and checkpoint hash. Inspect previews for
identity drift: tracker visibility alone cannot establish object identity.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROLES = ("hand", "part", "target")
SPLITS = {"train", "val", "test"}
WINDOW = 6
SAMPLE_URL = (
    "https://raw.githubusercontent.com/assembly-101/assembly-101.github.io/"
    "f87339d8250e234f964c3e231e79b46c18c86d34/docs/assets/12_view_assembly.mp4"
)
SAMPLE_HASH = "f5a7c24fdb4f7b081d7088c1f305fbd6865cbf00e9046d1f75bf5469fd54dc7d"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def demo(directory):
    directory.mkdir(parents=True, exist_ok=True)
    video = directory / "12_view_assembly.mp4"
    manifest = directory / "demo.json"
    if not video.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tempdir:
            pending = Path(tempdir) / video.name
            with (
                urllib.request.urlopen(SAMPLE_URL, timeout=90) as source,
                pending.open("wb") as dest,
            ):
                shutil.copyfileobj(source, dest)
            if checksum(pending) != SAMPLE_HASH:
                raise ValueError("Unexpected Assembly101 sample checksum")
            pending.replace(video)
    if checksum(video) != SAMPLE_HASH:
        raise ValueError(f"Unexpected content at {video}")
    entry = {
        "video": video.name,
        "source_id": "assembly101-site-demo",
        "split": "train",
        "source_url": SAMPLE_URL,
        "start": 441,
        "frames": 12,
        "stride": 2,
        "crop": [512, 288, 512, 288],
        "points": {"hand": [290, 104], "part": [275, 109], "target": [247, 126]},
    }
    content = json.dumps([entry], indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != content:
        raise FileExistsError(f"Preserving edited manifest: {manifest}")
    manifest.write_text(content)
    print(manifest)


def read_clip(entry, base):
    start, count, stride = (entry[k] for k in ("start", "frames", "stride"))
    if (
        not all(type(n) is int for n in (start, count, stride))
        or start < 0
        or count < WINDOW
        or stride < 1
    ):
        raise ValueError("Expected start >= 0, frames >= 6, stride >= 1 (integers)")
    cap = cv2.VideoCapture(str(base / entry["video"]))
    try:
        if not cap.isOpened() or (
            start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ):
            raise ValueError(f"Cannot open or seek {entry['video']}")
        frames = []
        for i in range(1 + (count - 1) * stride):
            if not cap.grab():
                raise ValueError(f"Short clip at source frame {start + i}")
            if i % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Decode failed at source frame {start + i}")
            h, w = frame.shape[:2]
            x, y, cw, ch = entry.get("crop", [0, 0, w, h])
            if min(x, y) < 0 or min(cw, ch) < 2 or x + cw > w or y + ch > h:
                raise ValueError("Crop outside decoded image")
            frames.append(
                cv2.cvtColor(frame[y : y + ch, x : x + cw], cv2.COLOR_BGR2RGB)
            )
    finally:
        cap.release()
    return np.stack(frames)


def extract(model, frames, points, device):
    import torch

    h, w = frames.shape[1:3]
    limit = np.array([w - 1, h - 1], dtype=np.float32)
    if points.shape != (3, 2) or not np.all((0 <= points) & (points <= limit)):
        raise ValueError("Expected three in-bounds (x,y) query pixels in the crop")
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device).float()
    queries = torch.zeros(1, 3, 3, device=device)
    queries[0, :, 1:] = torch.from_numpy(points).to(device)
    with torch.inference_mode():
        locations, visible = model(video, queries=queries)
    pixels = locations[0].float().cpu().numpy()
    valid = visible[0].bool().cpu().numpy() & np.all(
        (0 <= pixels) & (pixels <= limit), axis=-1
    )
    return pixels, (2 * pixels / limit - 1).astype(np.float32), valid


def review_image(path, frames, pixels, valid):
    # Label points H/P/T, leave invisible points blank.
    thumbs = []
    for t in np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int):
        rgb = frames[t].copy()
        for i, color in enumerate(((255, 200, 35), (30, 235, 225), (250, 60, 170))):
            if valid[t, i]:
                x, y = np.rint(pixels[t, i]).astype(int)
                cv2.circle(rgb, (x, y), 4, color, 2)
                cv2.putText(
                    rgb,
                    ROLES[i][0].upper(),
                    (x + 4, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )
        thumbs.append(
            cv2.resize(rgb, (320, max(1, round(320 * rgb.shape[0] / rgb.shape[1]))))
        )
    if not cv2.imwrite(
        str(path), cv2.cvtColor(np.concatenate(thumbs, axis=1), cv2.COLOR_RGB2BGR)
    ):
        raise OSError(f"Could not write {path}")


def prepare(manifest, checkpoint, device, output):
    from cotracker.predictor import CoTrackerPredictor

    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty JSON list")
    source_splits, path_sources = {}, {}
    for e in entries:
        src, split = e["source_id"], e["split"]
        path = (manifest.parent / e["video"]).resolve(strict=True)
        if not isinstance(src, str) or not src.strip() or split not in SPLITS:
            raise ValueError(
                "Each recording needs a source_id and train/val/test split"
            )
        if (
            source_splits.setdefault(src, split) != split
            or path_sources.setdefault(path, src) != src
        ):
            raise ValueError("Group all clips and views of one recording in one split")
    if output.exists():
        raise FileExistsError(f"Select a new output directory: {output}")
    model = (
        CoTrackerPredictor(
            checkpoint=str(checkpoint), offline=True, v2=False, window_len=60
        )
        .eval()
        .to(device)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        review = staging / "review"
        review.mkdir(parents=True)
        records = []
        for i, e in enumerate(entries):
            frames = read_clip(e, manifest.parent)
            points = np.asarray([e["points"][k] for k in ROLES], dtype=np.float32)
            px, xy, valid = extract(model, frames, points, device)
            folder = staging / e["split"]
            folder.mkdir(exist_ok=True)
            count = 0
            for j in range(len(frames) - WINDOW + 1):
                if valid[j : j + WINDOW].all():
                    np.savez_compressed(
                        folder / f"clip{i:05}_{j:05}.npz", xy=xy[j : j + WINDOW]
                    )
                    count += 1
            review_image(review / f"clip{i:05}.jpg", frames, px, valid)
            records.append(
                {
                    "clip": i,
                    "source_id": e["source_id"],
                    "split": e["split"],
                    "windows": count,
                    "candidates": len(frames) - WINDOW + 1,
                    "visible_frames_by_role": valid.sum(0).tolist(),
                }
            )
        shutil.copyfile(manifest, staging / "manifest.json")
        (staging / "report.json").write_text(
            json.dumps(
                {
                    "checkpoint_sha256": checksum(checkpoint),
                    "roles": ROLES,
                    "clips": records,
                },
                indent=2,
            )
            + "\n"
        )
        staging.rename(output)
    print(json.dumps(records))
    if not any(rec["windows"] for rec in records):
        raise SystemExit(
            "No valid windows; inspect output/review and adjust clip or queries"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="cmd", required=True)
    sample = commands.add_parser(
        "demo", help="Fetch a public Assembly101 clip and its example queries"
    )
    sample.add_argument("--directory", type=Path, required=True)
    track = commands.add_parser(
        "track", help="Export role-ordered windows from a reviewed manifest"
    )
    for key in ("manifest", "checkpoint", "output"):
        track.add_argument("--" + key, type=Path, required=True)
    track.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.cmd == "demo":
        demo(args.directory)
    else:
        prepare(args.manifest, args.checkpoint, args.device, args.output)


if __name__ == "__main__":
    main()

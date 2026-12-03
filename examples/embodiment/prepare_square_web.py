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

Use meccano, ikea or meccano-psr to select source intervals. Inspect a candidate
with inspect, enter query pixels and set review_status to accepted. bar and pin
layouts export landmark_xy[6,2,3,2] alongside xy for the Web motion loss.

Output: split/*.npz, xy[6,3,2] float32 normalized to [-1,1], five history
frames plus one target, compatible with 'web'. Window exports require all
queried points to be visible and in bounds throughout. review/*.jpg overlays
the tracks on sampled frames for inspection; manifest.json and report.json
record sources, sampling, QC counts and checkpoint hash. Inspect previews for
identity drift: tracker visibility alone cannot establish object identity.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
import urllib.request
import zipfile
from contextlib import closing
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


LANDMARKS = {
    "roles": ROLES,
    "bar": ("hand", "part_a", "part_b", "target_a", "target_b"),
    "pin": ("hand", "tip", "shaft", "hole"),
}


def layout_for(label):
    """Match source action names, keeping spatial corrections for human review."""
    label = " ".join(label.lower().replace("_", " ").replace("-", " ").split())
    if label in {"plug rod", "plug screw", "insert pin", "insert drawer pin",
                 "insert pin (wood peg)"}:
        return "pin"
    if label in {"align objects", "align side panel", "align side panel holes",
                 "align side panel holes with front panel dowels", "align stool beam",
                 "attach drawer side panel", "attach side panel", "attach shelf to table"}:
        return "bar"
    return None


def meccano_segments(args):
    # Field order follows fpv-iplab/MECCANO RULSTM_files/meccano_dataset.py.
    with args.annotations.open(newline="", encoding="utf-8-sig") as stream:
        for recording, _, label, first, last in csv.reader(stream):
            if not layout_for(label):
                continue
            start = int(Path(first.strip()).stem) - args.frame_origin
            stop = int(Path(last.strip()).stem) - args.frame_origin + 1
            rec = recording.strip()
            video = args.root / args.video_template.format(recording=rec)
            yield rec, args.split, label, start, stop, video, {}


def ikea_segments(args):
    index = args.root / "indexing_files"
    labels = (index / "atomic_action_list.txt").read_text().splitlines()
    pairs = (index / "action_object_relation_list.txt").read_text().splitlines()
    names = {tuple(map(int, pair.split())): name for pair, name in zip(pairs, labels, strict=True)}
    splits = {}
    for split in ("train", "test"):
        for rec in (index / f"{split}_cross_env.txt").read_text().splitlines():
            if splits.setdefault(rec.strip(), split) != split:
                raise ValueError(f"IKEA recording in multiple splits: {rec}")
    database = (args.root / "ikea_annotation_db_full").resolve(strict=True)
    sql = """
        SELECT v.video_path, v.nframes, a.atomic_action_id, a.object_id,
               a.starting_frame, a.ending_frame
        FROM videos v JOIN annotations a ON v.id = a.video_id
        WHERE v.annotated = 1 AND v.camera = ?
        ORDER BY v.video_path, a.starting_frame, a.ending_frame
    """
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        for path, size, action, obj, start, stop in db.execute(sql, (args.camera,)):
            relative = Path(path)
            rec = relative.parent.parent.as_posix()
            label = names.get((action, obj), "")
            if layout_for(label) and rec in splits:
                yield rec, splits[rec], label, start, min(stop, size), args.root / relative / "scan_video.avi", {}


def psr_segments(args):
    """Return paired event neighborhoods for the same MECCANO component."""
    with zipfile.ZipFile(args.annotations) as archive:
        for path in sorted(archive.namelist()):
            item = Path(path)
            if item.name != "PSR_labels_with_errors.csv":
                continue
            split, rec = item.parts[-3:-1]
            if split not in SPLITS:
                continue
            pending = {}
            with archive.open(path) as data:
                for image, _, description in csv.reader(io.TextIOWrapper(data, encoding="utf-8-sig")):
                    frame = int(Path(image).stem) - args.frame_origin
                    verb, _, component = description.lower().partition(" ")
                    if verb.startswith("incorrect") and component.startswith("installed "):
                        pending[component.removeprefix("installed ")] = frame
                    elif verb == "install" and component in pending:
                        error = pending.pop(component)
                        if frame <= error:
                            continue
                        pair = f"{rec}/{component}/{error}-{frame}"
                        for anchor, phase in ((error, "error_event"), (frame, "later_install")):
                            # PSR records state-change frames, not action start times.
                            start = max(0, anchor - (args.max_frames - 1) * args.stride)
                            yield (rec, split, component, start, anchor + 1,
                                   args.root / args.video_template.format(recording=rec),
                                   {"pair_id": pair, "phase": phase, "event_frame": anchor})


def inspect_clip(args):
    entries = json.loads(args.manifest.read_text())
    if not 0 <= args.index < len(entries):
        raise ValueError("Candidate index outside manifest")
    frames = read_clip(entries[args.index], args.manifest.parent)
    args.output.mkdir(parents=True, exist_ok=False)
    for i in sorted({0, len(frames) // 2, len(frames) - 1}):
        path = args.output / f"sample-{i:03}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {path}")


def select_segments(args):
    """Write a candidate manifest from native temporal annotations."""
    if args.stride < 1 or args.context < 0 or args.max_frames < WINDOW:
        raise ValueError("Expected stride >= 1, context >= 0 and max-frames >= 6")
    readers = {"meccano": meccano_segments, "ikea": ikea_segments, "meccano-psr": psr_segments}
    rows = readers[args.cmd](args)
    source = args.cmd.split("-")[0]
    entries = []
    seen = set()
    for rec, split, label, start, stop, video, event in rows:
        if start < 0 or stop <= start:
            raise ValueError(f"Invalid source interval {rec}: [{start}, {stop})")
        key = (rec, start, stop, label, event.get("pair_id"), event.get("phase"))
        if key in seen:
            continue
        seen.add(key)
        # Context precedes the annotated event. Keep all long intervals in bounded clips.
        begin = start if event else max(0, start - args.context)
        count = 1 + (stop - 1 - begin) // args.stride
        if count < WINDOW:
            continue
        offsets = list(range(0, count, args.max_frames))
        if count - offsets[-1] < WINDOW:
            offsets[-1] = count - WINDOW
        layout = "roles" if event else layout_for(label)
        rec_id = rec.zfill(4) if source == "meccano" and rec.isdigit() else rec
        for offset in offsets:
            entries.append({
                **event, "source_id": f"{source}/{rec_id}", "split": split,
                "video": os.path.relpath(video.resolve(), args.output.parent.resolve()),
                "label": label, "source_interval": [start, stop],
                "start": begin + offset * args.stride, "stride": args.stride,
                "frames": min(args.max_frames, count - offset), "layout": layout,
                "points": dict.fromkeys(LANDMARKS[layout]), "review_status": "pending",
            })
    if not entries:
        raise ValueError("No matching segments of at least six samples")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(entries, stream, indent=2)
    print(f"{len(entries)} candidate clips in {args.output}")


def windows_for_layout(xy, layout):
    """Build hand/workpiece/target tracks and paired endpoint examples."""
    if layout == "roles":
        return {"xy": xy}
    if layout == "bar":
        first = xy[:, [0, 1, 3]]
        second = xy[:, [0, 2, 4]]
        center = (first + second) / 2
    else:
        first = xy[:, [0, 1, 3]]
        second = xy[:, [0, 2, 3]]
        center = first
    return {"xy": center, "landmark_xy": np.stack((first, second), axis=1)}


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
    if points.ndim != 2 or points.shape[1] != 2 or not np.all((0 <= points) & (points <= limit)):
        raise ValueError("Expected in-bounds (x,y) query pixels in the crop")
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device).float()
    queries = torch.zeros(1, len(points), 3, device=device)
    queries[0, :, 1:] = torch.from_numpy(points).to(device)
    with torch.inference_mode():
        locations, visible = model(video, queries=queries)
    pixels = locations[0].float().cpu().numpy()
    valid = visible[0].bool().cpu().numpy() & np.all(
        (0 <= pixels) & (pixels <= limit), axis=-1
    )
    return pixels, (2 * pixels / limit - 1).astype(np.float32), valid


def review_image(path, frames, pixels, valid, roles):
    palette = ((255, 200, 35), (30, 235, 225), (250, 60, 170), (90, 225, 60), (240, 130, 60))
    thumbs = []
    for t in np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int):
        rgb = frames[t].copy()
        for i, role in enumerate(roles):
            color = palette[i]
            if valid[t, i]:
                x, y = np.rint(pixels[t, i]).astype(int)
                cv2.circle(rgb, (x, y), 4, color, 2)
                cv2.putText(
                    rgb,
                    role,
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
    for e in entries:
        if e.get("review_status", "accepted") not in {"accepted", "pending", "rejected"}:
            raise ValueError("Expected review_status pending, accepted or rejected")
    entries = [e for e in entries if e.get("review_status", "accepted") == "accepted"]
    if not entries:
        raise ValueError("No accepted clips. Inspect candidate frames and fill the first-frame landmarks.")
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
            layout = e.get("layout", "roles")
            roles = LANDMARKS[layout]
            points = np.asarray([e["points"][k] for k in roles], dtype=np.float32)
            if points.shape != (len(roles), 2):
                raise ValueError(f"Supply first-frame pixel coordinates for {roles}")
            px, xy, valid = extract(model, frames, points, device)
            folder = staging / e["split"]
            folder.mkdir(exist_ok=True)
            count = 0
            for j in range(len(frames) - WINDOW + 1):
                if valid[j : j + WINDOW].all():
                    np.savez_compressed(
                        folder / f"clip{i:05}_{j:05}.npz", **windows_for_layout(xy[j : j + WINDOW], layout)
                    )
                    count += 1
            review_image(review / f"clip{i:05}.jpg", frames, px, valid, roles)
            records.append(
                {
                    "clip": i,
                    "start": e["start"], "video": e["video"],
                    "layout": layout, "query_roles": roles, "label": e.get("label"),
                    "source_id": e["source_id"],
                    "split": e["split"],
                    "windows": count,
                    "candidates": len(frames) - WINDOW + 1,
                    "visible_frames_by_role": valid.sum(0).tolist(),
                }
            )
        exported = [
            {**e, "video": os.path.relpath((manifest.parent / e["video"]).resolve(), output.resolve())}
            for e in entries
        ]
        (staging / "manifest.json").write_text(json.dumps(exported, indent=2) + "\n")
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
    inspect = commands.add_parser("inspect", help="Write first, middle and last candidate frames")
    inspect.add_argument("--manifest", type=Path, required=True)
    inspect.add_argument("--index", type=int, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    for dataset in ("meccano", "ikea", "meccano-psr"):
        sel = commands.add_parser(dataset, help=f"Select {dataset} alignment and insertion segments")
        sel.add_argument("--root", type=Path, required=True)
        sel.add_argument("--output", type=Path, required=True)
        sel.add_argument("--stride", type=int, default=2)
        sel.add_argument("--max-frames", type=int, default=48)
        sel.add_argument("--context", type=int, default=6, help="Source frames before event")
        if dataset.startswith("meccano"):
            sel.add_argument("--annotations", required=True, type=Path)
            if dataset == "meccano":
                sel.add_argument("--split", required=True, choices=sorted(SPLITS))
            sel.add_argument("--video-template", default="{recording}.mp4")
            sel.add_argument("--frame-origin", required=True, choices=(0, 1), type=int,
                             help="Annotation index of the first decoded frame")
        else:
            sel.add_argument("--camera", default="dev3")
    args = parser.parse_args()
    if args.cmd == "demo":
        demo(args.directory)
    elif args.cmd == "inspect":
        inspect_clip(args)
    elif args.cmd in {"ikea", "meccano", "meccano-psr"}:
        select_segments(args)
    else:
        prepare(args.manifest, args.checkpoint, args.device, args.output)


if __name__ == "__main__":
    main()

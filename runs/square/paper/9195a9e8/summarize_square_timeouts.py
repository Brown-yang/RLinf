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

"""Summarize observed phases and sustained divergence in paired development replays."""

import csv
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parent
out = root / "timeout-diagnosis"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def first(mask, count=1):
    idx = np.flatnonzero(
        np.convolve(np.asarray(mask, dtype=int), np.ones(count, dtype=int), "valid")
        == count
    )
    return int(idx[0]) if len(idx) else None


def stages(rows):
    height = np.array([float(r["oz"]) for r in rows])
    grip = np.array([int(r["grasp"]) for r in rows], bool)
    near = np.array([float(r["peg_xy"]) for r in rows]) <= 0.04
    reach = np.array([float(r["handle_dist"]) for r in rows]) <= 0.04
    lift = grip & (height - height[0] >= 0.03)
    # Require the named events in sequence; identical steps can satisfy multiple events.
    reached = np.maximum.accumulate(reach)
    contacted = np.maximum.accumulate(grip & reached)
    lifted = np.maximum.accumulate(lift & contacted)
    return [
        first(reached),
        first(contacted),
        first(lifted),
        first(lifted & near),
        first([int(r["success"]) for r in rows]),
    ]


def video_divergence(expert, sft):
    ca, cb = (cv2.VideoCapture(str(root / p)) for p in (expert, sft))
    above = []
    while True:
        ok, a = ca.read()
        ok2, b = cb.read()
        if not ok or not ok2:
            break
        change = np.max(cv2.absdiff(a, b), axis=-1) > 30
        above.append(change.mean() >= 0.025)
    ca.release()
    cb.release()
    step = first(above, 3)
    return None if step is None else 2 * (step + 1)


def main():
    orig = read(root / "metrics/development-replay.csv")
    with (
        (out / "stages.csv").open("w") as a,
        (out / "paired_divergence.csv").open("w") as b,
    ):
        w = csv.writer(a, lineterminator="\n")
        w.writerow(
            [
                "demo",
                "method",
                "reached_handle",
                "bilateral_contact",
                "lifted",
                "transported_near_peg",
                "first_task_success",
                "replay_final_success",
                "source_final_success",
                "source_ever_success",
                "source_timeout",
                "closest_handle_m",
                "max_rise_m",
                "closest_peg_xy_m",
                "source_video",
                "median_rgb_mae_vs_source",
                "first_32_steps_rgb_mae",
            ]
        )
        v = csv.writer(b, lineterminator="\n")
        v.writerow(
            [
                "demo",
                "source_video_divergence_step",
                "instrumented_3cm_divergence_step",
                "first_expert_reach",
                "first_sft_reach",
                "expert_first_close",
                "sft_first_close",
                "first_chunk_translation_mae",
                "first_chunk_grip_sign_agree",
            ]
        )
        for e, s in zip(orig[::2], orig[1::2], strict=True):
            demo = e["demo"]
            allrows = read(out / (demo + ".csv"))
            trace = []
            for source in (e, s):
                rows = [r for r in allrows if r["method"] == source["method"]]
                trace.append(rows)
                ma = [float(r["video_mae"]) for r in rows if r["video_mae"]]
                z = np.array([float(r["oz"]) for r in rows])
                dist = [float(r["handle_dist"]) for r in rows]
                w.writerow(
                    [
                        demo,
                        source["method"],
                        *stages(rows),
                        rows[-1]["success"],
                        source["success"],
                        source["ever_success"],
                        source["timeout"],
                        min(dist),
                        z.max() - z[0],
                        min(float(r["peg_xy"]) for r in rows),
                        source["video"],
                        np.median(ma),
                        np.mean(ma[:4]),
                    ]
                )
            ea, sa = trace
            n = min(len(ea), len(sa))

            def cols(rs, keys):
                return np.array([[float(r[k]) for k in keys] for r in rs])

            delta = np.linalg.norm(
                cols(ea[:n], ("gx", "gy", "gz")) - cols(sa[:n], ("gx", "gy", "gz")),
                axis=1,
            )
            first_cmd = [cols(rs[:8], ["u0", "u1", "u2", "u6"]) for rs in trace]
            v.writerow(
                [
                    demo,
                    video_divergence(e["video"], s["video"]),
                    first(delta >= 0.03, 3),
                    stages(ea)[0],
                    stages(sa)[0],
                    *[first([float(r["u6"]) > 0 for r in rs[:-1]]) for rs in trace],
                    np.abs(first_cmd[0][:, :3] - first_cmd[1][:, :3]).mean(),
                    (np.sign(first_cmd[0][:, 3]) == np.sign(first_cmd[1][:, 3])).mean(),
                ]
            )


if __name__ == "__main__":
    main()

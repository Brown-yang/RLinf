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

"""Export the locked high-data set, linking already verified training windows."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py

from examples.embodiment.square_object_credit import export_windows

root = Path(__file__).resolve().parent
old = root.parents[1] / "paper-reward-audit-v1"
groups = json.loads((root / "manifests/splits.json").read_text())
target = root / "data/high"
for part in ("windows", "starts"):
    (target / part).mkdir(exist_ok=True, parents=True)
    for p in (old / "sft-train" / part).glob("*.npz"):
        assert "_".join(p.stem.split("_")[:2]) in groups["train_high"]
        dest = target / part / p.name
        if not dest.exists():
            dest.symlink_to(p)
path = root / "data/high-additional.hdf5"
with h5py.File(old.parent / "square_d0.hdf5") as h, h5py.File(path, "w") as sub:
    d = sub.create_group("data")
    d.attrs.update(h["data"].attrs)
    for name in groups["train_high"]:
        if (old / "sft-train/starts" / (name + ".npz")).exists():
            continue
        d[name] = h5py.ExternalLink(str(old.parent / "square_d0.hdf5"), "/data/" + name)
export_windows(
    SimpleNamespace(
        data=str(path),
        output=target,
        split=None,
        gripper_site="gripper0_grip_site",
        part_body="SquareNut_main",
        target_body="peg1",
    )
)
low = root / "data/low/windows"
low.mkdir(parents=True, exist_ok=True)
for name in groups["train_low"]:
    for p in (target / "windows").glob(name + "_*.npz"):
        if not (low / p.name).exists():
            (low / p.name).symlink_to(p)

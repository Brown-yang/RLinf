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

"""Export complete Square windows for development and component test metrics."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import h5py

from examples.embodiment.square_object_credit import export_windows

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("split", choices=["development", "reward_test"])
args = parser.parse_args()
ids = json.loads((root / "manifests/splits.json").read_text())[args.split]
path = root / "data" / (args.split + ".hdf5")
src = root.parents[1] / "square_d0.hdf5"
with h5py.File(src) as old, h5py.File(path, "w") as h:
    d = h.create_group("data")
    d.attrs.update(old["data"].attrs)
    for name in ids:
        d[name] = h5py.ExternalLink(str(src), "/data/" + name)
export_windows(
    SimpleNamespace(
        data=str(path),
        output=root / "data" / args.split,
        split=None,
        gripper_site="gripper0_grip_site",
        part_body="SquareNut_main",
        target_body="peg1",
    )
)

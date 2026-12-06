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

"""Expose the predetermined training trajectories with HDF5 external links."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

base = Path(__file__).resolve().parent
split = json.loads((base / "split.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["train", "val", "test"], default="train")
args = parser.parse_args()
path = base / f"sft-{args.split}.hdf5"
if not path.exists():
    with (
        h5py.File(base.parent / "square_d0.hdf5") as source,
        h5py.File(path, "x") as target,
    ):
        data = target.create_group("data")
        data.attrs.update(source["data"].attrs)
        for name in split[args.split]:
            data[name] = h5py.ExternalLink("../square_d0.hdf5", "/data/" + name)
        target.create_group("mask").create_dataset(
            args.split, data=np.array(split[args.split], dtype="S")
        )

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

"""Index completed server checkpoints with sizes and content digests."""

import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
destination = root / "server-artifacts.csv"
existing = {}
if destination.exists():
    with destination.open() as f:
        existing = {r["path"]: r for r in csv.DictReader(f)}
with destination.with_suffix(".tmp").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["path", "size_bytes", "mtime_ns", "sha256"])
    for p in sorted(
        [
            *root.glob("*.pt"),
            *root.glob("ppo-integration/*/policy.pt"),
            *root.glob("*.safetensors"),
            root / "norm_stats.json",
            *(root / "recoveries").glob("*.npz"),
        ]
    ):
        if ".partial" in p.name:
            continue
        st = p.stat()
        rel = p.relative_to(root).as_posix()
        old = existing.get(rel)
        if old and (st.st_size, st.st_mtime_ns) == (
            int(old["size_bytes"]),
            int(old["mtime_ns"]),
        ):
            digest = old["sha256"]
        else:
            with p.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if p.stat().st_mtime_ns != st.st_mtime_ns:
                raise RuntimeError(f"Artifact changed while being indexed: {rel}")
        w.writerow([rel, st.st_size, st.st_mtime_ns, digest])
destination.with_suffix(".tmp").replace(destination)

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

"""Recompute frozen reward operating points and trajectory-clustered uncertainty."""

import csv
import json
from pathlib import Path

import numpy as np
from metrics import average_precision_score, roc_auc_score

root = Path(__file__).resolve().parent
allrows = []
summary = []
threshold = 0.8988881707191467
for split in ["development", "reward_test"]:
    for source, target in [("expert", 32), ("policy", 8)]:
        files = sorted((root / "metrics" / f"{split}-{source}").glob("*.csv"))
        if len(files) != target:
            continue
        rows = []
        for path in files:
            with path.open() as f:
                rows.extend(csv.DictReader(f))
        allrows.extend(rows)
        y = np.array([int(r["label"]) for r in rows], bool)
        hard = np.array([int(r["hard_negative"]) for r in rows], bool)
        score = np.array([float(r["score"]) for r in rows])
        ids = np.array([r["demo"] for r in rows])
        scene = []
        for name in sorted(set(ids)):
            mask = (ids == name) & (hard | y)
            if len(set(y[mask])) == 2:
                scene.append(roc_auc_score(y[mask], score[mask]))
        bounds = (
            np.quantile(
                np.random.default_rng(7731).choice(scene, (10000, len(scene))).mean(1),
                [0.025, 0.975],
            ).tolist()
            if scene
            else [None, None]
        )
        pos = score >= threshold
        tp, fp, tn, fn = [
            int(m.sum()) for m in [y & pos, ~y & pos, ~y & ~pos, y & ~pos]
        ]
        auc = float(np.mean(scene)) if scene else None
        summary.append(
            {
                "split": split,
                "source": source,
                "episodes": target,
                "n": len(y),
                "positive_fraction": float(y.mean()),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "recall": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
                "average_precision": float(average_precision_score(y, score))
                if y.any()
                else None,
                "brier": float(np.mean((score - y) ** 2)),
                "hard_negatives": int(hard.sum()),
                "informative_episodes": len(scene),
                "within_scene_auc": auc,
                "cluster_interval": bounds,
                "gate": bool(auc is not None and auc >= 0.8 and bounds[0] > 0.5),
                "score_quantiles": np.quantile(score, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            }
        )
if allrows:
    with (root / "metrics/reward_audit.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
(root / "metrics/reward-summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))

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

"""Evaluate matched raw, geometry, and response predictions on held-out pairs."""

import csv
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
out = root / "timeout-diagnosis"


def get(split, arm):
    items = {}
    for p in (root / "metrics" / ("response-" + split)).glob("*-" + arm + ".csv"):
        with p.open() as f:
            r = next(csv.DictReader(f))
        if r["method"] == arm:
            items[r["pair"]] = r
    return items


def paired_intervals():
    """Compare methods while resampling entire demonstrations across all seeds."""
    with (out / "response_pairs.csv").open() as f:
        records = list(csv.DictReader(f))
    with (out / "response_intervals.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "size",
                "method",
                "baseline",
                "metric",
                "seeds",
                "pairs",
                "demos",
                "demo_weighted_mean",
                "baseline_mean",
                "paired_delta",
                "low95",
                "high95",
            ]
        )
        for size in ("low", "high"):
            rows = [r for r in records if r["size"] == size]
            seeds = sorted({r["seed"] for r in rows})
            if len(seeds) != 3:
                continue
            for metric in ("direction_correct", "magnitude_abs_error"):
                scores = {}
                for r in rows:
                    if r[metric] != "":
                        scores.setdefault((r["method"], r["demo"]), []).append(
                            float(r[metric])
                        )
                demos = sorted({key[1] for key in scores})
                n = len({r["pair"] for r in rows if r[metric] != ""})
                idx = np.random.default_rng(919509).integers(
                    len(demos), size=(2000, len(demos))
                )
                for method, baseline in (
                    ("geometry", "raw"),
                    ("response", "geometry"),
                    ("response", "raw"),
                ):
                    a, b = [
                        np.array([np.mean(scores[m, d]) for d in demos])
                        for m in (method, baseline)
                    ]
                    diff = a - b
                    lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
                    w.writerow(
                        [
                            size,
                            method,
                            baseline,
                            metric,
                            len(seeds),
                            n,
                            len(demos),
                            a.mean(),
                            b.mean(),
                            diff.mean(),
                            lo,
                            hi,
                        ]
                    )


def main():
    dev = get("development", "raw")
    raw = get("reward_test", "raw")
    splits = json.loads((root / "manifests/splits.json").read_text())
    for pairs, split in [(dev, "development"), (raw, "reward_test")]:
        if len(pairs) != 64 or {r["demo"] for r in pairs.values()} != set(
            splits[split]
        ):
            raise ValueError(f"Incomplete {split} pairs: {len(pairs)}")
    cutoff = float(np.quantile([float(r["ref_norm"]) for r in dev.values()], 0.1))
    with (
        (out / "response_pairs.csv").open("w") as pf,
        (out / "response_summary.csv").open("w") as sf,
    ):
        detail = csv.writer(pf, lineterminator="\n")
        summary = csv.writer(sf, lineterminator="\n")
        detail.writerow(
            [
                "size",
                "seed",
                "method",
                "demo",
                "pair",
                "policy_seed",
                "amplitude",
                "ref_norm",
                "pred_norm",
                "dot",
                "direction_evaluable",
                "direction_correct",
                "magnitude_abs_error",
            ]
        )
        summary.writerow(
            [
                "size",
                "seed",
                "method",
                "demos",
                "pairs",
                "dev_threshold",
                "near_zero",
                "correct",
                "evaluable",
                "direction_rate",
                "mean_magnitude_abs_error",
                "delta_direction_vs_geometry",
                "delta_magnitude_vs_geometry",
            ]
        )
        for size in ("low", "high"):
            for seed in (11, 23, 37):
                geom = get("reward_test", f"scratch-geometry-{size}-{seed}")
                response = get("reward_test", f"scratch-response-{size}-{seed}")
                if set(raw) != set(geom) or set(raw) != set(response):
                    continue
                summaries = {}
                for name, arm in [
                    ("raw", raw),
                    ("geometry", geom),
                    ("response", response),
                ]:
                    hits = []
                    errors = []
                    for key, reference in sorted(raw.items()):
                        r = arm[key]
                        assert (
                            r["policy_seed"] == reference["policy_seed"]
                            and r["demo"] == reference["demo"]
                        )
                        np.testing.assert_allclose(
                            [float(r[k]) for k in ("ref_x", "ref_y", "ref_z")],
                            [float(reference[k]) for k in ("ref_x", "ref_y", "ref_z")],
                            atol=1e-5,
                        )
                        valid = float(reference["ref_norm"]) > cutoff
                        correct = float(r["dot"]) > 0
                        if valid:
                            hits.append(correct)
                        error = float(r["magnitude_error"])
                        errors.append(error)
                        detail.writerow(
                            [
                                size,
                                seed,
                                name,
                                r["demo"],
                                key,
                                r["policy_seed"],
                                r["amplitude"],
                                reference["ref_norm"],
                                r["pred_norm"],
                                r["dot"],
                                int(valid),
                                int(correct) if valid else "",
                                error,
                            ]
                        )
                    summaries[name] = (
                        sum(hits),
                        len(hits),
                        float(np.mean(hits)),
                        float(np.mean(errors)),
                    )
                for name, (win, n, rate, err) in summaries.items():
                    summary.writerow(
                        [
                            size,
                            seed,
                            name,
                            32,
                            64,
                            cutoff,
                            64 - n,
                            win,
                            n,
                            rate,
                            err,
                            rate - summaries["geometry"][2],
                            err - summaries["geometry"][3],
                        ]
                    )


if __name__ == "__main__":
    main()
    paired_intervals()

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

"""Independently verify published simulation tables from saved run records."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm

root = Path(__file__).resolve().parent
metrics = root / "metrics"
progress = root / "progress"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(out):
    checked = []

    def check(table, row, fields):
        for key, value in fields.items():
            if isinstance(value, str):
                assert row[key] == value, (table, key, row[key], value)
            else:
                np.testing.assert_allclose(
                    float(row[key]),
                    value,
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"{table} {key}",
                )
        checked.append(
            [
                table,
                row.get("run_id", row.get("method", "")),
                row.get("demo", ""),
                len(fields),
            ]
        )

    # All simulator branches in this particular release ended in failure.
    sim = read(metrics / "branches-sim.csv")
    assert len(sim) == len({(r["demo"], r["side"], r["rep"]) for r in sim}) == 6400
    assert all(float(r["value"]) == 0 for r in sim)
    predictions = defaultdict(dict)
    for method in ("raw", "full"):
        for r in read(metrics / f"branches-{method}.csv"):
            predictions[method, r["demo"]][int(r["side"])] = float(r["value"])
    counts = defaultdict(int)
    for r in read(progress / "table_I.csv"):
        name = r["demo"]
        method = r["method"]
        branches = [s for s in sim if s["demo"] == name]
        assert all(sum(s["side"] == str(i) for s in branches) == 32 for i in (0, 1))
        with np.load(root / f"boundaries/{name}.npz") as z:
            estimate = (
                float(z["terminal_score"] - z["critic"])
                if method == "terminal-minus-SFT-critic"
                else predictions[method, name][1] - predictions[method, name][0]
            )
            upper = norm.ppf(0.975) ** 2 / (32 + norm.ppf(0.975) ** 2)
            check(
                "I",
                r,
                {
                    "step": int(z["before"]),
                    "episode_success": int(z["success"]),
                    "estimate": estimate,
                    "sign": np.sign(estimate),
                    "before_n": 32,
                    "after_n": 32,
                    "before_wins": 0,
                    "after_wins": 0,
                    "reference_delta": 0,
                    "reference_low": -upper,
                    "reference_high": upper,
                    "reference_label": "uncertain",
                },
            )
        counts[method] += 1
    for r in read(progress / "table_I_counts.csv"):
        check(
            "I_counts",
            r,
            {
                k: (
                    counts[r["method"]]
                    if k in ("reference_complete_n", "uncertain_n")
                    else 0
                )
                for k in r
                if k != "method"
            },
        )

    def episodes(name):
        return sorted(
            (
                json.loads(p.read_text())
                for p in (metrics / "eval" / name).glob("*.json")
            ),
            key=lambda r: r["demo"],
        )

    base = episodes("sft")
    for mode in ("equal_updates", "equal_wan"):
        for r in read(progress / f"table_II_{mode}.csv"):
            name = r["run_id"]
            group = episodes(name)
            assert [
                (v["demo"], v["seed"], v["initial_state_sha256"]) for v in group
            ] == [(v["demo"], v["seed"], v["initial_state_sha256"]) for v in base]
            n = len(group)
            wins = sum(v["success"] for v in group)
            assert wins == 0 and not any(v["success"] for v in base)
            t = (
                {}
                if name == "sft"
                else json.loads(
                    (metrics / f"{name}.jsonl").read_text().splitlines()[-1]
                )
            )
            check(
                "II_" + mode,
                r,
                {
                    "episodes": n,
                    "successes": wins,
                    "timeouts": sum(v["timeout"] for v in group),
                    "success_rate": 0,
                    "lower_95": 0,
                    "upper_95": beta.ppf(0.975, 1, n),
                    "Wan_calls": t.get("wan_calls", 0),
                    "optimizer_updates": t.get("optimizer_updates", 0),
                    "train_wall_GPU_hours": t.get("elapsed_seconds", 0) / 3600,
                    "paired_delta_vs_SFT": 0,
                    "paired_low": 0,
                    "paired_high": 0,
                },
            )
        for r in read(progress / f"table_II_three_seeds_{mode}.csv"):
            for seed in (11, 23, 37):
                group = episodes(f"{r['method']}-s{seed}")
                assert len(group) == 100 and all(not e["success"] for e in group)
            check(
                "II_three_" + mode,
                r,
                {
                    k: 3
                    if k == "training_seeds"
                    else 100
                    if k == "shared_layouts"
                    else 0
                    for k in r
                    if k != "method"
                },
            )

    cutoff = np.quantile(
        [
            float(read(p)[0]["ref_norm"])
            for p in (metrics / "response-development").glob("*-raw.csv")
        ],
        0.1,
    )
    groups = defaultdict(lambda: defaultdict(list))
    for p in (metrics / "image-reward_test").glob("*.csv"):
        for r in read(p):
            for kind in ("all-eight", "endpoint"):
                if kind == "endpoint" and int(r["step"]) != 8:
                    continue
                for metric in ("hand_mae", "peg_mae", "pixel_mae"):
                    groups[r["method"], kind, "all", metric][r["demo"]].append(
                        float(r[metric])
                    )
    for p in (metrics / "response-reward_test").glob("*.csv"):
        r = read(p)[0]
        a, b = (
            np.array([float(r[prefix + c]) for c in "xyz"])
            for prefix in ("ref_", "pred_")
        )
        near = float(r["ref_norm"]) <= cutoff
        for amp in ("all", r["amplitude"]):
            for metric, v in [
                ("smooth_l1", float(r["smooth_l1"])),
                ("magnitude_error", float(r["magnitude_error"])),
                ("direction_agreement", a @ b > 0),
                ("near_zero_fraction", near),
            ]:
                if metric == "direction_agreement" and near:
                    continue
                groups[r["method"], "paired-response", amp, metric][r["demo"]].append(v)
    for r in read(progress / "table_III.csv"):
        group = groups[
            tuple(r[k] for k in ("run_id", "readout", "amplitude", "metric"))
        ]
        means = np.array([np.mean(group[k]) for k in sorted(group)])
        n = len(means)
        idx = np.random.default_rng(919509).integers(n, size=(2000, n))
        lo, hi = np.quantile(means[idx].mean(axis=1), [0.025, 0.975])
        check(
            "III",
            r,
            {
                "independent_demos": n,
                "observations": sum(map(len, group.values())),
                "mean": means.mean(),
                "cluster_low": lo,
                "cluster_high": hi,
                "development_near_zero_cutoff": cutoff
                if r["metric"] in ("direction_agreement", "near_zero_fraction")
                else "NA",
            },
        )

    for path in sorted(progress.glob("table_*.tex")):
        if path.stem == "table_IV":
            continue
        with path.with_suffix(".csv").open() as f:
            expected = list(csv.reader(f))
        actual = [
            line[:-2].strip().replace(r"\_", "_").split(" & ")
            for line in path.read_text().splitlines()
            if line.endswith(chr(92) * 2)
        ]
        assert actual == expected, path
    with (out / "verified-table-rows.csv").open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["table", "method", "demo", "checked_fields"])
        w.writerows(checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    audit(output)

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

"""Build checkpoint-level tables and interval-aware action judgments from atomic records."""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

root = Path(__file__).resolve().parent
tab = root / "tables"
metrics = root / "metrics"


def read(p):
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def table(name, header, rows):
    p = tab / (name + ".csv")
    with p.with_suffix(".tmp").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    p.with_suffix(".tmp").replace(p)
    with p.with_suffix(".tex").open("w") as f:
        print(
            r"\begin{tabular}{" + "l" * len(header) + "}", r"\toprule", sep="\n", file=f
        )
        for row in [header, *rows]:
            print(" & ".join(str(x).replace("_", r"\_") for x in row) + r" \\", file=f)
        print(r"\bottomrule", r"\end{tabular}", sep="\n", file=f)


episodes = []
for p in sorted((metrics / "eval").glob("*/*.json")):
    episodes.append(json.loads(p.read_text()))
policies = sorted({r["run_id"] for r in episodes})
field = [
    "run_id",
    "episodes",
    "successes",
    "timeouts",
    "success_rate",
    "lower_95",
    "upper_95",
    "Wan_calls",
    "optimizer_updates",
    "train_wall_GPU_hours",
    "paired_delta_vs_SFT",
    "paired_low",
    "paired_high",
]
base = {r["demo"]: float(r["success"]) for r in episodes if r["run_id"] == "sft"}
curves = []
for mode in ("equal_updates", "equal_wan"):
    rows = []
    for policy in policies:
        group = [r for r in episodes if r["run_id"] == policy]
        if len(group) != 100:
            continue
        n = len(group)
        wins = sum(r["success"] for r in group)
        ci = binomtest(wins, n).proportion_ci()
        calls = updates = elapsed = 0
        if policy != "sft":
            rec = json.loads(
                (metrics / (policy + ".jsonl")).read_text().splitlines()[-1]
            )
            calls = rec["wan_calls"]
            updates = rec["optimizer_updates"]
            elapsed = rec["elapsed_seconds"] / 3600
            if (mode == "equal_wan" and calls != 2650) or (
                mode == "equal_updates" and updates != 2
            ):
                continue
        delta = [
            int(r["success"]) - base[r["demo"]] for r in group if r["demo"] in base
        ]
        interval = ["NA"] * 3
        if len(delta) == n:
            interval = [
                np.mean(delta),
                *np.quantile(
                    np.random.default_rng(459).choice(delta, (4000, n)).mean(1),
                    [0.025, 0.975],
                ),
            ]
        rows.append(
            [
                policy,
                n,
                wins,
                sum(r["timeout"] for r in group),
                wins / n,
                *ci,
                calls,
                updates,
                elapsed,
                *interval,
            ]
        )
        if policy != "sft":
            curves.append((policy, calls, elapsed, wins / n))
    table("table_II_" + mode, field, rows)
if curves:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for label, c, h, s in sorted(set(curves)):
        axes[0].scatter(c, s, label=label)
        axes[1].scatter(h, s)
    for ax, x in zip(axes, ["Measured Wan calls", "Shared-device training wall hours"]):
        ax.set(xlabel=x, ylabel="Independent Square success rate", ylim=(-0.02, 1.02))
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(root / "figures/policy-budget.png")
    plt.close(fig)
sim = read(metrics / "branches-sim.csv")
raw = read(metrics / "branches-raw.csv")
full = read(metrics / "branches-full.csv")
rows = []
boundaries = []
for p in sorted((root / "boundaries").glob("demo_*.npz")):
    if ".tmp." in p.name:
        continue
    with np.load(p) as z:
        k = int(z["before"])
        succ = int(z["success"])
        terminal = float(z["terminal_score"] - z["critic"])
        d = z["distance"]
        j = k // 8
        boundaries.append(
            {
                "demo": p.stem,
                "artifact": p.relative_to(root).as_posix(),
                "step": k,
                "deadline": 400,
                "episode_seed": int(z["episode_seed"]),
                "terminal_success": succ,
                "xy_distance_before": float(d[j]),
                "xy_distance_after": float(d[j + 1]),
                "later_min_xy_distance": float(min(d[j + 1 :])),
            }
        )

    def groups(data):
        return [
            [
                float(r["value"])
                for r in data
                if r["demo"] == p.stem and int(r["side"]) == s
            ]
            for s in (0, 1)
        ]

    x, y = groups(sim)
    if min(len(x), len(y)) != 32:
        continue
    pre, post = np.mean(x), np.mean(y)
    delta = post - pre
    ca, cb = [
        binomtest(int(sum(v)), len(v)).proportion_ci(method="wilson") for v in (x, y)
    ]
    lo = delta - math.hypot(post - cb.low, ca.high - pre)
    hi = delta + math.hypot(cb.high - post, pre - ca.low)
    status = "uncertain" if lo <= 0 <= hi else ("positive" if delta > 0 else "negative")
    for method, data in [
        ("terminal-minus-SFT-critic", None),
        ("raw", raw),
        ("full", full),
    ]:
        if data is None:
            est = terminal
        else:
            a, b = groups(data)
            if not a or not b:
                continue
            est = np.mean(b) - np.mean(a)
        rows.append(
            [
                p.stem,
                k,
                method,
                len(x),
                int(sum(x)),
                len(y),
                int(sum(y)),
                delta,
                lo,
                hi,
                status,
                est,
                int(np.sign(est)),
                succ,
            ]
        )
with (root / "manifests/boundaries.jsonl").open("w") as f:
    for rec in boundaries:
        print(json.dumps(rec), file=f)
table(
    "table_I",
    [
        "demo",
        "step",
        "method",
        "before_n",
        "before_wins",
        "after_n",
        "after_wins",
        "reference_delta",
        "reference_low",
        "reference_high",
        "reference_label",
        "estimate",
        "sign",
        "episode_success",
    ],
    rows,
)
iv = read(tab / "table_IV.csv")
if iv:
    table("table_IV", list(iv[0]), [list(r.values()) for r in iv])


def measured(split, family):
    directory = metrics / f"{family}-{split}"
    return [row for path in sorted(directory.glob("*.csv")) for row in read(path)]


def clustered(values):
    """Bootstrap equally weighted held-out demonstration means."""
    averages = np.array([np.mean(v) for _, v in sorted(values.items())])
    draws = np.random.default_rng(919509).choice(averages, (2000, len(averages)))
    lo, hi = np.quantile(draws.mean(1), [0.025, 0.975])
    return [len(averages), averages.mean(), lo, hi]


test_names = set(
    json.loads((root / "manifests/splits.json").read_text())["reward_test"]
)
images = measured("reward_test", "image")
responses = measured("reward_test", "response")
dev = [r for r in measured("development", "response") if r["method"] == "raw"]
threshold = None
if {r["demo"] for r in dev} == set(
    json.loads((root / "manifests/splits.json").read_text())["development"]
) and len(dev) == 64:
    threshold = float(np.quantile([float(r["ref_norm"]) for r in dev], 0.1))
summary = []
for arm in sorted({r["method"] for r in images + responses}):
    for frame in ("all-eight", "endpoint"):
        group = [
            r
            for r in images
            if r["method"] == arm and (frame == "all-eight" or r["step"] == "8")
        ]
        if {r["demo"] for r in group} != test_names or len(group) != len(
            test_names
        ) * 3 * (8 if frame == "all-eight" else 1):
            continue
        for metric in ("hand_mae", "peg_mae", "pixel_mae"):
            values = {
                name: [float(r[metric]) for r in group if r["demo"] == name]
                for name in test_names
            }
            summary.append(
                [arm, frame, "all", metric, len(group), "NA", *clustered(values)]
            )
    pairs = [r for r in responses if r["method"] == arm]
    if {r["demo"] for r in pairs} != test_names or len(pairs) != len(test_names) * 2:
        continue
    for amp in ("all", "0.25", "0.45"):
        group = [
            r for r in pairs if amp == "all" or float(r["amplitude"]) == float(amp)
        ]
        for metric in (
            "smooth_l1",
            "magnitude_error",
            "direction_agreement",
            "near_zero_fraction",
        ):
            values = {}
            for r in group:
                if metric in ("direction_agreement", "near_zero_fraction"):
                    if threshold is None:
                        continue
                    near = float(r["ref_norm"]) <= threshold
                    if metric == "direction_agreement" and near:
                        continue
                    value = (
                        float(r["dot"]) > 0 if metric == "direction_agreement" else near
                    )
                else:
                    value = float(r[metric])
                values.setdefault(r["demo"], []).append(value)
            if values:
                summary.append(
                    [
                        arm,
                        "paired-response",
                        amp,
                        metric,
                        sum(map(len, values.values())),
                        threshold
                        if metric in ("direction_agreement", "near_zero_fraction")
                        else "NA",
                        *clustered(values),
                    ]
                )
table(
    "table_III",
    [
        "run_id",
        "readout",
        "amplitude",
        "metric",
        "observations",
        "development_near_zero_cutoff",
        "independent_demos",
        "mean",
        "cluster_low",
        "cluster_high",
    ],
    summary,
)

# Each natural trajectory contributes a single preregistered boundary.
credit = read(tab / "table_I.csv")
stats = []
for arm in sorted({r["method"] for r in credit}):
    g = [r for r in credit if r["method"] == arm]
    pos = [r for r in g if r["reference_label"] == "positive"]
    neg = [r for r in g if r["reference_label"] == "negative"]
    recovered = [r for r in neg if int(r["episode_success"])]

    def signs(records, sign):
        return sum(int(r["sign"]) == sign for r in records)

    stats.append(
        [
            arm,
            len(g),
            len(g) - len(pos) - len(neg),
            len(neg),
            signs(neg, -1),
            signs(neg, 1),
            signs(neg, 0),
            len(pos),
            signs(pos, 1),
            signs(pos, -1),
            signs(pos, 0),
            len(recovered),
            len(recovered) - signs(recovered, -1),
        ]
    )
table(
    "table_I_counts",
    [
        "method",
        "reference_complete_n",
        "uncertain_n",
        "negative_n",
        "negative_correct",
        "negative_as_positive",
        "negative_as_zero",
        "positive_n",
        "positive_correct",
        "positive_as_negative",
        "positive_as_zero",
        "negative_then_success_n",
        "negative_then_success_errors",
    ],
    stats,
)
if credit:
    fig, ax = plt.subplots()
    for method in sorted({r["method"] for r in credit}):
        g = [r for r in credit if r["method"] == method]
        ax.scatter(
            [float(r["reference_delta"]) for r in g],
            [float(r["estimate"]) for r in g],
            label=method,
            alpha=0.7,
        )
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set(
        xlabel="Simulator success probability change", ylabel="Estimated action credit"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "figures/credit-scatter.png")
    plt.close(fig)

for mode in ("equal_updates", "equal_wan"):
    records = read(tab / f"table_II_{mode}.csv")
    arms = {r["run_id"].rsplit("-s", 1)[0] for r in records if r["run_id"] != "sft"}
    result = []
    for arm in sorted(arms):
        ids = [f"{arm}-s{seed}" for seed in (11, 23, 37)]
        if (
            not all(i in {r["run_id"] for r in records} for i in ids)
            or len(base) != 100
        ):
            continue
        layouts = sorted(base)
        outcomes = {(r["run_id"], r["demo"]): float(r["success"]) for r in episodes}
        rates = np.array([[outcomes[i, d] for d in layouts] for i in ids])
        deltas = rates - np.array([base[d] for d in layouts])
        rng = np.random.default_rng(11409)
        seed_idx = rng.integers(3, size=(4000, 3, 1))
        layout_idx = rng.integers(100, size=(4000, 1, 100))
        bounds = np.quantile(deltas[seed_idx, layout_idx].mean((1, 2)), [0.025, 0.975])
        result.append(
            [
                arm,
                3,
                100,
                rates.mean(),
                rates.mean(1).std(ddof=1),
                deltas.mean(),
                *bounds,
            ]
        )
    table(
        "table_II_three_seeds_" + mode,
        [
            "method",
            "training_seeds",
            "shared_layouts",
            "success_rate",
            "seed_sd",
            "paired_delta_vs_SFT",
            "crossed_bootstrap_low",
            "crossed_bootstrap_high",
        ],
        result,
    )

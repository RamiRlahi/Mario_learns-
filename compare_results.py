"""Compare evaluation summaries (random, DQN, SB3 PPO, PPO CNN, MarioMind ...) in one table and chart.

  python compare_results.py runs/*/evaluation/summary.json --output-dir results/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summaries", nargs="+", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("results/comparison"))
    args = p.parse_args()
    rows = []
    for path in args.summaries:
        s = json.loads(path.read_text())
        name = path.parent.parent.name
        for split in ["train", "val", "test"]:
            if split in s:
                rows.append({"run": name, "agent": s["agent"], "split": split, **s[split]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    runs = list(dict.fromkeys(r["run"] for r in rows))
    splits = [s for s in ["train", "val", "test"] if any(r["split"] == s for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    width = 0.8 / len(runs)
    for k, run in enumerate(runs):
        for ax, metric in zip(axes, ["mean_max_x", "completion_rate"]):
            vals = [next((r[metric] for r in rows if r["run"] == run and r["split"] == s), np.nan) for s in splits]
            ax.bar(np.arange(len(splits)) + k * width, vals, width, label=run)
    for ax, title in zip(axes, ["distance reached (mean max x)", "level completion rate"]):
        ax.set_xticks(np.arange(len(splits)) + 0.4 - width / 2, splits)
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "comparison.png", dpi=130)
    print(f"{'run':28s} {'split':5s} {'complete':>8s} {'distance':>9s}")
    for r in rows:
        print(f"{r['run']:28s} {r['split']:5s} {r['completion_rate']:8.0%} {r['mean_max_x']:9.0f}")
    print("saved", args.output_dir)


if __name__ == "__main__":
    main()

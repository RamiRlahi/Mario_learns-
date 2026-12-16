"""Aggregate evaluation summaries across model runs and seeds."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path, help="evaluation summary.json files")
    parser.add_argument("--output-dir", type=Path, default=Path("results/comparison"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    run_rows = []
    for path in args.summaries:
        summary = json.loads(path.read_text(encoding="utf-8"))
        label = summary.get("architecture") or summary.get("baseline") or path.parent.parent.name
        grouped[label].append(summary)
        run_rows.append(
            {
                "label": label,
                "summary_path": str(path),
                "episodes_evaluated": summary["episodes_evaluated"],
                "mean_return": summary["mean_return"],
                "std_return_within_run": summary["std_return"],
                "mean_max_x_position": summary["mean_max_x_position"],
                "completion_rate": summary["completion_rate"],
            }
        )

    rows = []
    for label, summaries in sorted(grouped.items()):
        seed_means = np.asarray([item["mean_return"] for item in summaries], dtype=np.float64)
        progress_means = np.asarray([item["mean_max_x_position"] for item in summaries], dtype=np.float64)
        completion_means = np.asarray([item["completion_rate"] for item in summaries], dtype=np.float64)
        rows.append(
            {
                "model": label,
                "independent_runs": len(summaries),
                "mean_return": float(seed_means.mean()),
                "std_across_runs": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0,
                "mean_max_x_position": float(progress_means.mean()),
                "completion_rate": float(completion_means.mean()),
            }
        )

    with (args.output_dir / "per_run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)
    with (args.output_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = [row["model"] for row in rows]
    means = [row["mean_return"] for row in rows]
    errors = [row["std_across_runs"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.bar(labels, means, yerr=errors, capsize=5, color=["#177e89", "#e07a5f", "#8a7db1"][: len(labels)])
    ax.set(title="Mario policy evaluation", ylabel="Mean episode return (mean +/- SD across runs)")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(args.output_dir / "mean_return_comparison.png", dpi=180)
    print(f"Saved comparison tables and plot to {args.output_dir}")
    for row in rows:
        print(
            f"{row['model']}: return={row['mean_return']:.1f} +/- {row['std_across_runs']:.1f}; "
            f"mean max x={row['mean_max_x_position']:.1f}; completion={row['completion_rate']:.0%}; "
            f"runs={row['independent_runs']}"
        )


if __name__ == "__main__":
    main()

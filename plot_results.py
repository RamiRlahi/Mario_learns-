"""Create a training curve from a run's episodes.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    csv_path = args.run_dir / "episodes.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No completed episodes found in {csv_path}")
    episodes = np.asarray([int(row["episode"]) for row in rows])
    returns = np.asarray([float(row["return"]) for row in rows])
    window = min(10, len(returns))
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.plot(episodes, returns, color="#a8b3c7", linewidth=1, label="Episode return")
    ax.plot(episodes[window - 1 :], smooth, color="#177e89", linewidth=2.2, label=f"Moving mean ({window})")
    ax.set(title="Mario DQN training progress", xlabel="Episode", ylabel="Undiscounted episode return")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    output = args.run_dir / "training_curve.png"
    fig.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

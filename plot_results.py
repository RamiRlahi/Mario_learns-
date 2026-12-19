"""Plot training curves (distance, return, completion, losses) for one or more runs.

  python plot_results.py runs/ppo_cnn runs/mariomind
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for run in args.runs:
        ep = pd.read_csv(run / "episodes.csv")
        flags = ep[ep["flag"].astype(str).str.lower().isin(["true", "1", "1.0"])]
        first = f"at agent step {int(flags['step'].min()):,}" if len(flags) else "not reached yet"
        print(f"{run.name}: first flag {first} ({len(flags)} flags in {len(ep)} episodes)")
        roll = lambda c: ep[c].astype(float).rolling(args.window, min_periods=1).mean()
        axes[0, 0].plot(ep.step, roll("max_x"), label=run.name)
        axes[0, 1].plot(ep.step, roll("return"), label=run.name)
        axes[1, 0].plot(ep.step, roll("flag"), label=run.name)
        upd = run / "updates.csv"
        if upd.exists():
            u = pd.read_csv(upd)
            axes[1, 1].plot(u.step, u.entropy, label=f"{run.name} entropy")
            if u.intrinsic.abs().sum() > 0:
                axes[1, 1].plot(u.step, u.intrinsic * 100, "--", label=f"{run.name} curiosity x100")
    for ax, t in zip(axes.ravel(), ["distance (max x)", "episode return", "completion rate",
                                    "policy entropy / curiosity"]):
        ax.set_title(t)
        ax.set_xlabel("agent steps")
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = args.output or (args.runs[0] / "training_curves.png")
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main()

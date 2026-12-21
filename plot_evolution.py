"""How the best model improved during training, compared with the SB3 PPO baseline.

  python plot_evolution.py                          -> docs/evolution.png (from the training logs in git)
  python plot_evolution.py --snapshots DIR          -> also docs/evolution_1-3.mp4

The graph shows the share of training games that reached the flag, per level, in windows of 100k steps.
The baseline's SB3 logs hold only the score of each game, so its flags are read from the score: a game that reaches
the flag scores at least the lowest score of any flag game of our runs on that level (1-3 was never finished).

The video plays 1-3 with four checkpoints saved during training (files <run>_<time>.pt in DIR, each with its step),
all with the same random seed, side by side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LEVELS = ["1-1", "1-2", "1-3"]
OURS, BASE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WINDOW = 100_000


def flag_rate(steps, flags, end):
    edges = np.arange(0, end + WINDOW, WINDOW)
    idx = np.digitize(steps, edges) - 1
    mids, rates = [], []
    for b in range(len(edges) - 1):
        hit = flags[idx == b]
        if len(hit):
            mids.append((edges[b] + edges[b + 1]) / 2)
            rates.append(100 * hit.mean())
    return np.array(mids), np.array(rates)


def ours(run):
    ep = pd.read_csv(Path("runs") / run / "episodes.csv")
    ep["flag"] = ep["flag"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return ep


def baseline(run, flag_score):
    """Episodes of the SB3 run with a global step: 8 games run side by side, so steps = 8 x the game's own steps."""
    rows = []
    files = sorted((Path("runs") / run).glob("monitor_*.monitor.csv"))
    for f in files:
        level = json.loads(f.open().readline()[1:])["env_id"].split("-", 1)[1].rsplit("-", 1)[0]
        m = pd.read_csv(f, skiprows=1)
        rows.append(pd.DataFrame({"level": level, "step": m["l"].cumsum() * len(files),
                                  "flag": m["r"] >= flag_score.get(level, np.inf)}))
    return pd.concat(rows)


def graph(run, base_run, out):
    ep = ours(run)
    # lowest score of a flag game on each level, in the baseline's units (reward / 15, see envs.py)
    flag_score = {lv: g.loc[g["flag"], "return"].min() / 15 - 1e-6 for lv, g in ep.groupby("level") if g["flag"].any()}
    base = baseline(base_run, flag_score)
    end = int(ep["step"].max())
    base = base[base["step"] <= end]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, level in zip(axes, LEVELS):
        for data, color, name in ((base, BASE, "SB3 PPO baseline"), (ep, OURS, "Our model")):
            d = data[data["level"] == level]
            x, y = flag_rate(d["step"].to_numpy(), d["flag"].to_numpy(), end)
            ax.plot(x / 1e6, y, color=color, lw=2, solid_capstyle="round", label=name)
            ax.annotate(f"{y[-1]:.0f}%", (x[-1] / 1e6, y[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=10)
        ax.set_title(f"Level {level}", color=INK, loc="left", fontsize=12)
        ax.set_xlim(0, end / 1e6 * 1.08)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("training steps (millions)", color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, length=0)
    axes[0].set_ylabel("games that reach the flag (%)", color=MUTED)
    axes[0].legend(loc="upper left", frameon=False, labelcolor=INK)
    fig.suptitle("Learning to finish levels: our model (CNN + curiosity + self-imitation) vs SB3 PPO",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    print("saved", out)
    for level in LEVELS:
        last = ep[(ep["level"] == level) & (ep["step"] > end - 500_000)]["flag"].mean()
        first = ep[(ep["level"] == level) & ep["flag"]]["step"].min()
        print(f"{level}: first flag at step {first:,.0f}, last 500k steps {100 * last:.0f}% of games")


def video(snapshots, run, out, level="1-3", stages=4, max_steps=3000):
    import cv2
    import torch

    from agents import load_agent
    from envs import make_env

    files = sorted(Path(snapshots).glob(f"{run}_*.pt"))
    steps = {f: torch.load(f, map_location="cpu", weights_only=False)["step"] for f in files}
    files.sort(key=steps.get)
    chosen = [files[round(i * (len(files) - 1) / (stages - 1))] for i in range(stages)]

    def play(path, seed):
        torch.manual_seed(seed)
        agent = load_agent(path, "cpu")
        agent.rng = np.random.default_rng(seed)
        env = make_env(level)
        obs, _ = env.reset(seed=seed)
        frames, info, done = [], {}, False
        while not done and len(frames) < max_steps:
            obs, _, term, trunc, info = env.step(agent.act(obs, greedy=False))
            done = term or trunc
            frames.append(env.get_wrapper_attr("raw_frame").copy())
        env.close()
        return frames, bool(info.get("ep_flag")), int(info.get("x_pos", 0))

    # one seed for all four players: the first one where the final model finishes the level
    seed = next(s for s in range(100) if play(chosen[-1], s)[1])
    games = [play(f, seed) for f in chosen]
    n = max(len(g[0]) for g in games)
    writer = None
    for t in range(n + 30):
        tiles = []
        for f, (frames, flag, x) in zip(chosen, games):
            img = cv2.resize(cv2.cvtColor(frames[min(t, len(frames) - 1)], cv2.COLOR_RGB2BGR), None, fx=2, fy=2,
                             interpolation=cv2.INTER_NEAREST)
            bar = np.full((44, img.shape[1], 3), 255, np.uint8)
            label = f"after {steps[f] / 1e6:.2f}M steps"
            if t >= len(frames) - 1:
                label += "   FLAG!" if flag else f"   fell at x {x}"
            cv2.putText(bar, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
            tiles.append(np.vstack([bar, img]))
        frame = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), 20, frame.shape[1::-1])
        writer.write(frame)
    writer.release()
    print("saved", out, f"(seed {seed}, {n} steps)", [(steps[f], g[1], g[2]) for f, g in zip(chosen, games)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="main_3levels")
    p.add_argument("--baseline", default="sb3_ppo")
    p.add_argument("--snapshots", default=None, help="folder of checkpoints saved during training, for the video")
    args = p.parse_args()
    graph(args.run, args.baseline, Path("docs/evolution.png"))
    if args.snapshots:
        video(args.snapshots, args.run, Path("docs/evolution_1-3.mp4"))


if __name__ == "__main__":
    main()

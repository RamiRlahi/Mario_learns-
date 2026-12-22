"""Evaluate a checkpoint (or the random agent) on the train / val / unseen-test levels.

  python evaluate.py --checkpoint runs/mariomind/checkpoints/best.pt --levels all --episodes 10
  python evaluate.py --checkpoint random --levels all
  python evaluate.py --checkpoint runs/sb3_ppo/model.zip --levels test
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from envs import LEVEL_TO_SPLIT, levels_for, make_env


def run_episodes(agent, levels, episodes, greedy=False, seed=1000, history=None, max_steps=3000):
    """Play `episodes` episodes per level. Returns one dict per episode."""
    rows = []
    for level in levels:
        env = make_env(level, history=history or agent.history, max_steps=max_steps, obs=agent.obs)
        for ep in range(episodes):
            obs, info = env.reset(seed=seed + ep)
            done, t0 = False, time.time()
            while not done:
                obs, _, term, trunc, info = env.step(agent.act(obs, greedy))
                done = term or trunc
            rows.append({"agent": agent.name, "level": level, "split": LEVEL_TO_SPLIT.get(level, "-"),
                         "episode": ep, "return": info["ep_return"], "max_x": info["ep_max_x"],
                         "flag": info["ep_flag"], "length": info["ep_len"], "stuck": info.get("stuck", False),
                         "steps_per_sec": round(info["ep_len"] / max(1e-6, time.time() - t0), 1)})
        env.close()
    return rows


def summarize(rows):
    out = {}
    for key in ["train", "val", "test", "all"]:
        sel = [r for r in rows if key == "all" or r["split"] == key]
        if sel:
            out[key] = {"episodes": len(sel),
                        "completion_rate": float(np.mean([r["flag"] for r in sel])),
                        "mean_max_x": float(np.mean([r["max_x"] for r in sel])),
                        "std_max_x": float(np.std([r["max_x"] for r in sel])),
                        "mean_return": float(np.mean([r["return"] for r in sel]))}
    per_level = {}
    for level in dict.fromkeys(r["level"] for r in rows):
        sel = [r for r in rows if r["level"] == level]
        per_level[level] = {"completion_rate": float(np.mean([r["flag"] for r in sel])),
                            "mean_max_x": float(np.mean([r["max_x"] for r in sel]))}
    out["per_level"] = per_level
    return out


def main():
    from agents import load_agent

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="random", help='.pt, SB3 .zip, or "random"')
    p.add_argument("--levels", default="all", help="train / val / test / all / comma list")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--greedy", action="store_true", help="argmax actions (default: sample from the policy)")
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args()

    agent = load_agent(args.checkpoint, args.device)
    rows = run_episodes(agent, levels_for(args.levels), args.episodes, args.greedy, args.seed)
    summary = {"agent": agent.name, "checkpoint": str(args.checkpoint), "greedy": args.greedy, **summarize(rows)}
    if args.output_dir:
        out = args.output_dir
    elif args.checkpoint == "random":
        out = Path("runs/random/evaluation")
    else:
        ck = Path(args.checkpoint)
        out = (ck.parent.parent if ck.parent.name == "checkpoints" else ck.parent) / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for split in ["train", "val", "test"]:
        if split in summary:
            s = summary[split]
            print(f"{split:5s}: completion {s['completion_rate']:.0%}  distance {s['mean_max_x']:.0f}"
                  f" +/- {s['std_max_x']:.0f}  return {s['mean_return']:.0f}")
    print("saved", out / "summary.json")


if __name__ == "__main__":
    main()

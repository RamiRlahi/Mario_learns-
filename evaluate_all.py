"""Evaluate every finished run on all 7 levels and write one comparison table.

  python evaluate_all.py --episodes 20

1. Where a run has both best.pt and last.pt, play 1-4 (validation) with each and keep the better one.
2. Play all levels with the chosen checkpoint, always from the real start of the level.
Writes runs/<name>/evaluation/ (same files as evaluate.py) and results/evaluation.csv.

`--use last` skips step 1, plays the final checkpoint of every run and writes only results/evaluation_last.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from agents import load_agent
from envs import levels_for
from evaluate import run_episodes, summarize

RUNS = ["random", "dqn", "sb3_ppo", "sb3_ppo_long", "ppo_cnn", "ppo_cnn_icm", "ppo_transformer", "mariomind_v2",
        "ppo_transformer_g98", "ppo_transformer_g98_death", "mariomind_v2_practice", "ppo_cnn_icm_practice",
        "ppo_cnn_icm_explore", "ppo_cnn_1-1", "main_3levels", "many_11levels"]


def checkpoints(run):
    if run == "random":
        return ["random"]
    folder = Path("runs") / run
    if (folder / "model.zip").exists():
        return [str(folder / "model.zip")]
    return [str(folder / "checkpoints" / f"{name}.pt") for name in ("best", "last")
            if (folder / "checkpoints" / f"{name}.pt").exists()]


def play(job):
    run, checkpoint, level, episodes, stage = job
    torch.set_num_threads(1)
    seed = zlib.crc32(f"{run} {checkpoint} {level} {stage}".encode())
    torch.manual_seed(seed)
    agent = load_agent(checkpoint, "cpu")
    agent.name, agent.rng = run, np.random.default_rng(seed)
    return run, checkpoint, run_episodes(agent, [level], episodes, greedy=False, seed=seed % 100_000)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--use", choices=("select", "last"), default="select")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    levels = levels_for("all")
    with Pool(args.workers) as pool:
        jobs = [(run, c, "1-4", args.episodes, "select") for run in RUNS
                if args.use == "select" and len(checkpoints(run)) > 1
                for c in checkpoints(run)]
        score = {}
        for run, c, rows in pool.imap_unordered(play, jobs, chunksize=1):
            s = summarize(rows)["val"]
            score[c] = (s["completion_rate"], s["mean_max_x"])
        if args.use == "last":
            chosen = {run: checkpoints(run)[-1] for run in RUNS}
        else:
            chosen = {run: max(checkpoints(run), key=lambda c: score.get(c, (0, 0))) for run in RUNS}
        for run in RUNS:
            print(run, "->", Path(chosen[run]).name, {Path(c).stem: score.get(c) for c in checkpoints(run)}, flush=True)

        rows_of = {run: [] for run in RUNS}
        jobs = [(run, chosen[run], level, args.episodes, "final") for level in levels for run in RUNS]
        for n, (run, _, rows) in enumerate(pool.imap_unordered(play, jobs, chunksize=1), 1):
            rows_of[run] += rows
            print(f"{n}/{len(jobs)} {run} {rows[0]['level']} flags {sum(r['flag'] for r in rows)}/{len(rows)}", flush=True)

    table = []
    for run, rows in rows_of.items():
        rows.sort(key=lambda r: (levels.index(r["level"]), r["episode"]))
        summary = {"agent": run, "checkpoint": chosen[run], "greedy": False, **summarize(rows)}
        if args.use == "select":
            out = Path("runs") / run / "evaluation"
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "episodes.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
        line = {"run": run, "checkpoint": Path(chosen[run]).name}
        for level in levels:
            s = summary["per_level"][level]
            line[f"{level} flag"], line[f"{level} distance"] = round(s["completion_rate"], 3), round(s["mean_max_x"])
        table.append(line)
    Path("results").mkdir(exist_ok=True)
    target = "results/evaluation.csv" if args.use == "select" else "results/evaluation_last.csv"
    with open(target, "w", newline="") as f:
        writer = csv.DictWriter(f, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("saved", target)


if __name__ == "__main__":
    main()

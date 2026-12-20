"""Record the button presses that lead to each hard spot, for `train_ppo.py --practice-prob`.

  python make_practice_starts.py      (writes practice_starts.json)

Trained models play the level; from each game that gets past `reach`, we keep the actions up to the spot. Training
then starts some games from a point where x is between `x_from` and `x_to` (see envs.PracticeStart).
"""

from __future__ import annotations

import json

import torch

from agents import load_agent
from envs import PRACTICE_FILE, make_env

# level, spot, x_from, x_to, reach, model that gets there
SPOTS = [
    ("1-3", "first tall platform", 440, 600, 1200, "mariomind_v2"),
    ("1-3", "later tall platform", 970, 1170, 1200, "mariomind_v2"),
    ("1-2", "dead-end alcove", 840, 950, 2600, "ppo_cnn_icm"),
    ("1-2", "exit pipe", 2555, 2673, 2660, "ppo_cnn_icm"),
]
GAMES_PER_SPOT = 8


def record(level, spot, x_from, x_to, reach, run):
    agent = load_agent(f"runs/{run}/checkpoints/last.pt", "cpu")
    env, starts = make_env(level, history=agent.history), []
    while len(starts) < GAMES_PER_SPOT:
        obs, _ = env.reset()
        actions, xs, done = [], [], False
        while not done:
            actions.append(agent.act(obs, greedy=False))
            obs, _, terminated, truncated, info = env.step(actions[-1])
            xs.append(info["x_pos"])
            done = terminated or truncated
        first = next((i for i, x in enumerate(xs) if x >= x_from), None)
        last = next((i for i, x in enumerate(xs) if x > x_to), len(xs))
        if max(xs) >= reach and first is not None and last > first:
            last = min(last, first + 40)  # do not save a long stay in one place
            starts.append({"spot": spot, "first": first + 1, "actions": actions[:last]})
    env.close()
    return starts


def main():
    torch.manual_seed(495)
    out = {}
    for level, spot, *rest in SPOTS:
        out.setdefault(level, []).extend(record(level, spot, *rest))
        print(level, spot, "done")
    PRACTICE_FILE.write_text(json.dumps(out))


if __name__ == "__main__":
    main()

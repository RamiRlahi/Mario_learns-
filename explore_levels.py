"""Find paths to the flag on the training levels (step 1 of Go-Explore), for `train_ppo.py --practice-prob`.

  python explore_levels.py      (writes explored_starts.json, about 1 minute)

Ecoffet et al., "First return, then explore", Nature 2021: remember every new place, go back to one, try random
buttons from there. No neural network is involved. The result is a recorded list of buttons, not a trained agent;
training then starts some games from points along these paths (step 2, as in Salimans & Chen 2018).

Only training levels are allowed: using 1-4 or the test levels would leak them into training.
"""

from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from envs import ACTIONS, SPLITS, MaxAndSkip, make_env

OUT = Path(__file__).resolve().parent / "explored_starts.json"
PATHS_PER_LEVEL = 4
CELL = 24            # two positions in the same 24x24-pixel cell count as the same place
TRY_STEPS = 40       # random decisions per attempt
TIME_LIMIT = 300     # seconds per path
PROBS = [.05, .2, .2, .2, .25, .03, .07]  # NOOP, right, right+A, right+B, right+A+B, A, left


def place(info):
    return int(info["area"]), int(info["x_pos"]) // CELL, int(info["y_pos"]) // CELL


def find_path(job):
    """Return (level, actions) for one path to the flag, or (level, None) if time runs out."""
    level, seed = job
    rng = np.random.default_rng(seed)
    env = make_env(level)
    env.reset()
    game, frames = env.unwrapped, env
    while not isinstance(frames, MaxAndSkip):
        frames = frames.env
    frames = frames.env  # one emulator frame per step
    known = {place(game._get_info()): (game.dump_state(), [])}  # place -> (state, actions that lead there)
    start = time.time()
    while time.time() - start < TIME_LIMIT:
        places = sorted(known, key=lambda p: (len(known[p][1]) > 0, p[1]))
        if rng.random() < 0.7:  # mostly the farthest places, sometimes any place
            choice = places[-1 - min(len(places) - 1, int(rng.exponential(12)))]
        else:
            choice = places[rng.integers(len(places))]
        state, path = known[choice]
        game.load_state(state)
        game._did_reset()
        path, hold = list(path), 0
        for _ in range(TRY_STEPS):
            if hold == 0:
                action, hold = int(rng.choice(len(ACTIONS), p=PROBS)), int(rng.integers(1, 9))
            hold -= 1
            path.append(action)
            for _ in range(4):
                _, _, terminated, _, info = frames.step(action)
                if info["flag_get"]:
                    env.close()
                    return level, path
                dead = terminated or info["is_dying"] or info["is_dead"] or info["life"] < 2
                if dead:
                    break
            if dead:
                break
            here = place(info)
            if here not in known or len(path) < len(known[here][1]):
                known[here] = (game.dump_state(), list(path))
    env.close()
    return level, None


def reaches_flag(level, actions):
    """Replay the buttons in the normal game."""
    env = make_env(level, patience=0)
    env.reset()
    for action in actions:
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    env.close()
    return bool(info["flag_get"])


def main():
    jobs = [(level, seed) for seed in range(PATHS_PER_LEVEL) for level in SPLITS["train"]]
    out = {}
    with Pool(8) as pool:
        for level, actions in pool.imap_unordered(find_path, jobs):
            if actions is None or not reaches_flag(level, actions):
                print(level, "no path found")
                continue
            paths = out.setdefault(level, [])
            # drop the last moves: a game must not start on the flag itself
            paths.append({"spot": f"path {len(paths) + 1}", "first": 1, "actions": actions[:-5]})
            print(level, f"path with {len(actions)} moves, reaches the flag when replayed")
    OUT.write_text(json.dumps(dict(sorted(out.items()))))


if __name__ == "__main__":
    main()

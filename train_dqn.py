"""DQN baseline (PyTorch, Double DQN, uint8 replay) on the same environment pipeline.

  python train_dqn.py --steps 3000000 --run-name dqn
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agents import Agent, save_checkpoint
from envs import ACTIONS, levels_for, make_env
from evaluate import run_episodes
from networks import QNetwork, count_parameters, pick_device, set_seed


class Replay:
    """Stores each observation once; s' is the next slot unless the episode ended there."""

    def __init__(self, capacity, obs_shape, device):
        self.capacity, self.device = capacity, device
        self.obs = np.zeros((capacity, *obs_shape), np.uint8)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.term = np.zeros(capacity, np.float32)
        self.end = np.zeros(capacity, bool)
        self.final = {}  # slot -> last observation of an episode
        self.ptr, self.size = 0, 0

    def add(self, obs, action, reward, terminated, done, next_obs):
        i = self.ptr
        self.final.pop(i, None)
        self.obs[i], self.act[i], self.rew[i], self.term[i], self.end[i] = obs, action, reward, terminated, done
        if done:
            self.final[i] = next_obs
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        newest = (self.ptr - 1) % self.capacity
        idx = np.random.randint(0, self.size, n * 2)
        idx = idx[(idx != newest) | self.end[idx]][:n]  # newest non-terminal slot has no s' yet
        nxt = np.stack([self.final[i] if self.end[i] else self.obs[(i + 1) % self.capacity] for i in idx])
        t = lambda x: torch.as_tensor(x, device=self.device)
        return t(self.obs[idx]), t(self.act[idx]), t(self.rew[idx]), t(self.term[idx]), t(nxt)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", default="train")
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--buffer", type=int, default=50_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--warmup", type=int, default=10_000)
    p.add_argument("--train-every", type=int, default=4)
    p.add_argument("--target-every", type=int, default=10_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--eps-final", type=float, default=0.05)
    p.add_argument("--eps-fraction", type=float, default=0.3)
    p.add_argument("--val-every", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=495)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    run_dir = Path("runs") / (args.run_name or f"dqn_s{args.seed}")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    levels = levels_for(args.levels)
    envs = {lv: make_env(lv) for lv in levels}
    q, target = QNetwork(len(ACTIONS)).to(device), QNetwork(len(ACTIONS)).to(device)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr, eps=1.5e-4)
    replay = Replay(args.buffer, envs[levels[0]].observation_space.shape, device)
    config = {**vars(args), "levels": levels, "parameters": count_parameters(q), "history": 4}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"DQN params={config['parameters']:,} device={device} replay={replay.obs.nbytes / 1e9:.1f} GB")

    log_file = open(run_dir / "episodes.csv", "w", newline="")
    log = csv.DictWriter(log_file, ["step", "level", "return", "max_x", "flag", "length", "loss"])
    log.writeheader()
    ep_count, level = 0, levels[0]
    env = envs[level]
    obs, _ = env.reset(seed=args.seed)
    losses, best_val, t0 = [], -1.0, time.time()
    for step in range(1, args.steps + 1):
        eps = max(args.eps_final, 1 - (1 - args.eps_final) * step / (args.eps_fraction * args.steps))
        if np.random.rand() < eps:
            action = np.random.randint(len(ACTIONS))
        else:
            with torch.no_grad():
                action = int(q(torch.as_tensor(obs[None], device=device)).argmax())
        next_obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        replay.add(obs, action, reward, term, done, next_obs)
        obs = next_obs
        if done:
            log.writerow({"step": step, "level": level, "return": info["ep_return"], "max_x": info["ep_max_x"],
                          "flag": info["ep_flag"], "length": info["ep_len"],
                          "loss": round(float(np.mean(losses[-100:])), 5) if losses else ""})
            ep_count += 1
            level = levels[ep_count % len(levels)]
            env = envs[level]
            obs, _ = env.reset()
        if step > args.warmup and step % args.train_every == 0:
            s, a, r, d, s2 = replay.sample(args.batch)
            with torch.no_grad():  # Double DQN: online net picks, target net evaluates
                best = q(s2).argmax(1, keepdim=True)
                y = r + args.gamma * (1 - d) * target(s2).gather(1, best).squeeze(1)
            loss = F.smooth_l1_loss(q(s).gather(1, a[:, None]).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
            losses.append(float(loss))
        if step % args.target_every == 0:
            target.load_state_dict(q.state_dict())
        if step % args.val_every == 0 or step == args.steps:
            agent = Agent("dqn", "dqn", q.eval(), history=4, device=device)
            val = run_episodes(agent, levels_for("val"), 2, greedy=True, seed=10_000)
            q.train()
            val_x = float(np.mean([r["max_x"] for r in val]))
            if val_x > best_val:
                best_val = val_x
                save_checkpoint(run_dir / "checkpoints" / "best.pt", "dqn", q, config, step)
            save_checkpoint(run_dir / "checkpoints" / "last.pt", "dqn", q, config, step)
            log_file.flush()
            print(f"step {step:,} eps {eps:.2f} sps {step / (time.time() - t0):.0f} val_x {val_x:.0f}", flush=True)
    log_file.close()
    (run_dir / "training_summary.json").write_text(json.dumps({"steps": args.steps, "best_val_max_x": best_val}))


if __name__ == "__main__":
    main()

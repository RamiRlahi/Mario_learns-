"""Train MarioMind: PPO actor-critic (CNN or 16-frame Transformer), optionally with ICM curiosity.

Examples
  python train_ppo.py --arch cnn --steps 3000000 --run-name ppo_cnn
  python train_ppo.py --arch transformer --icm --steps 3000000 --run-name mariomind
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents import Agent, save_checkpoint
from envs import ACTIONS, final_observations, finished_episodes, levels_for, make_vec_env
from evaluate import run_episodes
from networks import ICM, build_policy, count_parameters, pick_device, set_seed

CHECK = bool(os.environ.get("MARIO_CHECK"))  # debug: verify the frame bank against real observations


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=("cnn", "transformer"), default="transformer")
    p.add_argument("--history", type=int, default=None, help="frames seen by the model (cnn 4, transformer 16)")
    p.add_argument("--icm", action="store_true", help="add the curiosity bonus")
    p.add_argument("--levels", default="train", help='"train" (1-1,1-2,1-3) or a comma list such as "1-1"')
    p.add_argument("--val-levels", default="val")
    p.add_argument("--steps", type=int, default=3_000_000, help="agent steps (all envs together)")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128, help="steps per env per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.05, help="stop the epoch loop early above this KL")
    p.add_argument("--icm-eta", type=float, default=0.05, help="average curiosity bonus per step")
    p.add_argument("--icm-beta", type=float, default=0.2)
    p.add_argument("--icm-lr", type=float, default=1e-4)
    p.add_argument("--val-every", type=int, default=50, help="updates between validation runs (0 = off)")
    p.add_argument("--val-episodes", type=int, default=2)
    p.add_argument("--save-every", type=int, default=25, help="updates between checkpoints")
    p.add_argument("--seed", type=int, default=495)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    p.add_argument("--sync", action="store_true", help="run envs in-process (debugging)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", type=Path, default=None, help="checkpoint to continue from")
    p.add_argument("--finetune", type=Path, default=None,
                   help="start from these weights with a fresh schedule (e.g. specialise on one level)")
    p.add_argument("--flag-bonus", type=float, default=0.0, help="extra game-reward units for the flag")
    p.add_argument("--step-penalty", type=float, default=0.0, help="game-reward units lost per agent step")
    p.add_argument("--mix-levels", action="store_true",
                   help="every env can play every training level (needed for --prioritize)")
    p.add_argument("--prioritize", action="store_true",
                   help="sample levels the model is worst at more often (needs --mix-levels)")
    p.add_argument("--obs", choices=["pixels", "tiles"], default="pixels",
                   help="pixels = grayscale frames; tiles = MarI/O-style tile view read from game RAM")
    p.add_argument("--savestate-prob", type=float, default=0.0,
                   help="chance an episode starts from a remembered mid-level state (0 = off, try 0.5)")
    p.add_argument("--sticky", type=float, default=0.0, help="chance an emulator frame repeats the last action")
    p.add_argument("--noop-max", type=int, default=0, help="random 0..N no-op steps at the start of each episode")
    p.add_argument("--aug-coef", type=float, default=0.0,
                   help="DrAC regulariser: keep policy/value the same on shifted, re-lit frames (0 = off, try 0.1)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (0 = plain Adam)")
    p.add_argument("--patience", type=int, default=150, help="end the episode after this many steps without progress")
    return p.parse_args()


def compute_gae(rewards, values, next_values, terminated, episode_end, gamma, lam):
    """GAE over a (T, N) rollout. `next_values` is V(s_{t+1}) of the *true* next state.

    Truncated episodes are bootstrapped with V(final obs); terminated ones with 0. The trace is cut at
    every episode end so advantages never leak across an auto-reset.
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        not_term = 1.0 - terminated[t]
        delta = rewards[t] + gamma * next_values[t] * not_term - values[t]
        gae = delta + gamma * lam * gae * (1.0 - episode_end[t])
        adv[t] = gae
    return adv, adv + values


def augment(frames: torch.Tensor, max_shift: int = 4) -> torch.Tensor:
    """Random translation (up to max_shift px) and brightness/contrast jitter, one draw per leading item;
    all frames of an item get the same change so motion stays consistent. uint8 in, float 0..255 out."""
    lead, (h, w) = frames.shape[:-2], frames.shape[-2:]
    x = frames.reshape(lead[0], -1, h, w).float()
    b = x.shape[0]
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, :, 2] = (torch.randint(-max_shift, max_shift + 1, (b, 2), device=x.device) * 2 / h).float()
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="nearest", padding_mode="border", align_corners=False)
    contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    bright = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-20, 20)
    x = ((x - 128) * contrast + 128 + bright).clamp(0, 255)
    return x.reshape(*lead, h, w)


def level_weights(levels, hist, best):
    """More weight to levels with a low success score (flag rate and relative distance); unplayed levels
    count as hard. A floor keeps every level in the mix so nothing already learned is forgotten."""
    w = []
    for lv in levels:
        if not hist[lv]:
            w.append(1.0)
            continue
        flags = np.mean([f for f, _ in hist[lv]])
        dist = np.mean([x for _, x in hist[lv]]) / best[lv]
        w.append(1.0 - (0.7 * flags + 0.3 * dist) + 0.15)
    return np.asarray(w)


def minibatches(T, N, size, by_env, device):
    """Yield (flat sample indices, env ids). Sequence models take whole env rollouts per minibatch."""
    if not by_env:
        for mb in torch.randperm(T * N, device=device).split(size):
            yield mb, None
        return
    per = max(1, size // T)
    for env_ids in torch.randperm(N, device=device).split(per):
        flat = (torch.arange(T, device=device)[:, None] * N + env_ids[None, :]).reshape(-1)
        yield flat, env_ids


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    history = args.history or (16 if args.arch == "transformer" else 4)
    run_name = args.run_name or f"ppo_{args.arch}{'_icm' if args.icm else ''}_s{args.seed}"
    run_dir = Path("runs") / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True  # faster on RTX GPUs

    levels = levels_for(args.levels)
    envs = make_vec_env(levels, args.num_envs, asynchronous=not args.sync, history=history,
                        patience=args.patience, flag_bonus=args.flag_bonus, step_penalty=args.step_penalty,
                        sticky=args.sticky, noop_max=args.noop_max, mix_levels=args.mix_levels,
                        savestate_prob=args.savestate_prob, obs=args.obs)
    n_actions = len(ACTIONS)
    model = build_policy(args.arch, n_actions, history).to(device)
    fused = device.type == "cuda"
    opt_cls = torch.optim.AdamW if args.weight_decay else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=args.lr, eps=1e-5, fused=fused, weight_decay=args.weight_decay)
    icm = icm_opt = None
    if args.icm:
        icm = ICM(n_actions, beta=args.icm_beta).to(device)
        icm_opt = torch.optim.Adam(icm.parameters(), lr=args.icm_lr, fused=fused)
    start_update = 0
    if args.resume or args.finetune:
        ckpt = torch.load(args.resume or args.finetune, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if icm is not None and ckpt.get("icm_state_dict"):
            icm.load_state_dict(ckpt["icm_state_dict"])
        start_update = ckpt.get("update", 0) if args.resume else 0

    config = {**vars(args), "history": history, "levels": levels, "resume": str(args.resume or ""), "finetune": str(args.finetune or ""),
              "parameters": count_parameters(model), "device": str(device)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{run_name}: {args.arch} history={history} icm={args.icm} params={config['parameters']:,} "
          f"device={device} levels={levels}")

    N, T = args.num_envs, args.rollout
    obs_shape = envs.single_observation_space.shape
    # The Transformer sees 16 frames, but consecutive observations share 15 of them. Instead of storing
    # (and re-encoding) 16 frames per step, keep each env's frames once in a "frame bank" plus, per step,
    # the 16 bank indices that make up its observation. Each frame then goes through the CNN once per
    # rollout and once per minibatch, instead of 16 times. Same model and same math, ~10x less CNN work.
    seq = args.arch == "transformer"
    H = obs_shape[0]
    if seq:
        bank = torch.zeros((N, T + H, *obs_shape[1:]), dtype=torch.uint8, device=device)
        bank_idx = torch.zeros((T, N, H), dtype=torch.long, device=device)
        buf_obs = torch.zeros((T, N, 4, *obs_shape[1:]), dtype=torch.uint8, device=device)  # for ICM
    else:
        buf_obs = torch.zeros((T, N, *obs_shape), dtype=torch.uint8, device=device)
    buf_next = torch.zeros((T, N, 4, *obs_shape[1:]), dtype=torch.uint8, device=device) if icm else None
    buf_act = torch.zeros((T, N), dtype=torch.long, device=device)
    buf_logp, buf_val, buf_rew, buf_nextv, buf_term, buf_end = (
        torch.zeros((T, N), device=device) for _ in range(6))

    n_updates = max(1, args.steps // (N * T))
    obs, _ = envs.reset(seed=args.seed)
    obs_t = torch.as_tensor(obs, device=device)
    log_file = open(run_dir / "episodes.csv", "a", newline="")
    log = csv.DictWriter(log_file, ["step", "level", "return", "max_x", "flag", "length", "start_x"])
    if log_file.tell() == 0:
        log.writeheader()
    upd_file = open(run_dir / "updates.csv", "a", newline="")
    upd_log = csv.DictWriter(upd_file, ["update", "step", "sps", "policy_loss", "value_loss", "entropy",
                                        "approx_kl", "clip_frac", "intrinsic", "intrinsic_std",
                                        "intrinsic_capped", "icm_inverse", "icm_forward",
                                        "val_max_x", "val_flag"])
    if upd_file.tell() == 0:
        upd_log.writeheader()
    best_val, recent = -1.0, []
    # per-level record of episodes that started at the level start (not from a savestate)
    level_hist = {lv: deque(maxlen=40) for lv in levels}
    level_best = {lv: 1.0 for lv in levels}
    t0, step = time.time(), start_update * N * T

    for update in range(start_update, n_updates):
        lr_now = args.lr * (1 - update / n_updates)
        for g in opt.param_groups:
            g["lr"] = lr_now
        model.eval()
        if seq:
            bank[:, :H] = obs_t
            cur_idx = torch.arange(H, device=device).repeat(N, 1)
            with torch.no_grad():
                tokens = model.encode_frames(obs_t)
        for t in range(T):
            with torch.no_grad():
                if seq:
                    bank_idx[t] = cur_idx
                    if CHECK:
                        assert torch.equal(bank[torch.arange(N, device=device)[:, None], cur_idx], obs_t)
                    logits, value = model.forward_tokens(tokens)
                else:
                    logits, value = model(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            true_next = final_observations(infos, next_obs, done)
            buf_obs[t] = obs_t[:, -4:] if seq else obs_t
            buf_act[t], buf_logp[t], buf_val[t] = action, dist.log_prob(action), value
            buf_rew[t] = torch.as_tensor(reward, device=device, dtype=torch.float32)
            buf_term[t] = torch.as_tensor(terminated, device=device, dtype=torch.float32)
            buf_end[t] = torch.as_tensor(done, device=device, dtype=torch.float32)
            true_next_t = torch.as_tensor(true_next, device=device)
            if icm is not None:
                buf_next[t] = true_next_t[:, -4:]
            with torch.no_grad():  # V(s_{t+1}); only differs from next rollout value when an episode ended
                buf_nextv[t] = 0.0
                if done.any():
                    d = torch.as_tensor(done, device=device)
                    buf_nextv[t, d] = model(true_next_t[d])[1]
            if t > 0:
                prev_end = buf_end[t - 1].bool()
                buf_nextv[t - 1] = torch.where(prev_end, buf_nextv[t - 1], value)
            for i, stats in finished_episodes(infos, done):
                recent.append(stats)
                log.writerow({"step": step + t * N + i, **stats})
                if stats["level"] in level_hist and stats["start_x"] < 100:
                    level_hist[stats["level"]].append((stats["flag"], stats["max_x"]))
                    level_best[stats["level"]] = max(level_best[stats["level"]], stats["max_x"])
            obs_t = torch.as_tensor(next_obs, device=device)
            if seq:
                ptr = H + t
                d = torch.as_tensor(done, device=device)
                bank[:, ptr] = obs_t[:, -1]
                with torch.no_grad():
                    new_tok = model.encode_frames(obs_t[:, -1])
                # after an auto-reset the stack is the reset frame repeated
                cur_idx = torch.where(d[:, None], torch.full_like(cur_idx, ptr),
                                      torch.cat([cur_idx[:, 1:], torch.full_like(cur_idx[:, :1], ptr)], 1))
                tokens = torch.where(d[:, None, None], new_tok[:, None].expand_as(tokens),
                                     torch.cat([tokens[:, 1:], new_tok[:, None]], 1))
        step += N * T
        with torch.no_grad():
            last_v = (model.forward_tokens(tokens) if seq else model(obs_t))[1]
            buf_nextv[T - 1] = torch.where(buf_end[T - 1].bool(), buf_nextv[T - 1], last_v)

        if args.prioritize and args.mix_levels:
            envs.call("set_level_weights", level_weights(levels, level_hist, level_best))
        rewards = buf_rew
        intrinsic_mean = intrinsic_std = intrinsic_capped = icm_inv = icm_fwd = 0.0
        if icm is not None:
            with torch.no_grad():
                flat_o = buf_obs.reshape(T * N, *buf_obs.shape[2:])
                flat_n = buf_next.reshape(T * N, *buf_next.shape[2:])
                r_int = torch.cat([icm(flat_o[i:i + 1024], flat_n[i:i + 1024], buf_act.reshape(-1)[i:i + 1024])[0]
                                   for i in range(0, T * N, 1024)]).reshape(T, N)
            r_int = (args.icm_eta * icm.normalize(r_int)).clamp(max=1.0)
            intrinsic_mean, intrinsic_std = float(r_int.mean()), float(r_int.std())
            intrinsic_capped = float((r_int >= 1.0).float().mean())  # should stay near 0
            rewards = buf_rew + r_int
        adv, returns = compute_gae(rewards, buf_val, buf_nextv, buf_term, buf_end, args.gamma, args.lam)

        b_obs = buf_obs.reshape(T * N, *buf_obs.shape[2:])
        b_act, b_logp = buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), returns.reshape(-1), buf_val.reshape(-1)
        b_next = buf_next.reshape(T * N, *buf_next.shape[2:]) if icm is not None else None
        model.train()
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n_mb = 0
        for _ in range(args.epochs):
            kl_epoch = []
            for mb, env_ids in minibatches(T, N, args.minibatch, seq, device):
                def policy(aug):
                    if seq:  # encode each env's frames once, then gather the 16-frame windows
                        frames = bank[env_ids]                                         # (e, T+H, h, w)
                        tok = model.encode_frames(augment(frames) if aug else frames)  # (e, T+H, d)
                        win = bank_idx[:, env_ids]                                     # (T, e, H)
                        tok = tok[torch.arange(len(env_ids), device=device)[None, :, None], win]
                        return model.forward_tokens(tok.reshape(-1, H, tok.shape[-1]))
                    return model(augment(b_obs[mb]) if aug else b_obs[mb])

                logits, value = policy(False)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(b_act[mb])
                ratio = (logp - b_logp[mb]).exp()
                a = b_adv[mb]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                v_clipped = b_val[mb] + (value - b_val[mb]).clamp(-args.clip, args.clip)
                vf = 0.5 * torch.max((value - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + args.vf_coef * vf - args.ent_coef * ent
                if args.aug_coef:  # DrAC (Raileanu et al. 2021): same decision on an augmented view
                    aug_logits, aug_value = policy(True)
                    target = F.log_softmax(logits.detach(), -1)
                    aug_kl = F.kl_div(F.log_softmax(aug_logits, -1), target, log_target=True, reduction="batchmean")
                    loss = loss + args.aug_coef * (aug_kl + (aug_value - value.detach()).pow(2).mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                if icm is not None:
                    icm_loss, inv, fwd = icm.loss(b_obs[mb], b_next[mb], b_act[mb])
                    icm_opt.zero_grad(set_to_none=True)
                    icm_loss.backward()
                    nn.utils.clip_grad_norm_(icm.parameters(), args.max_grad_norm)
                    icm_opt.step()
                    icm_inv, icm_fwd = float(inv.detach()), float(fwd.detach())
                with torch.no_grad():
                    kl = float(((ratio - 1) - (logp - b_logp[mb])).mean())
                    kl_epoch.append(kl)
                    stats["policy_loss"] += float(pg)
                    stats["value_loss"] += float(vf)
                    stats["entropy"] += float(ent)
                    stats["approx_kl"] += kl
                    stats["clip_frac"] += float(((ratio - 1).abs() > args.clip).float().mean())
                n_mb += 1
            if args.target_kl and np.mean(kl_epoch) > args.target_kl:
                break

        row = {k: round(v / max(1, n_mb), 5) for k, v in stats.items()}
        row.update(update=update + 1, step=step, sps=int((step - start_update * N * T) / (time.time() - t0)),
                   intrinsic=round(intrinsic_mean, 5), intrinsic_std=round(intrinsic_std, 5),
                   intrinsic_capped=round(intrinsic_capped, 4),
                   icm_inverse=round(icm_inv, 4), icm_forward=round(icm_fwd, 4))
        ckpt_extra = {"update": update + 1}
        if args.val_every and (update + 1) % args.val_every == 0:
            agent = Agent(run_name, "ppo", model.eval(), icm, history, device, {"obs": args.obs})
            val = run_episodes(agent, levels_for(args.val_levels), args.val_episodes, greedy=False,
                               seed=10_000, history=history)
            row["val_max_x"] = float(np.mean([r["max_x"] for r in val]))
            row["val_flag"] = float(np.mean([r["flag"] for r in val]))
            score = 10_000 * row["val_flag"] + row["val_max_x"]  # finishing the level beats distance
            if score > best_val:
                best_val = score
                save_checkpoint(run_dir / "checkpoints" / "best.pt", "ppo", model, config, step, icm, ckpt_extra)
        upd_log.writerow(row)
        upd_file.flush()
        log_file.flush()
        if (update + 1) % args.save_every == 0 or update + 1 == n_updates:
            save_checkpoint(run_dir / "checkpoints" / "last.pt", "ppo", model, config, step, icm, ckpt_extra)
        if recent:
            last = recent[-50:]
            print(f"upd {update + 1}/{n_updates} step {step:,} sps {row['sps']} "
                  f"return {np.mean([r['return'] for r in last]):.0f} max_x {np.mean([r['max_x'] for r in last]):.0f} "
                  f"flags {sum(r['flag'] for r in last)}/{len(last)} ent {row['entropy']:.2f} "
                  f"kl {row['approx_kl']:.3f}" + (f" r_int {intrinsic_mean:.3f}" if icm else "")
                  + (f" val_x {row['val_max_x']:.0f}" if "val_max_x" in row else ""), flush=True)
            recent = recent[-200:]
            if len(levels) > 1 and (update + 1) % 10 == 0:
                print("  levels (flag rate / mean max x from the start):", "  ".join(
                    f"{lv}:{np.mean([f for f, _ in h]):.0%}/{np.mean([x for _, x in h]):.0f}"
                    for lv, h in level_hist.items() if h), flush=True)

    envs.close()
    log_file.close()
    upd_file.close()
    summary = {"steps": step, "minutes": round((time.time() - t0) / 60, 1), "best_val_max_x": best_val}
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("done:", summary)


if __name__ == "__main__":
    main()

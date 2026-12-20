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
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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
    envs = make_vec_env(levels, args.num_envs, asynchronous=not args.sync, history=history)
    n_actions = len(ACTIONS)
    model = build_policy(args.arch, n_actions, history).to(device)
    fused = device.type == "cuda"
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5, fused=fused)
    icm = icm_opt = None
    if args.icm:
        icm = ICM(n_actions, beta=args.icm_beta).to(device)
        icm_opt = torch.optim.Adam(icm.parameters(), lr=args.icm_lr, fused=fused)
    start_update = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if icm is not None and ckpt.get("icm_state_dict"):
            icm.load_state_dict(ckpt["icm_state_dict"])
        start_update = ckpt.get("update", 0)

    config = {**vars(args), "history": history, "levels": levels, "resume": str(args.resume or ""),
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
    log = csv.DictWriter(log_file, ["step", "level", "return", "max_x", "flag", "length"])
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
                log.writerow({"step": step + t * N + i, "level": levels[i % len(levels)], **stats})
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
                if seq:  # encode each env's frames once, then gather the 16-frame windows
                    tok = model.encode_frames(bank[env_ids])                       # (e, T+H, d)
                    win = bank_idx[:, env_ids]                                     # (T, e, H)
                    tok = tok[torch.arange(len(env_ids), device=device)[None, :, None], win]
                    logits, value = model.forward_tokens(tok.reshape(-1, H, tok.shape[-1]))
                else:
                    logits, value = model(b_obs[mb])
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
            agent = Agent(run_name, "ppo", model.eval(), icm, history, device)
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

    envs.close()
    log_file.close()
    upd_file.close()
    summary = {"steps": step, "minutes": round((time.time() - t0) / 60, 1), "best_val_max_x": best_val}
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("done:", summary)


if __name__ == "__main__":
    main()

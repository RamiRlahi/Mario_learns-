"""Train MarioMind: PPO actor-critic (CNN or 16-frame Transformer), optionally with ICM curiosity.

Examples
  python train_ppo.py --arch cnn --steps 3000000 --run-name ppo_cnn
  python train_ppo.py --arch transformer --icm --steps 3000000 --run-name mariomind
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from agents import Agent, save_checkpoint
from envs import ACTIONS, PRACTICE_FILE, final_observations, finished_episodes, levels_for, make_vec_env
from evaluate import run_episodes
from networks import ICM, build_policy, count_parameters, pick_device, set_seed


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
    p.add_argument("--death-penalty", type=float, default=0.0, help="extra raw reward lost on death (D2 reward: 15)")
    p.add_argument("--practice-prob", type=float, default=0.0,
                   help="share of training games that start further into the level (see --practice-file)")
    p.add_argument("--practice-file", type=Path, default=PRACTICE_FILE,
                   help="practice_starts.json (before hard spots) or explored_starts.json (whole level)")
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--sil", type=float, default=0.0, help="weight of self-imitation on the searched games (Oh et al. 2018)")
    p.add_argument("--own-games", type=int, default=0, help="self-imitation on this many of its own best games, no searched games")
    p.add_argument("--safe-landing", action="store_true", help="take back the points of a jump that ends in death")
    p.add_argument("--no-value-clip", action="store_true")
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


def load_good_games(levels, history, gamma, device):
    """Observations, actions and discounted returns of the games found by explore_levels.py."""
    from envs import make_env
    O, A, R = [], [], []
    for level in dict.fromkeys(levels):
        for start in json.loads(Path("routes.json").read_text())[level]:
            env = make_env(level, history=history)
            obs, _ = env.reset()
            rewards = []
            for a in start["actions"]:
                O.append(obs); A.append(a)
                obs, rew, term, trunc, _ = env.step(a)
                rewards.append(rew)
                if term or trunc:
                    break
            g, ret = 0.0, []
            for rew in reversed(rewards):
                g = rew + gamma * g
                ret.append(g)
            R += ret[::-1]
            env.close()
    return (torch.as_tensor(np.stack(O), device=device), torch.as_tensor(A, device=device),
            torch.as_tensor(R, device=device, dtype=torch.float32))


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    history = args.history or (16 if args.arch == "transformer" else 4)
    run_name = args.run_name or f"ppo_{args.arch}{'_icm' if args.icm else ''}_s{args.seed}"
    run_dir = Path("runs") / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True  # faster on RTX GPUs

    levels = levels_for(args.levels)
    envs = make_vec_env(levels, args.num_envs, asynchronous=not args.sync, history=history,
                        death_penalty=args.death_penalty, landing_gamma=args.gamma if args.safe_landing else 0.0,
                        practice_prob=args.practice_prob,
                        practice_file=args.practice_file)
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
              "practice_file": args.practice_file.name if args.practice_prob else "",
              "parameters": count_parameters(model), "device": str(device)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{run_name}: {args.arch} history={history} icm={args.icm} params={config['parameters']:,} "
          f"device={device} levels={levels}")

    N, T = args.num_envs, args.rollout
    obs_shape = envs.single_observation_space.shape
    buf_obs = torch.zeros((T, N, *obs_shape), dtype=torch.uint8, device=device)
    buf_next = torch.zeros((T, N, 4, *obs_shape[1:]), dtype=torch.uint8, device=device) if icm else None
    buf_act = torch.zeros((T, N), dtype=torch.long, device=device)
    buf_logp, buf_val, buf_rew, buf_nextv, buf_term, buf_end = (
        torch.zeros((T, N), device=device) for _ in range(6))

    n_updates = max(1, args.steps // (N * T))
    obs, _ = envs.reset(seed=args.seed)
    obs_t = torch.as_tensor(obs, device=device)
    log_file = open(run_dir / "episodes.csv", "a", newline="")
    log = csv.DictWriter(log_file, ["step", "level", "return", "max_x", "flag", "length"]
                         + (["practice"] if args.practice_prob else []), extrasaction="ignore")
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
    good = load_good_games(levels, history, args.gamma, device) if args.sil and not args.own_games else None
    best_games, playing = [], [[] for _ in range(N)]  # own games: (max_x, step, obs, actions, returns)
    sil_log = 0.0
    t0, step = time.time(), start_update * N * T

    for update in range(start_update, n_updates):
        lr_now = args.lr * (1 - update / n_updates)
        for g in opt.param_groups:
            g["lr"] = lr_now
        model.eval()
        for t in range(T):
            with torch.no_grad():
                logits, value = model(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            true_next = final_observations(infos, next_obs, done)
            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs_t, action, dist.log_prob(action), value
            buf_rew[t] = torch.as_tensor(reward, device=device, dtype=torch.float32)
            buf_term[t] = torch.as_tensor(terminated, device=device, dtype=torch.float32)
            buf_end[t] = torch.as_tensor(done, device=device, dtype=torch.float32)
            true_next_t = torch.as_tensor(true_next, device=device)
            if icm is not None:
                buf_next[t] = true_next_t[:, -4:]
            with torch.no_grad():  # V(s_{t+1}); only differs from next rollout value when an episode ended
                buf_nextv[t] = model(true_next_t)[1] if done.any() else 0.0
            if t > 0:
                prev_end = buf_end[t - 1].bool()
                buf_nextv[t - 1] = torch.where(prev_end, buf_nextv[t - 1], value)
            if args.own_games:
                for i in range(N):
                    playing[i].append((obs_t[i], int(action[i]), float(reward[i])))
            for i, stats in finished_episodes(infos, done):
                if args.own_games and (len(best_games) < args.own_games or stats["max_x"] >= best_games[-1][0]):
                    g, ret = 0.0, []
                    for *_, rew in reversed(playing[i]):
                        g = rew + args.gamma * g
                        ret.append(g)
                    best_games.append((stats["max_x"], step + t * N + i, torch.stack([p[0] for p in playing[i]]),
                                       torch.tensor([p[1] for p in playing[i]], device=device),
                                       torch.tensor(ret[::-1], device=device)))
                    best_games.sort(key=lambda b: b[:2], reverse=True)
                    del best_games[args.own_games:]
                    good = None
                playing[i] = []
                if not stats["practice"]:  # the printed averages are games from the real start only
                    recent.append(stats)
                log.writerow({"step": step + t * N + i, **stats})
            obs_t = torch.as_tensor(next_obs, device=device)
        step += N * T
        with torch.no_grad():
            last_v = model(obs_t)[1]
            buf_nextv[T - 1] = torch.where(buf_end[T - 1].bool(), buf_nextv[T - 1], last_v)

        rewards = buf_rew
        intrinsic_mean = intrinsic_std = intrinsic_capped = icm_inv = icm_fwd = 0.0
        if icm is not None:
            with torch.no_grad():
                flat_o, flat_n = buf_obs.reshape(T * N, *obs_shape), buf_next.reshape(T * N, *buf_next.shape[2:])
                r_int = torch.cat([icm(flat_o[i:i + 1024], flat_n[i:i + 1024], buf_act.reshape(-1)[i:i + 1024])[0]
                                   for i in range(0, T * N, 1024)]).reshape(T, N)
            r_int = (args.icm_eta * icm.normalize(r_int)).clamp(max=1.0)
            intrinsic_mean, intrinsic_std = float(r_int.mean()), float(r_int.std())
            intrinsic_capped = float((r_int >= 1.0).float().mean())  # should stay near 0
            rewards = buf_rew + r_int
        adv, returns = compute_gae(rewards, buf_val, buf_nextv, buf_term, buf_end, args.gamma, args.lam)

        b_obs = buf_obs.reshape(T * N, *obs_shape)
        b_act, b_logp = buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), returns.reshape(-1), buf_val.reshape(-1)
        b_next = buf_next.reshape(T * N, *buf_next.shape[2:]) if icm is not None else None
        if args.own_games and good is None and best_games:
            good = tuple(torch.cat([b[k] for b in best_games]) for k in (2, 3, 4))
        model.train()
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n_mb, ev_list = 0, []
        for _ in range(args.epochs):
            kl_epoch = []
            for mb in torch.randperm(T * N, device=device).split(args.minibatch):
                logits, value = model(b_obs[mb])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(b_act[mb])
                ratio = (logp - b_logp[mb]).exp()
                a = b_adv[mb]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                v_clipped = b_val[mb] + (value - b_val[mb]).clamp(-args.clip, args.clip)
                v_err = (value - b_ret[mb]) ** 2
                vf = 0.5 * (v_err if args.no_value_clip else torch.max(v_err, (v_clipped - b_ret[mb]) ** 2)).mean()
                ev_list.append(float(1 - (b_ret[mb] - value.detach()).var() / (b_ret[mb].var() + 1e-8)))
                ent = dist.entropy().mean()
                loss = pg + args.vf_coef * vf - args.ent_coef * ent
                if good is not None:  # copy a searched move only where it earned more than the critic expects
                    k = torch.randint(len(good[1]), (args.minibatch,), device=device)
                    g_logits, g_value = model(good[0][k])
                    gain = (good[2][k] - g_value).clamp(min=0)
                    g_logp = torch.distributions.Categorical(logits=g_logits).log_prob(good[1][k])
                    loss = loss + args.sil * (-(g_logp * gain.detach()).mean() + 0.01 * 0.5 * (gain ** 2).mean())
                    sil_log = float((gain > 0).float().mean())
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
            if row["val_max_x"] > best_val:
                best_val = row["val_max_x"]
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
                  + (f" val_x {row['val_max_x']:.0f}" if "val_max_x" in row else "") + (f" own {len(best_games)} worst {best_games[-1][0]:.0f} best {best_games[0][0]:.0f}" if best_games else "") + f" sil {sil_log:.2f} ev {np.mean(ev_list):.2f} ret {float(b_ret.mean()):.1f} val {float(b_val.mean()):.1f}", flush=True)
            if (update + 1) % 25 == 0:
                seen = recent[-400:]
                print("   per level:", "  ".join(f"{l} {sum(r['flag'] for r in g)}/{len(g)} x{np.mean([r['max_x'] for r in g]):.0f}"
                      for l in levels if (g := [r for r in seen if r["level"] == l])), flush=True)
            recent = recent[-400:]

    envs.close()
    log_file.close()
    upd_file.close()
    summary = {"steps": step, "minutes": round((time.time() - t0) / 60, 1), "best_val_max_x": best_val}
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("done:", summary)


if __name__ == "__main__":
    main()

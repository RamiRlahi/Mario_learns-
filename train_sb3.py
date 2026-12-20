"""Library reference: Stable-Baselines3 PPO on exactly the same envs and preprocessing.

  pip install stable-baselines3
  python train_sb3.py --steps 3000000 --run-name sb3_ppo
"""

from __future__ import annotations

import argparse
from pathlib import Path

from envs import levels_for, make_env


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", default="train")
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=495)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-name", default="sb3_ppo")
    p.add_argument("--resume", type=Path, default=None, help="model.zip to continue from (--steps more steps)")
    args = p.parse_args()

    levels = levels_for(args.levels)
    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    fns = [lambda lv=levels[i % len(levels)], i=i: Monitor(make_env(lv), str(run_dir / f"monitor_{i}"),
                                               info_keywords=("ep_max_x", "ep_flag"))
           for i in range(args.num_envs)]
    vec = SubprocVecEnv(fns) if args.num_envs > 1 else DummyVecEnv(fns)
    # Same hyperparameters as train_ppo.py so the comparison is fair.
    if args.resume:
        model = PPO.load(args.resume, env=vec, device=args.device, seed=args.seed, tensorboard_log=str(run_dir / "tb"))
    else:
        model = PPO("CnnPolicy", vec, n_steps=128, batch_size=256, n_epochs=4, learning_rate=2.5e-4,
                    gamma=0.9, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                    seed=args.seed, device=args.device, verbose=1, tensorboard_log=str(run_dir / "tb"),
                    policy_kwargs={"normalize_images": True})
    model.learn(total_timesteps=args.steps)
    model.save(run_dir / "model.zip")
    vec.close()
    print("saved", run_dir / "model.zip")


if __name__ == "__main__":
    main()

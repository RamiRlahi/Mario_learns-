"""Train a CNN DQN or CNN-transformer DQN on Super Mario Bros."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import tensorflow as tf

from dqn_agent import DQNAgent
from replay_buffer import ReplayBuffer
from wrappers import make_mario_env


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("cnn", "transformer"), required=True)
    parser.add_argument("--steps", type=int, default=100_000, help="Environment actions to collect")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--stack-size", type=int, default=4)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--buffer-size", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument("--train-frequency", type=int, default=4)
    parser.add_argument("--target-update-frequency", type=int, default=1_000)
    parser.add_argument("--checkpoint-frequency", type=int, default=1_000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-final", type=float, default=0.1)
    parser.add_argument("--epsilon-decay-fraction", type=float, default=0.8)
    parser.add_argument("--no-reward-clipping", action="store_true")
    parser.add_argument("--tf-threads", type=int, default=4)
    return parser.parse_args()


def epsilon_at(step, total_steps, warmup_steps, final_epsilon, decay_fraction):
    decay_steps = max(1, int(max(1, total_steps - warmup_steps) * decay_fraction))
    progress = np.clip((step - warmup_steps) / decay_steps, 0.0, 1.0)
    return float(1.0 + progress * (final_epsilon - 1.0))


def write_episode_row(writer, stream, row):
    writer.writerow(row)
    stream.flush()


def write_json_atomic(path: Path, payload):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def main():
    args = parse_args()
    if args.steps < 1 or args.stack_size < 1 or args.skip < 1:
        raise ValueError("steps, stack-size, and skip must be positive")
    if args.batch_size < 1 or args.warmup_steps < 0:
        raise ValueError("batch-size must be positive and warmup-steps cannot be negative")
    if (
        args.train_frequency < 1
        or args.target_update_frequency < 1
        or args.checkpoint_frequency < 1
        or args.tf_threads < 1
    ):
        raise ValueError("training frequencies and tf-threads must be positive")
    if args.learning_rate <= 0 or not 0.0 <= args.gamma <= 1.0:
        raise ValueError("learning-rate must be positive and gamma must be in [0, 1]")
    if not 0.0 <= args.epsilon_final <= 1.0 or not 0.0 < args.epsilon_decay_fraction <= 1.0:
        raise ValueError("epsilon-final must be in [0, 1] and decay-fraction in (0, 1]")
    if args.buffer_size < args.batch_size:
        raise ValueError("buffer-size must be at least batch-size")

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    tf.config.threading.set_intra_op_parallelism_threads(args.tf_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"{args.architecture}_{timestamp}_seed{args.seed}"
    run_dir = Path("runs") / run_name
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config = vars(args) | {
        "run_name": run_name,
        "environment_id": "SuperMarioBros-v0",
        "observation_shape": [args.stack_size, 84, 84],
        "actions": 7,
        "reward_clipping": not args.no_reward_clipping,
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "tensorflow_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    env = make_mario_env(
        env_id="SuperMarioBros-v0",
        render_mode=None,
        shape=(84, 84),
        stack_size=args.stack_size,
        skip=args.skip,
    )
    env.action_space.seed(args.seed)
    observation_shape = tuple(env.observation_space.shape)
    agent = DQNAgent(
        architecture=args.architecture,
        observation_shape=observation_shape,
        num_actions=env.action_space.n,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        seed=args.seed,
    )
    config["model_parameters"] = agent.online.count_params()
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    replay = ReplayBuffer(args.buffer_size, observation_shape, seed=args.seed)
    episode_returns = deque(maxlen=10)
    best_mean_return = -np.inf
    losses = []
    episode = 0
    episode_return = 0.0
    episode_length = 0
    max_x_position = 0
    last_info = {}
    state, _ = env.reset(seed=args.seed)

    csv_path = run_dir / "episodes.csv"
    fields = [
        "episode", "environment_step", "return", "length", "epsilon",
        "max_x_position", "world", "stage", "flag_get", "mean_loss",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        start_time = time.time()
        try:
            for step in range(1, args.steps + 1):
                epsilon = epsilon_at(
                    step, args.steps, args.warmup_steps, args.epsilon_final,
                    args.epsilon_decay_fraction,
                )
                action = agent.act(state, epsilon=epsilon)
                next_state, raw_reward, terminated, truncated, info = env.step(action)
                clipped_reward = float(np.clip(raw_reward, -1.0, 1.0)) if not args.no_reward_clipping else float(raw_reward)
                replay.add(state, action, clipped_reward, next_state, terminated)
                state = next_state
                episode_return += float(raw_reward)
                episode_length += 1
                max_x_position = max(max_x_position, int(info.get("x_pos", 0)))
                last_info = info

                if step >= args.warmup_steps and step % args.train_frequency == 0 and replay.size >= args.batch_size:
                    losses.append(agent.learn(replay, args.batch_size))
                if step % args.target_update_frequency == 0:
                    agent.update_target()

                if terminated or truncated:
                    episode += 1
                    episode_returns.append(episode_return)
                    mean_loss = float(np.mean(losses[-100:])) if losses else float("nan")
                    row = {
                        "episode": episode,
                        "environment_step": step,
                        "return": round(episode_return, 4),
                        "length": episode_length,
                        "epsilon": round(epsilon, 5),
                        "max_x_position": max_x_position,
                        "world": last_info.get("world", ""),
                        "stage": last_info.get("stage", ""),
                        "flag_get": bool(last_info.get("flag_get", False)),
                        "mean_loss": round(mean_loss, 6) if np.isfinite(mean_loss) else "",
                    }
                    write_episode_row(writer, stream, row)
                    current_mean = float(np.mean(episode_returns))
                    print(
                        f"step={step:>7} episode={episode:>4} return={episode_return:>9.1f} "
                        f"mean10={current_mean:>8.1f} epsilon={epsilon:.3f} x={max_x_position}"
                    )
                    if len(episode_returns) == episode_returns.maxlen and current_mean > best_mean_return:
                        best_mean_return = current_mean
                        agent.save(checkpoint_dir / "best_model.keras")
                    state, _ = env.reset()
                    episode_return = 0.0
                    episode_length = 0
                    max_x_position = 0
                    last_info = {}

                if step % 5_000 == 0:
                    print(f"Progress: {step}/{args.steps} steps; gradient updates={agent.gradient_updates}")
                if step % args.checkpoint_frequency == 0:
                    latest_path = checkpoint_dir / "latest_model.keras"
                    agent.save(latest_path)
                    progress = {
                        "run_name": run_name,
                        "architecture": args.architecture,
                        "model_parameters": agent.online.count_params(),
                        "environment_steps_completed": step,
                        "gradient_updates": agent.gradient_updates,
                        "episodes_completed": episode,
                        "current_episode_return": episode_return,
                        "current_episode_length": episode_length,
                        "epsilon": epsilon,
                        "mean_last_10_episode_return": float(np.mean(episode_returns)) if episode_returns else None,
                        "mean_last_100_losses": float(np.mean(losses[-100:])) if losses else None,
                        "elapsed_seconds": round(time.time() - start_time, 2),
                        "latest_checkpoint": str(latest_path),
                    }
                    write_json_atomic(run_dir / "progress.json", progress)
        except KeyboardInterrupt:
            print("Training interrupted; saving the current model and logs.")
        finally:
            agent.save(checkpoint_dir / "final_model.keras")
            env.close()

    summary = {
        "run_name": run_name,
        "architecture": args.architecture,
        "model_parameters": agent.online.count_params(),
        "tensorflow_gpus": config["tensorflow_gpus"],
        "environment_steps_completed": step if "step" in locals() else 0,
        "gradient_updates": agent.gradient_updates,
        "episodes_completed": episode,
        "best_rolling_mean_return": None if not np.isfinite(best_mean_return) else best_mean_return,
        "mean_last_10_episode_return": None if not episode_returns else float(np.mean(episode_returns)),
        "mean_last_100_losses": None if not losses else float(np.mean(losses[-100:])),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "checkpoint": str(checkpoint_dir / "final_model.keras"),
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Run artifacts: {run_dir}")


if __name__ == "__main__":
    main()

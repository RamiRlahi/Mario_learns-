"""Evaluate a saved Q-network over fresh game episodes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

# Importing dqn_agent registers the custom transformer layers for Keras loading.
from dqn_agent import DQNAgent  # noqa: F401
from wrappers import make_mario_env


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--random-baseline", action="store_true")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--stack-size", type=int, default=None)
    parser.add_argument("--skip", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tf-threads", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    if bool(args.checkpoint) == bool(args.random_baseline):
        raise ValueError("Provide exactly one of --checkpoint or --random-baseline")
    run_config = {}
    if args.checkpoint:
        config_path = args.checkpoint.parent.parent / "config.json"
        if config_path.exists():
            run_config = json.loads(config_path.read_text(encoding="utf-8"))
    args.stack_size = args.stack_size or run_config.get("stack_size", 4)
    args.skip = args.skip or run_config.get("skip", 4)
    tf.config.threading.set_intra_op_parallelism_threads(args.tf_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.keras.models.load_model(args.checkpoint, compile=False) if args.checkpoint else None
    env = make_mario_env(
        render_mode="rgb_array" if args.render else None,
        shape=(84, 84),
        stack_size=args.stack_size,
        skip=args.skip,
    )
    default_name = "random_baseline" if args.random_baseline else args.checkpoint.parent.parent.name
    output_dir = args.output_dir or Path("runs") / default_name / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    try:
        for episode_index in range(args.episodes):
            state, info = env.reset(seed=args.seed + episode_index)
            env.action_space.seed(args.seed + episode_index)
            total_return = 0.0
            max_x_position = int(info.get("x_pos", 0))
            final_info = info
            length = 0
            for length in range(1, args.max_steps + 1):
                if args.random_baseline:
                    action = int(env.action_space.sample())
                else:
                    q_values = model(np.asarray(state, dtype=np.float32)[None, ...], training=False).numpy()[0]
                    action = int(np.argmax(q_values))
                state, reward, terminated, truncated, info = env.step(action)
                total_return += float(reward)
                max_x_position = max(max_x_position, int(info.get("x_pos", 0)))
                final_info = info
                if args.render:
                    frame = env.render()
                    cv2.imshow("Mario DQN Evaluation", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        raise KeyboardInterrupt
                    if cv2.getWindowProperty("Mario DQN Evaluation", cv2.WND_PROP_VISIBLE) < 1:
                        raise KeyboardInterrupt
                if terminated or truncated:
                    break
            rows.append(
                {
                    "episode": episode_index + 1,
                    "seed": args.seed + episode_index,
                    "return": total_return,
                    "length": length,
                    "max_x_position": max_x_position,
                    "world": final_info.get("world", ""),
                    "stage": final_info.get("stage", ""),
                    "flag_get": bool(final_info.get("flag_get", False)),
                }
            )
            print(
                f"episode={episode_index + 1:>2} return={total_return:>9.1f} "
                f"length={length:>5} max_x={max_x_position} "
                f"flag_get={bool(final_info.get('flag_get', False))}"
            )
    except KeyboardInterrupt:
        print("Evaluation stopped by user.")
    finally:
        env.close()
        if args.render:
            cv2.destroyAllWindows()

    if not rows:
        return
    csv_path = output_dir / "episodes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    progress = np.asarray([row["max_x_position"] for row in rows], dtype=np.float64)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "architecture": model.name if model is not None else None,
        "baseline": "random" if args.random_baseline else "greedy_policy",
        "evaluation_seed_start": args.seed,
        "stack_size": args.stack_size,
        "frame_skip": args.skip,
        "max_steps_per_episode": args.max_steps,
        "episodes_evaluated": len(rows),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std(ddof=1)) if len(rows) > 1 else 0.0,
        "median_return": float(np.median(returns)),
        "mean_max_x_position": float(progress.mean()),
        "completion_rate": float(np.mean([row["flag_get"] for row in rows])),
        "episodes": rows,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nMean return: {summary['mean_return']:.1f} +/- {summary['std_return']:.1f}")
    print(f"Mean max x-position: {summary['mean_max_x_position']:.1f}")
    print(f"Completion rate: {summary['completion_rate']:.0%}")
    print(f"Saved evaluation to {summary_path}")


if __name__ == "__main__":
    main()

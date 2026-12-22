"""Watch the agent play and see the game the way the model sees it.

  python watch.py --checkpoint runs/mariomind/checkpoints/best.pt --level 1-1
  python watch.py --checkpoint random --level 2-1                 # no model: random actions
  python watch.py --checkpoint best.pt --level 1-1 --save play.mp4 --episodes 1 --headless

Keys: q / Esc quit, space pause, n single-step while paused, s toggle saliency heat map,
      g toggle greedy / sampled actions, + / - speed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from agents import load_agent
from envs import make_env
from vision import VisionRenderer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="random")
    p.add_argument("--level", default="1-1")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--no-saliency", action="store_true", help="faster: skip the gradient heat map")
    p.add_argument("--save", type=Path, default=None, help="write an .mp4 of the visualization")
    p.add_argument("--headless", action="store_true", help="no window (use with --save)")
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    agent = load_agent(args.checkpoint, args.device)
    env = make_env(args.level, history=agent.history, max_steps=args.max_steps, obs=agent.obs)
    renderer = VisionRenderer(scale=args.scale)
    writer = None
    window = "MarioMind - how the model sees the game"
    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    delay = max(1, int(1000 / args.fps))
    greedy, saliency, paused = args.greedy, not args.no_saliency, False

    for episode in range(1, args.episodes + 1):
        obs, info = env.reset(seed=args.seed + episode)
        hud = {"agent": agent.name, "level": args.level, "episode": episode, "step": 0, "return": 0.0,
               "max_x": info.get("x_pos", 0), "curiosity": None}
        done = False
        while not done:
            view = agent.inspect(obs, greedy=greedy, saliency=saliency)
            frame = renderer.render(env.get_wrapper_attr("raw_frame"), obs, view, hud, saliency)
            if args.save is not None:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            if not args.headless:
                cv2.imshow(window, frame)
                key = cv2.waitKey(0 if paused else delay) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return _close(env, writer)
                if key == ord(" "):
                    paused = not paused
                    continue
                if key == ord("s"):
                    saliency = not saliency
                if key == ord("g"):
                    greedy = not greedy
                if key in (ord("+"), ord("=")):
                    delay = max(1, delay // 2)
                if key == ord("-"):
                    delay = min(1000, delay * 2)
                if paused and key != ord("n"):
                    continue
            prev = obs
            obs, _, term, trunc, info = env.step(view["action"])
            done = term or trunc
            hud["step"] += 1
            hud["return"] += info["raw_reward"]
            hud["max_x"] = max(hud["max_x"], info.get("x_pos", 0))
            hud["curiosity"] = agent.curiosity(prev, obs, view["action"])
        result = "FLAG!" if info.get("ep_flag") else ("stuck" if info.get("stuck") else "died / time")
        print(f"episode {episode}: {result}  return {info['ep_return']:.0f}  max_x {info['ep_max_x']}")
    _close(env, writer)


def _close(env, writer):
    env.close()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

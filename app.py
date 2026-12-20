"""Gradio demo: pick a checkpoint and a level, watch the agent play live with the model-vision overlay.

  pip install gradio
  python app.py                      # then open the printed local URL
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from agents import load_agent
from envs import SPLITS, make_env
from vision import VisionRenderer

ALL_LEVELS = [lv for levels in SPLITS.values() for lv in levels]


def checkpoints():
    found = sorted(str(p) for p in Path("runs").glob("*/checkpoints/*.pt"))
    found += sorted(str(p) for p in Path("runs").glob("*/model.zip"))
    return found + ["random"]


def play(checkpoint, level, greedy, saliency, fps):
    agent = load_agent(checkpoint)
    env = make_env(level, history=agent.history)
    renderer = VisionRenderer(scale=2)
    obs, info = env.reset()
    hud = {"agent": agent.name, "level": level, "episode": 1, "step": 0, "return": 0.0, "max_x": 0}
    done = False
    while not done:
        t0 = time.time()
        view = agent.inspect(obs, greedy=greedy, saliency=saliency)
        frame = renderer.render(env.get_wrapper_attr("raw_frame"), obs, view, hud, saliency)
        prev = obs
        obs, _, term, trunc, info = env.step(view["action"])
        done = term or trunc
        hud["step"] += 1
        hud["return"] += info["raw_reward"]
        hud["max_x"] = max(hud["max_x"], info.get("x_pos", 0))
        hud["curiosity"] = agent.curiosity(prev, obs, view["action"])
        status = f"step {hud['step']}  return {hud['return']:.0f}  distance {hud['max_x']}"
        if done:
            status += "  ->  " + ("reached the flag!" if info.get("ep_flag") else "episode over")
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), status
        time.sleep(max(0.0, 1 / fps - (time.time() - t0)))
    env.close()


def main():
    import gradio as gr

    with gr.Blocks(title="MarioMind") as demo:
        gr.Markdown("# MarioMind\nA PPO agent (CNN / Transformer memory / ICM curiosity) playing from pixels. "
                    "The overlay shows the input the network sees, its most influential units and its action "
                    "probabilities.")
        with gr.Row():
            main_model = "runs/main_3levels/checkpoints/last.pt"
            found = checkpoints()
            ckpt = gr.Dropdown(found, value=str(Path(main_model)) if Path(main_model).exists() else found[0],
                               label="checkpoint")
            level = gr.Dropdown(ALL_LEVELS, value="1-1", label="level (2-1, 3-1, 4-1 are never seen in training)")
        with gr.Row():
            greedy = gr.Checkbox(False, label="greedy actions")
            saliency = gr.Checkbox(True, label="saliency heat map")
            fps = gr.Slider(2, 60, 20, step=1, label="speed (fps)")
            start = gr.Button("Play", variant="primary")
        image = gr.Image(label="gameplay + model vision")
        status = gr.Textbox(label="status")
        start.click(play, [ckpt, level, greedy, saliency, fps], [image, status])
    demo.queue().launch()


if __name__ == "__main__":
    main()

"""Draw where training games that missed the flag got to, under a picture of each level.

  python docs/draw_failures.py      (reads docs/maps/map_<level>.png and runs/*/episodes.csv)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = [("ppo_cnn", "CNN"), ("ppo_cnn_icm", "CNN + curiosity"),
        ("ppo_transformer", "Transformer"), ("mariomind_v2", "Transformer + curiosity")]
BIN, INK, MUTED, BAR, PIN = 40, "#0b0b0b", "#52514e", "#2a78d6", "#d03b3b"
LEVELS = {
    "1-2": dict(strips=[(0, 1600), (1600, 3200)], spots=[
        (1, 978, 82, "Dead-end alcove"), (2, 1193, 150, "Hit by a Goomba"),
        (3, 2655, 66, "Stuck on top of the exit pipe"), (4, 3052, 24, "Stuck above the Warp Zone")]),
    "1-3": dict(strips=[(0, 1440)], spots=[
        (1, 780, 180, "Jumps too low, falls past the tall platform"), (2, 1264, 180, "Same mistake at a later tall platform")]),
}


def load(level):
    out = []
    for run, name in RUNS:
        e = pd.read_csv(ROOT / "runs" / run / "episodes.csv")
        e = e[(e.step > 2.5e6) & (e.level == level)]
        flag = e.flag.astype(str).eq("True")
        out.append((name, len(e), flag.mean(), e.max_x[~flag].to_numpy()))
    return out


def draw(level, strips, spots):
    img, data = plt.imread(ROOT / "docs" / "maps" / f"map_{level}.png")[32:], load(level)
    width = strips[0][1] - strips[0][0]
    map_h = 15 * 0.82 * 208 / width
    heights = ([map_h] + [0.62] * len(data) + [0.45]) * len(strips)
    fig, axes = plt.subplots(len(heights), 1, figsize=(15, sum(heights) + 1.9), facecolor="white",
                             gridspec_kw=dict(height_ratios=heights, hspace=0.12))
    top = 1 - 1.35 / fig.get_figheight()
    fig.subplots_adjust(left=0.165, right=0.985, top=top, bottom=0.03)
    for s, (a, b) in enumerate(strips):
        block = axes[s * (len(data) + 2):(s + 1) * (len(data) + 2)]
        m = block[0]
        m.set_facecolor("#e9e8e4")
        part = img[:, a:min(b, img.shape[1])]
        m.imshow(part, extent=(a, a + part.shape[1], 208, 0), aspect="auto", interpolation="nearest")
        m.set(xlim=(a, b), ylim=(208, 0), xticks=[], yticks=[])
        for n, x, y, _ in spots:
            if a <= x < b:
                m.plot(x, y, "o", ms=23, mfc=PIN, mec="white", mew=2)
                m.text(x, y, str(n), color="white", ha="center", va="center", fontsize=13, weight="bold")
        for ax, (name, n, rate, xs) in zip(block[1:], data):
            h, edges = np.histogram(xs, bins=np.arange(0, 3241, BIN))
            h = 100 * h / n
            ax.bar(edges[:-1] + BIN / 2, h, width=BIN * 0.86, color=BAR)
            for e, v in zip(edges, h):
                if v >= 8 and a <= e < b:
                    ax.text(e + BIN / 2, v + 4, f"{v:.0f}%", fontsize=10, color=INK, ha="center", va="bottom")
            ax.set(xlim=(a, b), ylim=(0, 150), xticks=[], yticks=[])
            for k in ("top", "left", "right"):
                ax.spines[k].set_visible(False)
            ax.spines["bottom"].set_color("#c3c2b7")
            ax.text(-0.012, 0.5, f"{name}\n{rate:.0%} reach the flag", transform=ax.transAxes, ha="right", va="center",
                    fontsize=10.5, color=INK, linespacing=1.3)
        block[-2].set_xticks(np.arange(a, b + 1, 200))
        block[-2].tick_params(colors=MUTED, length=3, labelsize=9.5)
        block[-1].axis("off")
    H = fig.get_figheight()
    fig.text(0.015, 1 - 0.32 / H, f"World {level}: where Mario's failed games stop", fontsize=18, weight="bold", color=INK, va="center")
    fig.text(0.015, 1 - 0.66 / H, "Bars: % of all training games whose farthest point was there, last 500k steps of each run. "
             "Numbers along the bottom: distance (x).", fontsize=11, color=MUTED, va="center")
    fig.text(0.015, 1 - 0.98 / H, "     ".join(f"{n}  {t}" for n, _, _, t in spots), fontsize=11.5, color=PIN, weight="bold", va="center")
    out = ROOT / "docs" / f"failures_{level}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print(out)


if __name__ == "__main__":
    for lv, kw in LEVELS.items():
        draw(lv, **kw)

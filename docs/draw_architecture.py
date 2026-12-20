"""Draw docs/architecture.{png,svg} in the CS495 Chapter 4 style. Sizes follow envs.py, networks.py and train_ppo.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

NAVY, YELLOW, BLUE, SKY, LIGHT, PANEL = "#141B5A", "#FFFF00", "#0070FF", "#2499F2", "#99C7FF", "#E6F4FD"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "svg.fonttype": "path",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(17, 13.9))
ax.set(xlim=(0, 1700), ylim=(1140, -250))
ax.axis("off")


def text(x, y, s, size=12, color=NAVY, **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=kw.pop("ha", "center"), va="center", zorder=6, **kw)


def box(x, y, w, h, s, fill, size=12, color=None, edge=None):
    """Block centred on y, starting at x."""
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fill,
                                ec=edge or fill, lw=1.8, zorder=4))
    text(x + w / 2, y, s, size, color or ("white" if fill in (NAVY, BLUE) else NAVY))


def panel(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", fc=PANEL, ec=NAVY,
                                lw=2.2, ls=(0, (5, 3)), zorder=1))
    text(x + 16, y - 18, title, 14, weight="bold", ha="left")


def arrow(*pts, head=True):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot(*zip(a, b), color=NAVY, lw=1.8, zorder=3, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=15,
                                 color=NAVY, lw=1.8, shrinkA=0, shrinkB=0, zorder=3))


def curve(a, b, rad):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=14,
                                 color=NAVY, lw=1.8, shrinkA=0, shrinkB=0, zorder=3))


def skip(x0, x1, y, top):
    """Residual connection arching over the blocks, as on the course slides."""
    path = MplPath([(x0, y), (x0, top), (x0 + 40, top), ((x0 + x1) / 2, top), (x1 - 8, top), (x1, top + 12),
                    (x1, y - 17)], [1, 4, 4, 4, 4, 4, 4])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=14, color=NAVY, lw=1.8, fc="none", zorder=3))


def plus(x, y):
    ax.add_patch(Circle((x, y), 17, fc=NAVY, ec=NAVY, zorder=5))
    text(x, y, "+", 16, "white")


# 0. Preprocessing (Deliverable 2 pipeline, envs.make_env)
y = -115
ax.add_patch(Rectangle((58, y - 45), 84, 72, fc="white", ec=NAVY, lw=1.6, zorder=3))
text(100, y - 9, "RGB", 12)
text(100, y + 52, "game screen\n240×256×3", 12)
panel(215, -200, 1060, 170, "Preprocessing  (Deliverable 2 pipeline)")
arrow((142, y), (240, y))
x = 240
for s, w, c in [("Frame skip × 4\n+ max-pool\nlast 2", 180, YELLOW), ("Crop HUD\ntop 32 rows", 160, BLUE),
                ("Grayscale", 150, BLUE), ("Resize\n84×84", 140, BLUE), ("Stack last\n16 frames", 160, NAVY)]:
    box(x, y, w, 84, s, c)
    if x > 240:
        arrow((x - 51, y), (x, y))
    x += w + 51
arrow((x - 51, y), (1380, y), (1380, 22), (96, 22), (96, 118))

# 1. CNN encoder
y = 170
for k in range(4):
    ax.add_patch(Rectangle((52 + 9 * k, y - 48 + 9 * k), 62, 62, fc="white", ec=NAVY, lw=1.6, zorder=3 + k * .1))
text(96, y + 68, "16 frames\n84×84 gray", 12)
panel(215, 85, 985, 190, "CNN encoder  (same weights for each frame)")
arrow((148, y), (240, y))
x, cells = 240, [("Conv 8×8\nstride 4\n32 filters", 125, YELLOW, "20×20×32"), ("Conv 4×4\nstride 2\n64 filters", 125, YELLOW, "9×9×64"),
                 ("Conv 3×3\nstride 1\n64 filters", 125, YELLOW, "7×7×64")]
for s, w, c, out in cells:
    box(x, y, w, 84, s, c)
    arrow((x + w, y), (x + w + 18, y))
    box(x + w + 18, y, 34, 84, "R\ne\nL\nU", BLUE, 10)
    text(x + w / 2 + 26, y + 66, out, 12)
    arrow((x + w + 52, y), (x + w + 76, y))
    x += w + 76
box(x, y, 92, 84, "Flatten", LIGHT)
text(x + 46, y + 66, "3136", 12)
arrow((x + 92, y), (x + 116, y))
box(x + 116, y, 100, 84, "Linear\n256", NAVY)
arrow((x + 216, y), (x + 234, y))
box(x + 234, y, 34, 84, "R\ne\nL\nU", BLUE, 10)
arrow((x + 268, y), (1290, y))
text(1350, y, "16 tokens\nof size 256", 13)

# 2. Transformer
y = 505
arrow((1350, 200), (1350, 325), (50, 325), (50, y), (103, y))
plus(120, y)
ax.add_patch(Circle((120, y + 88), 36, fc=SKY, ec=SKY, zorder=4))
text(120, y + 88, "∽", 24, "white", family="DejaVu Sans")
arrow((120, y + 52), (120, y + 17), head=False)
text(120, y + 148, "Learned\nposition encoding", 12)
panel(215, 395, 800, 200, "Causal Transformer block  (4 heads, pre-norm)")
text(995, 377, "× 2", 18, weight="bold", ha="right")
arrow((137, y), (262, y))
box(262, y, 76, 80, "Norm", BLUE)
arrow((338, y), (398, y))
curve((362, y), (398, y - 24), -.35)
curve((362, y), (398, y + 24), .35)
box(398, y, 150, 84, "Masked\nMulti-Head\nAttention", YELLOW)
arrow((548, y), (588, y))
plus(605, y)
arrow((622, y), (672, y))
box(672, y, 76, 80, "Norm", BLUE)
arrow((748, y), (782, y))
box(782, y, 134, 84, "Feed Forward\n256→512→256\nGELU", NAVY, 10)
arrow((916, y), (950, y))
plus(967, y)
skip(240, 605, y, 425)
skip(646, 967, y, 425)
arrow((984, y), (1050, y))
box(1050, y, 76, 80, "Norm", BLUE)
text(1172, y - 22, "newest\ntoken", 10)
arrow((1126, y), (1218, y), (1218, 440), (1250, 440))
arrow((1218, y), (1218, 570), (1250, 570))
box(1250, 440, 140, 80, "Actor\nLinear +\nSoftmax", LIGHT)
box(1250, 570, 140, 72, "Critic\nLinear", LIGHT)
arrow((1390, 440), (1440, 440))
arrow((1390, 570), (1440, 570))
text(1450, 440, r"$\pi(a\,|\,s)$" + "\n7 actions", 14, ha="left")
text(1450, 570, r"$V(s)$" + "\nstate value", 14, ha="left")

# 3. ICM
panel(215, 735, 1060, 305, "ICM curiosity module  (has its own CNN)")
top, bot = 835, 965
text(108, top, r"$s_t$" + "\nlast 4 frames", 13)
text(108, bot, r"$s_{t+1}$" + "\nnext 4 frames", 13)
arrow((172, top), (245, top))
arrow((172, bot), (245, bot))
box(245, 900, 160, 215, "Encoder φ\n\n4 × Conv 3×3\nstride 2\n32 filters\n+ ELU\n\n(shared)", YELLOW)
for yy, lab in ((top, r"$\phi(s_t)$"), (bot, r"$\phi(s_{t+1})$")):
    arrow((405, yy), (440, yy))
    box(440, yy, 76, 64, "Norm", BLUE)
    text(572, yy - 20, lab, 14)
text(562, bot + 20, "1152", 11)
text(562, top + 20, "1152", 11)
arrow((516, top), (715, top))
arrow((516, bot), (715, bot))
arrow((670, top), (670, bot - 22), (715, bot - 22))
arrow((628, bot), (628, 900), (1075, 900), (1075, top + 42))
box(715, top, 170, 78, "Forward model\n256 → 1152", NAVY)
box(715, bot, 170, 78, "Inverse model\n256 → 7", NAVY)
text(800, 757, r"action $a_t$", 13)
arrow((800, 770), (800, top - 39))
arrow((885, top), (1010, top))
text(947, top - 20, r"$\hat\phi(s_{t+1})$", 15)
box(1010, top, 130, 84, "Prediction\nerror", LIGHT)
arrow((885, bot), (1010, bot))
text(1020, bot, r"guessed action $\hat a_t$" + "\n(helps train φ)", 12, ha="left")

# 4. PPO
box(1430, top, 190, 110, "PPO update\nclipped loss\n+ GAE", YELLOW, 13, edge=NAVY)
arrow((1140, top), (1430, top))
text(1352, top - 24, "curiosity bonus", 12)
text(1352, top + 24, "≈ 0.05 / step", 11)
arrow((1600, 505), (1600, top - 55))
ax.plot([1575, 1600, 1600, 1575], [440, 440, 570, 570], color=NAVY, lw=1.8, zorder=3)
arrow((1525, 975), (1525, top + 55))
text(1525, 1000, "game reward\nΔx − clock − death", 12)

text(850, 1105, "Figure 1 – MarioMind Architecture", 14, "black")
out = Path(__file__).parent
fig.savefig(out / "architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(out / "architecture.svg", bbox_inches="tight", facecolor="white")

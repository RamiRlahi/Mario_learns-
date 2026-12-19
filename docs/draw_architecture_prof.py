"""Draw docs/architecture_prof_style.png in the style of the professor's handwritten CS495 review-set solution."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

INK, HL = "#1B2A7A", "#FFEE00"
plt.rcParams.update({"font.family": ["Segoe Print", "DejaVu Sans"], "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(19, 15.9))
ax.set(xlim=(0, 1900), ylim=(1590, 0))
ax.axis("off")


def text(x, y, s, size=11, **kw):
    kw.setdefault("ha", "center")
    ax.text(x, y, s, fontsize=size, color=INK, va="center", zorder=8, **kw)


def title(x, y, s, size=14):
    text(x, y, s, size, ha="left", bbox=dict(fc=HL, ec="none", pad=2.5))


def rect(x, y, w, h, s="", size=12, fc="white", z=4):
    """Box centred on y, starting at x."""
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=fc, ec=INK, lw=1.6, zorder=z))
    text(x + w / 2, y, s, size)


def panel(x, y0, y1, w, s):
    ax.add_patch(Rectangle((x, y0), w, y1 - y0, fc="none", ec="#F2DD00", lw=4, ls=(0, (6, 2)), zorder=2))
    ax.add_patch(Rectangle((x, y0), w, y1 - y0, fc="none", ec=INK, lw=1, ls=(0, (6, 4)), zorder=3))
    text(x + w / 2, y0 - 24, s, 13, bbox=dict(fc=HL, ec="none", pad=2.5))


def arrow(a, b, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="->", mutation_scale=14,
                                 color=INK, lw=1.5, shrinkA=0, shrinkB=0, zorder=5))


def line(*pts):
    ax.plot(*zip(*pts), color=INK, lw=1.5, zorder=5)


def dots(x, y, gap=15):
    for k in (-1, 0, 1):
        ax.add_patch(Circle((x, y + k * gap), 2.4, fc=INK, ec=INK, zorder=6))


def maps(x, y, s, dims, w=58, h=96):
    for k in (2, 1, 0):
        ax.add_patch(Rectangle((x + 11 * k, y - h / 2 - 11 * k), w, h, fc="white", ec=INK, lw=1.5, zorder=4.5 - .1 * k))
    text(x + w / 2, y, s, 14)
    text(x + w / 2 + 8, y + h / 2 + 22, dims)


def vector(x, y, s, dims, h=170):
    rect(x, y, 30, h)
    text(x + 15, y, s, 13)
    text(x + 15, y + h / 2 + 20, dims)


def neurons(x, y, n, act, h=170, r=17, size=10):
    """Column of neurons 1..n centred on x."""
    ax.add_patch(Rectangle((x - 29, y - h / 2), 58, h, fc="none", ec=INK, lw=1.3, ls=(0, (5, 4)), zorder=4))
    for yy, s in ((y - h / 2 + 25, "1"), (y + h / 2 - 25, str(n))):
        ax.add_patch(Circle((x, yy), r + (4 if n > 999 else 0), fc="white", ec=INK, lw=1.5, zorder=5))
        text(x, yy, s, size if n < 100 else 7.5)
    dots(x, y, 13)
    text(x, y + h / 2 + 18, act)


def plus(x, y):
    ax.add_patch(Circle((x, y), 17, fc="white", ec=INK, lw=1.6, zorder=6))
    text(x, y, "+", 15)


def conv(x, y, n, idx, kernel, stride):
    panel(x, y - 165, y + 165, 190, f"Conv Layer {idx}")
    for yy, k in ((y - 88, 1), (y + 98, n)):
        text(x + 95, yy - 48, rf"$F_{idx}^{{({k})}}$", 15)
        ax.add_patch(Rectangle((x + 18, yy - 32), 154, 64, fc="none", ec=INK, lw=1.2, ls=(0, (5, 4)), zorder=4))
        rect(x + 34, yy, 44, 42, "∗", 17)
        rect(x + 112, yy, 44, 42, "$f$", 16)
        arrow((x + 78, yy), (x + 112, yy))
    dots(x + 95, y - 12)
    text(x + 95, y + 186, f"{n} filters {kernel}, S={stride}, f = ReLU", 10)


def fan_in(a, x, y):
    arrow(a, (x + 18, y - 88))
    arrow(a, (x + 18, y + 98))


def fan_out(x, y, b):
    arrow((x + 172, y - 88), (b, y - 18))
    arrow((x + 172, y + 98), (b, y + 22))


# --- 1. CNN ---------------------------------------------------------------------------------------------------
title(30, 30, "1/ CNN: done for each of the 16 frames")
y = 270
maps(40, y, "$X$", "16 frames\n(84×84×1)", 72, 110)
for x0, n, i, k, s, src, out, name, dims in [
        (195, 32, 1, "8×8", 4, 112, 430, "$C_1$", "(20×20×32)"),
        (590, 64, 2, "4×4", 2, 488, 825, "$C_2$", "(9×9×64)"),
        (985, 64, 3, "3×3", 1, 883, 1220, "$C_3$", "(7×7×64)")]:
    conv(x0, y, n, i, k, s)
    fan_in((src, y), x0, y)
    fan_out(x0, y, out)
    maps(out, y, name, dims)
arrow((1278, y), (1375, y))
text(1338, y - 24, "Flatten", 10)
vector(1375, y, "$Y_0$", "(3136×1)", 210)
arrow((1405, y), (1511, y))
neurons(1540, y, 256, "ReLU", 210)
text(1540, y - 130, "Dense Layer", 13, bbox=dict(fc=HL, ec="none", pad=2.5))
arrow((1569, y), (1670, y))
vector(1670, y, "$e$", "(256×1)", 170)
text(1790, y, "1 frame\n= 256 numbers", 12)

# --- 2. Transformer -------------------------------------------------------------------------------------------
title(30, 530, "2/ Transformer: compares the 16 frames")
y = 745
rect(40, y, 90, 130, "$E$", 16)
text(85, y + 88, "(16×256)")
arrow((130, y), (183, y))
plus(200, y)
rect(172, y + 105, 56, 62, "$P$", 15)
text(200, y + 178, "learned\nposition\n(16×256)", 10)
arrow((200, y + 74), (200, y + 17))
panel(270, 600, 905, 870, "Decoder Block  × 2")
arrow((217, y), (295, y))
rect(295, y, 66, 66, "Norm", 11)
for yy, s in ((y - 72, "head 1"), (y + 72, "head 4")):
    rect(425, yy, 112, 58, s + "\nQ, K, V", 10)
    arrow((361, y), (425, yy))
    arrow((537, yy), (590, y))
dots(481, y)
text(481, y + 124, "Masked attention\n(16×64) per head", 10)
rect(590, y, 70, 66, "$W_m$", 14)
text(625, y + 50, "(16×256)", 10)
arrow((660, y), (703, y))
plus(720, y)
arrow((737, y), (775, y))
rect(775, y, 66, 66, "Norm", 11)
arrow((841, y), (881, y))
neurons(910, y, 512, "GELU", 180)
arrow((939, y), (971, y))
neurons(1000, y, 256, "linear", 180)
arrow((1029, y), (1073, y))
plus(1090, y)
for a, b in ((281, 720), (752, 1090)):
    line((a, y), (a, 622), (b, 622))
    arrow((b, 622), (b, y - 17))
arrow((1107, y), (1175, y))
rect(1175, y, 66, 66, "Norm", 11)
arrow((1241, y), (1330, y))
text(1284, y - 30, "last\ntoken", 10)
vector(1330, y, "$z$", "(256×1)", 150)
arrow((1360, y), (1511, 655))
arrow((1360, y), (1511, 862))
neurons(1540, 655, 7, "softmax", 150)
text(1540, 558, "Actor", 13, bbox=dict(fc=HL, ec="none", pad=2.5))
ax.add_patch(Circle((1540, 862), 18, fc="white", ec=INK, lw=1.5, zorder=5))
text(1540, 862, "1")
text(1540, 900, "linear")
text(1540, 818, "Critic", 13, bbox=dict(fc=HL, ec="none", pad=2.5))
arrow((1569, 655), (1655, 655))
arrow((1558, 862), (1655, 862))
text(1750, 655, "$\\pi$  (7×1)\none probability\nper action", 12)
text(1750, 862, "$V$  (1×1)\nexpected future\nreward", 12)

# --- 3. ICM ---------------------------------------------------------------------------------------------------
title(30, 985, "3/ Curiosity (ICM): only during training")
t, b = 1130, 1420
maps(40, t, "$s_t$", "(84×84×4)", 72, 90)
maps(40, b, "$s_{t+1}$", "(84×84×4)", 72, 90)
panel(195, 1065, 1485, 230, "4 Conv Layers")
for yy in (t, b):
    arrow((112, yy), (222, yy))
    rect(222, yy, 50, 46, "∗", 17)
    arrow((272, yy), (345, yy))
    rect(345, yy, 50, 46, "$f$", 16)
    text(310, yy + 40, "× 4", 12)
text(310, 1275, "same weights\nfor both\n\n32 filters 3×3\nS=2, Pad=1\nf = ELU, then Norm", 10)
arrow((395, t), (500, t))
arrow((395, b), (500, b))
vector(500, t, "$\\phi_t$", "(1152×1)", 130)
vector(500, b, "", "(1152×1)", 130)
text(515, b - 84, "$\\phi_{t+1}$", 14)
panel(720, t - 88, t + 102, 290, "Forward model")
panel(720, b - 88, b + 102, 290, "Inverse model")
arrow((530, t), (771, t))
arrow((530, b), (771, b))
line((600, t), (600, b - 35))
arrow((600, b - 35), (771, b - 35))
text(632, t - 72, "action $a_t$ (7×1)", 11)
arrow((690, t - 56), (771, t - 18))
for yy, n2, act in ((t, 1152, "linear"), (b, 7, "softmax")):
    neurons(800, yy, 256, "ReLU", 135)
    arrow((829, yy), (901, yy))
    neurons(930, yy, n2, act, 135)
arrow((959, t), (1090, t))
vector(1090, t, "$\\hat{\\phi}$", "(1152×1)\npredicted", 130)
arrow((959, b), (1090, b))
text(1205, b, "$\\hat{a}_t$  (7×1)\nguessed action", 12)
arrow((1120, t), (1255, t))
rect(1255, t, 200, 84, "Error\n$\\frac{1}{2}$ mean$(\\hat{\\phi}-\\phi_{t+1})^2$", 11)
line((640, b), (640, 1262), (1355, 1262))
arrow((1355, 1262), (1355, t + 42))
text(1265, 1243, "real $\\phi_{t+1}$", 11)
arrow((1455, t), (1560, t))
text(1690, t, "Curiosity bonus\nabout 0.05 per step\n(added to the game reward)", 12)

text(950, 1570, "MarioMind architecture", 15)
fig.savefig(Path(__file__).parent / "architecture_prof_style.png", dpi=170, bbox_inches="tight", facecolor="white")

import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
out = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
RED, BLUE, GREY, GREEN, YEL, WHITE = "#f6d5d5", "#d6e2f7", "#ececec", "#d9f0d9", "#fdf2c4", "#ffffff"
EXP = "#e8ecf4"

def box(ax, x, y, w, h, text, fc=WHITE, fs=8.8, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010", fc=fc, ec="#222222", lw=1.3, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
def arrow(ax, x0, y0, x1, y1, ls="-", lw=1.3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#222222", lw=lw, ls=ls))
def rect(ax, xc, yc, w, h, fc, label=None, fs=7.4):
    ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fc=fc, ec="#222222", lw=1.2))
    if label: ax.text(xc, yc - h / 2 - 0.008, label, ha="center", va="top", fontsize=fs)

fig, ax = plt.subplots(figsize=(17, 9.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0, 0.985, "Level 1: the whole system. Three frozen image networks, one small trained correction network, one sampler that draws four tries and keeps the best.", fontsize=13, weight="bold")
ax.text(0, 0.953, "Read left to right. Frozen means never trained again. A weight is one learned number. Channels are the layers of numbers at each pixel.", fontsize=10.5)
for x, t in [(0.0, "1. Learned from"), (0.145, "2. The networks, drawn as networks"), (0.625, "3. One picture, in four tries"), (0.845, "4. How it is judged")]:
    ax.text(x, 0.915, t, fontsize=11, weight="bold")

# ---- column 1: data
box(ax, 0.0, 0.795, 0.125, 0.07, "red-only renders\n1 to 3 red objects", RED)
box(ax, 0.0, 0.70, 0.125, 0.07, "blue-only renders\n1 to 3 blue objects", BLUE)
box(ax, 0.0, 0.605, 0.125, 0.07, "empty floor renders", GREY)
box(ax, 0.0, 0.33, 0.125, 0.12, "joint renders\n6,546 train, 728 held out\nk red + k blue,\nred touches blue", GREEN)
box(ax, 0.0, 0.17, 0.125, 0.075, "single-colour renders\nonly (no joint scene)", WHITE, ls="--")

# ---- column 2 top: the experts as one U-Net glyph
ex0 = 0.145
ax.add_patch(FancyBboxPatch((ex0, 0.58), 0.46, 0.30, boxstyle="round,pad=0.004,rounding_size=0.010", fc=EXP, ec="#222222", lw=1.3))
ax.text(ex0 + 0.01, 0.862, "three frozen experts: red, blue, empty floor. Same network, three separate trainings", fontsize=9, weight="bold", va="center")
ax.text(ex0 + 0.01, 0.838, "EDM2-xs U-Net, 124 million weights each, 64 x 64 pictures, count k given to red and blue", fontsize=8.4, va="center")
ax.text(ex0 + 0.01, 0.73, "in: noisy picture\n(64x64x3)\n+ noise level\n+ count k", fontsize=8.0, va="center")
arrow(ax, ex0 + 0.075, 0.715, ex0 + 0.1, 0.715)
hs = [0.13, 0.10, 0.07, 0.045, 0.07, 0.10, 0.13]
xs = [0.255, 0.295, 0.335, 0.375, 0.415, 0.455, 0.495]
labels = ["64x64", "32x32", "16x16", "8x8", "16x16", "32x32", "64x64"]
for x, h, l in zip(xs, hs, labels):
    rect(ax, x, 0.715, 0.026, h, "#cfd8ea", l)
for i in range(3):
    ax.annotate("", xy=(xs[6 - i], 0.715 + hs[i] / 2 + 0.004), xytext=(xs[i], 0.715 + hs[i] / 2 + 0.004),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0, connectionstyle="arc3,rad=-0.08"))
ax.text(0.375, 0.612, "arrows over the top: skip connections carry fine detail across", fontsize=7.4, color="#555555", ha="center")
arrow(ax, 0.512, 0.715, 0.54, 0.715)
ax.text(0.543, 0.715, "out: clean\nguess D\n(64x64x3)", fontsize=8.0, va="center")
ax.text(ex0 + 0.01, 0.590, "squeezes to 8x8 to see the whole scene, then expands back to 64x64", fontsize=7.8, color="#444444")
for y in (0.83, 0.735, 0.64): arrow(ax, 0.125, y, ex0, y)

# ---- column 2 bottom: the correction network
cy = 0.40
ax.add_patch(FancyBboxPatch((ex0, 0.265), 0.46, 0.29, boxstyle="round,pad=0.004,rounding_size=0.010", fc=YEL, ec="#222222", lw=1.3))
ax.text(ex0 + 0.01, 0.535, "the correction: the only trained network. Convolution U-Net, 9.9 M weights", fontsize=8.8, weight="bold", va="center")
ax.text(ex0 + 0.01, 0.51, "in: 12 channels at 64x64 = noisy picture (3) + three experts' guesses (9); best version adds 2 layout maps", fontsize=7.5, va="center")
cxs = [0.21, 0.25, 0.30, 0.34, 0.39, 0.43, 0.48]
chs = [0.11, 0.11, 0.07, 0.07, 0.11, 0.11, 0.11]
cols = ["#f3e3a0", "#f3e3a0", "#e8cf6a", "#e8cf6a", "#f3e3a0", "#f3e3a0", "#d9f0d9"]
for x, h, c in zip(cxs, chs, cols):
    rect(ax, x, cy, 0.026, h, c)
for x, l in [(0.23, "conv, 2 res blocks\n64x64, 192 ch"), (0.32, "pool, 2 res blocks\n32x32, 384 ch"), (0.41, "upsample + skip,\n2 res blocks, 192 ch"), (0.48, "conv to\n3 ch")]:
    ax.text(x, cy - 0.065, l, ha="center", va="top", fontsize=7.2)
ax.annotate("", xy=(0.43, cy + 0.06), xytext=(0.25, cy + 0.06), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0, connectionstyle="arc3,rad=-0.2"))
box(ax, 0.515, 0.40, 0.088, 0.055, "noise level + count\n-> 256 numbers\ninto every block", WHITE, fs=6.8, ls="--")
arrow(ax, 0.515, 0.425, 0.445, 0.425, ls="--")
ax.text(0.515, 0.335, "out: correction\n(3 ch, starts at 0)\n+ centre map (2 ch)", fontsize=7.6, va="center")
ax.text(ex0 + 0.01, 0.283, "no attention: each output pixel sees a 38 x 38 pixel window", fontsize=7.8, color="#444444")
arrow(ax, 0.125, 0.39, ex0, 0.39)

# bottom: weaker copies, counter note
box(ax, 0.145, 0.17, 0.46, 0.065, "weaker copies of the 3 experts, for autoguidance (steps 23 to 31):\nthe same networks trained one eighth as long, on single-colour renders", WHITE, fs=7.6, ls="--")
arrow(ax, 0.125, 0.2, 0.145, 0.2, ls="--")
ax.text(ex0, 0.145, "counter (column 3, beside the pick): a small network trained on joint renders;\nit reads a picture and returns its red and blue counts.", fontsize=7.8, va="top")
ax.text(ex0, 0.095, "FROZEN: the 3 experts and their weaker copies.  TRAINED: the correction and the counter.", fontsize=8.6, weight="bold", color="#8a1f1f", va="top")

# ---- column 3: the sampler
sx0, sx1 = 0.625, 0.82
box(ax, sx0, 0.775, sx1 - sx0, 0.09, "every step: plain sum of the 3 guesses\nD_red + D_blue - D_empty\n+ the correction (second application off late)", fs=8.0)
arrow(ax, 0.605, 0.76, 0.625, 0.80)
arrow(ax, 0.605, 0.50, 0.625, 0.79)
ty = 0.66
ax.text(sx0, ty + 0.06, "32 steps, noise level 80 down to 0.002", fontsize=8.6, weight="bold")
ax.add_patch(Rectangle((sx0, ty), sx1 - sx0, 0.032, fc="#eeeeee", ec="#222222", lw=1.2))
at = lambda s: sx0 + (sx1 - sx0) * s / 32
ax.add_patch(Rectangle((at(23), ty), at(31) - at(23), 0.032, fc="#d9f0d9", ec="#222222", lw=1.0))
for step, label, xx, ha, yy in [(14, "step 14: repair", at(14) - 0.004, "right", 0.60), (18, "step 18: remove\nthe smallest extra", at(18), "center", 0.53), (27, "steps 23 to 31:\nautoguidance", at(27), "center", 0.60)]:
    ax.plot([at(step)] * 2, [ty, yy + 0.004], color="#222222", lw=1.0)
    ax.text(xx, yy, label, fontsize=7.8, ha=ha, va="top")
arrow(ax, 0.72, 0.775, 0.72, 0.695)
box(ax, sx0, 0.37, 0.09, 0.09, "4 tries\n(4 noise seeds,\n4 layouts)", fs=7.8)
box(ax, 0.73, 0.37, 0.09, 0.09, "pick first try:\ncounts right,\nred touches blue", fs=7.6)
arrow(ax, 0.715, 0.415, 0.73, 0.415)
arrow(ax, 0.67, 0.50, 0.67, 0.46)
box(ax, sx0, 0.19, 0.095, 0.12, "layout input:\ntwo maps of\nwhere centres\ngo (training\nscene or rule),\nfed to the\ncorrection", fs=6.8, ls="--")
arrow(ax, 0.67, 0.31, 0.67, 0.37, ls="--")
box(ax, 0.73, 0.27, 0.09, 0.06, "counter\n(learned)", fs=7.6)
arrow(ax, 0.775, 0.33, 0.775, 0.37)
ax.text(sx0, 0.14, "about 1,700 network calls per picture\n(joint model, best of 5: 333)", fontsize=8.6, weight="bold", va="top")

# ---- column 4: judging
box(ax, 0.845, 0.775, 0.15, 0.09, "626 test cases:\nk red + k blue must touch\n(k = 1, 2, 3)", fs=8.2)
box(ax, 0.845, 0.575, 0.15, 0.12, "blind reviewers see\nshuffled, unlabelled\npictures and call counts\nand touching", fs=8.2)
box(ax, 0.845, 0.37, 0.15, 0.14, "numbers: counts right\n(of 626), strict contact\n(of 626), KID (realism,\nlower is closer to real)", fs=8.2)
arrow(ax, 0.82, 0.415, 0.845, 0.44)
arrow(ax, 0.92, 0.775, 0.92, 0.695)
arrow(ax, 0.92, 0.575, 0.92, 0.51)
ax.text(0.845, 0.32, "Best version, blind:\ncounts 617, contact 615,\nKID 176", fontsize=9, weight="bold", va="top")
fig.savefig(f"{out}/zoom-level-1-whole-system.png", dpi=105, bbox_inches="tight"); plt.close(fig)

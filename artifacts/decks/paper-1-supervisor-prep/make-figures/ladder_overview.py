"""Level 0.5, figure 1: the annotated overview. One real case (2 red + 2 blue, seed 20000) followed from the noisy input to the picked output.

Pictures are real run files; the noisy input is the real final picture with illustrative noise added, and says so.
Numbers: counts right 617 of 626 (best version, blind), 520 (one try); sizes from paper1_interaction.py and paper1_joint_model.py.
Feature maps: experts from unet_feature_maps.py (red expert on its own picture; the other experts have the same structure), correction and noisy picture from correction_feature_maps.py (noise level 1).
Usage: python ladder_overview.py <out_dir> <cfm.npz> <ufm.npz>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S, card, trapezoid, line, trace, result_bars

out = sys.argv[1]; cf = np.load(sys.argv[2]); uf = np.load(sys.argv[3])
P = "/datasets/mmolefe/poe_repair_min/paper1/"
K, SEED = 2, 20000
def load(rel): return np.asarray(Image.open(P + rel).convert("RGB")) / 255.0
red = load(f"paper1-first-lone-red/count-{K}/{SEED:06d}.png")
blue = load(f"paper1-first-lone-blue/count-{K}/{SEED:06d}.png")
empty = load("paper1-first-lone-red/mean-empty.png")
psum = load(f"paper1-first-row-plainsum/count-{K}/{SEED:06d}.png")
best = load(f"paper1-d13-pick/both/best-of-4/count-{K}/{SEED:06d}.png")
noisy = cf["noisy"] / 255.0

fig, ax = plt.subplots(figsize=(17.5, 9.9)); ax.set_xlim(0, 17.5); ax.set_ylim(0, 9.9); ax.axis("off")
fig.patch.set_facecolor(S["bg"])
def img(a, x, y, w, ec=None):
    ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec or S["edge"], lw=1.6, zorder=4))
def vol(a, cx, cy, w, sheets, ec, back="#eef2fb"):
    off = 0.045
    for k in range(sheets, 0, -1): ax.add_patch(Rectangle((cx - w / 2 + off * k, cy - w / 2 + off * k), w, w, fc=back, ec=ec, lw=0.8, zorder=2 + (sheets - k) * 0.01))
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=4, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.3, zorder=5))
def bracket(ax, x0, x1, y, text, s):
    ax.plot([x0, x0, x1, x1], [y - 0.14, y, y, y - 0.14], color=s["ink"], lw=1.3, zorder=2)
    ax.text((x0 + x1) / 2, y + 0.12, text, ha="center", va="bottom", fontsize=10.5, weight="bold", color=s["ink"], family=s["font"], linespacing=1.25)
def txt(x, y, t, size=10, weight="normal", ha="center", color=None, va="center"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=size, weight=weight, color=color or S["ink"], family=S["font"], zorder=6, linespacing=1.3)

ax.text(0.1, 9.75, "Figure 1: one request, from noisy input to the picture we keep", fontsize=15, weight="bold", color=S["ink"], family=S["font"], va="top")
ax.text(0.1, 9.3, "Asked for 2 red and 2 blue objects that touch. Blue goes in, green is trained, red comes out, grey is frozen.",
        fontsize=10.5, color=S["ink"], family=S["font"], va="top")

# ---- inputs
bracket(ax, 0.2, 3.1, 8.0, "what goes in", S)
img(noisy, 0.35, 5.0, 2.5, S["cin"])
txt(1.6, 4.5, "noisy picture, 64 x 64 x 3\n(real, at noise level 1)", 8.4)
card(ax, 0.35, 3.0, 2.5, 0.55, "noise level, 80 down to 0.002", S, "in", 8.8)
card(ax, 0.35, 2.25, 2.5, 0.55, "count asked: 2 red, 2 blue", S, "in", 9.5)
card(ax, 0.35, 1.5, 2.5, 0.55, "layout: 2 centre maps", S, "in", 9)

# ---- three frozen experts
bracket(ax, 3.7, 8.0, 8.0, "three frozen experts\n(EDM2-xs U-Net, 124 M weights each)", S)
rows = [("red expert", S["cin"], red, "alone it draws only red", 6.25), ("blue expert", S["cin"], blue, "alone it draws only blue", 4.3), ("empty-floor model", S["fixed"], empty, "alone it draws the bare floor", 2.35)]
for name, ec, im, cap, y in rows:
    # a U drawn as bars: wide-tall at the edges, small in the middle (the real shape: 64, 32, 16, 8, 16, 32, 64)
    xs = [3.9, 4.35, 4.72, 5.09, 5.5]; ws = [0.48, 0.36, 0.26, 0.36, 0.48]; shs = [2, 3, 3, 3, 2]; ks = ["enc64", "enc32", "enc8", "dec32", "dec64"]
    for x, w_, sh, k in zip(xs, ws, shs, ks): vol(uf[k], x, y + 0.65, w_, sh, S["chid"], "#e7f5ea")
    ax.add_patch(FancyArrowPatch((xs[0], y + 1.08), (xs[4], y + 1.08), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=S["fixed"], connectionstyle="arc3,rad=-0.2", zorder=2))
    txt(4.7, y - 0.15, name, 10, "bold")
    img(im, 6.15, y, 1.3, ec=ec)
    txt(6.8, y - 0.15, cap, 8.2)
    line(ax, [(2.9, 5.7 if y > 5 else (4.5 if y > 3 else 3.4)), (3.8, y + 0.65)], S["cin"], 1.1)
    line(ax, [(5.95, y + 0.65), (6.1, y + 0.65)], S["cout"], 1.3)
txt(4.6, 0.62, "stacks are channels at one size; maps drawn are the red expert's", 8.4, color=S["fixed"])

# ---- plain sum
bracket(ax, 8.4, 10.55, 8.0, "the plain sum", S)
ax.add_patch(Circle((9.45, 4.75), 0.42, fc="white", ec=S["edge"], lw=1.6, zorder=3)); txt(9.45, 4.75, "+", 20, "bold")
card(ax, 8.45, 6.35, 2.0, 0.75, "D_red + D_blue\n- D_empty", S, "hid", 10)
img(psum, 8.6, 2.6, 1.7, S["cout"])
txt(9.45, 2.33, "what the sum draws:\n2 dark objects where\n4 were asked", 8.6)
for y in (6.9, 4.95, 3.0):
    line(ax, [(7.5, y + 0.15 if y > 6 else (y + 0.15)), (9.0, 4.75 + (0.25 if y > 6 else (0 if y > 4 else -0.25)))], S["cout"], 1.1)

# ---- correction
bracket(ax, 10.9, 14.0, 8.0, "the correction\n(the only trained network)", S)
for x, w_, sh, k in ((11.5, 0.95, 3, "enc1"), (12.5, 0.7, 5, "mid1"), (13.5, 0.95, 3, "dec1")): vol(cf[k], x, 4.9, w_, sh, S["chid"], "#e7f5ea")
ax.add_patch(FancyArrowPatch((11.5, 5.55), (13.5, 5.55), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=S["fixed"], connectionstyle="arc3,rad=-0.25", zorder=2))
for xa, xb in ((12.0, 12.15), (12.85, 13.0)): line(ax, [(xa, 4.9), (xb, 4.9)], S["chid"], 1.0)
txt(11.5, 3.95, "64x64\n192 ch", 8.3); txt(12.5, 4.0, "32x32\n384 ch", 8.3); txt(13.5, 3.95, "64x64\n192 ch", 8.3)
txt(12.45, 6.65, "small convolution U-Net, 9.9 M weights", 9.5, "bold")
txt(12.45, 6.3, "reads the noisy picture and the 3 guesses (12 channels)", 8.6)
txt(12.45, 2.95, "a traced window: each output pixel sees only a\n38 x 38 pixel window, no attention", 8.6)
# traced window on the plain-sum picture
wpx = 1.7 * 38 / 64
ax.add_patch(Rectangle((8.6 + 0.3, 2.6 + 0.35), wpx, wpx, fill=False, ec=S["accent"], lw=2.0, zorder=6))
line(ax, [(10.3, 2.6 + 0.35 + wpx / 2), (11.0, 4.0)], S["accent"], 1.0, arrow=False, ls=":")
line(ax, [(10.3, 2.8), (11.0, 4.6)], S["cout"], 1.2)
line(ax, [(7.5, 1.45), (10.9, 1.45)], S["cin"], 1.0, ls="--")
txt(9.2, 1.18, "the correction also reads the noisy picture, the count and the noise level", 8.2, color=S["cin"])

# ---- result
bracket(ax, 14.4, 17.3, 8.0, "what comes out", S)
img(best, 14.65, 4.95, 2.3, S["cout"])
txt(15.8, 4.65, "the picture the method keeps\n(best of four tries, picked)", 9)
txt(15.8, 4.2, "2 red + 2 blue, touching", 9.5, "bold")
line(ax, [(14.0, 5.0), (14.6, 6.0)], S["cout"], 1.4)
result_bars(ax, [14.9, 15.7, 16.5], 1.55, [0.0, 0.0, 0.0], ["", "", ""], [S["fout"]] * 3, S)
ax.plot([14.55, 17.2], [1.55, 1.55], color=S["ink"], lw=1.2, zorder=3)
vals = [("ours", 617, "#2b8a3e"), ("joint\nmodel", 612, "#868e96")]
for i, (lab, v, c) in enumerate(vals):
    h = 1.7 * v / 650
    x = 15.2 + 1.0 * i
    ax.add_patch(Rectangle((x - 0.3, 1.55), 0.6, h, fc=c, ec=S["ink"], lw=0.8, zorder=3))
    txt(x, 1.55 + h + 0.15, str(v), 9.5, "bold")
    txt(x, 1.2, lab, 8.0)
txt(15.8, 3.85, "right counts, of 626 unseen requests", 8.4, color=S["fixed"])
ax.text(0.1, 0.3, "Source: supervisor.md (G-06 blind sheet).",
        fontsize=8.2, color=S["fixed"], family=S["font"], va="center")
fig.savefig(f"{out}/ladder-0p5-overview.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

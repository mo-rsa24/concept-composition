"""Where the Langevin corrector can act: training against sampling, and what the correction's target holds.
From paper1_interaction.py (training_loss, interaction_denoiser). Usage: python -I train_vs_sample.py <out.png>"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 8.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 8.4); ax.axis("off")

def box(x, y, w, text, fc="#ffffff", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, 1.05, boxstyle="round,pad=0.02", fc=fc, ec="#222", lw=2, ls=ls))
    ax.text(x + w / 2, y + 0.525, text, ha="center", va="center", fontsize=11.5)

def arrow(x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", lw=1.8))

ax.text(0.1, 8.05, "TRAINING: no sampler, no corrector. One noisy picture, one call, one squared error.", fontsize=14, weight="bold")
for x, w, t, c in [(0.1, 2.5, "clean joint scene x0\n(red touches blue)", "#d9f0d9"),
                   (3.1, 2.5, "add noise directly\nxt = x0 + sigma * noise\nsigma drawn at random", "#ffffff"),
                   (6.1, 3.2, "plain sum (frozen experts)\n+ correction, applied ONCE", "#fdf1c2"),
                   (9.8, 3.0, "compare with x0\n(squared error), update\nthe correction only", "#ffffff")]:
    box(x, 6.6, w, t, c)
for a, b in [(2.62, 3.08), (5.62, 6.08), (9.32, 9.78)]:
    arrow(a, b, 7.12)

ax.text(0.1, 5.8, "SAMPLING: a chain of 32 noise levels. Only here can a corrector be added.", fontsize=14, weight="bold")
box(0.1, 4.35, 2.5, "pure noise\nsigma = 80")
box(3.1, 4.35, 2.5, "plain sum\n+ correction,\napplied TWICE", "#fdf1c2")
box(6.1, 4.35, 3.2, "Heun step to the\nnext noise level")
box(9.8, 4.35, 3.0, "finished picture")
for a, b in [(2.62, 3.08), (5.62, 6.08), (9.32, 9.78)]:
    arrow(a, b, 4.87)
box(6.1, 2.85, 3.2, "Langevin steps\n(tried, not in the method)", ls="--")
ax.annotate("", (7.7, 3.92), (7.7, 4.33), arrowprops=dict(arrowstyle="<->", lw=1.8, ls="--"))

ax.text(0.1, 2.2, "WHAT A PERFECT CORRECTION WOULD HOLD: the joint model's guess minus the plain sum", fontsize=14, weight="bold")
box(0.1, 0.65, 3.0, "plain sum\nof the experts", "#ececec")
box(3.6, 0.65, 3.9, "+ sampling gap\nto the guess of the\nnoised product", "#ffe3c2", ls="--")
box(8.0, 0.65, 3.0, "+ missing\nred-blue interaction", "#ffd0d0", ls="--")
ax.text(11.25, 1.17, "= joint\nguess", fontsize=12.5, va="center", weight="bold")
ax.text(0.1, 0.15, "The two dashed parts are learned as one number. Nothing in training or in any run so far says how big each one is.", fontsize=12)
plt.savefig(sys.argv[1], dpi=140, bbox_inches="tight")

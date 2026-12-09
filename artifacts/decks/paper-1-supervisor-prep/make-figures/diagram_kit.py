"""Small drawing kit shared by the method figures: database cylinder, network icon (bars, as in a U-Net), flame (trainable), snowflake (frozen), text, boxes, arrows.
Pictures follow the paper's own convention: flame = trainable, snowflake = frozen."""
import numpy as np, matplotlib
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Ellipse, Polygon
FONT = "DejaVu Sans"
def text(ax, x, y, s, size=10.5, wt="normal", ha="center", col="#1d2433"): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col, family=FONT, linespacing=1.35, zorder=8)
def box(ax, x, y, w, h, ec="#1d2433", fc="white", ls="-", lw=2): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
def arrow(ax, p, q, col="#1d2433", lw=2.2, ms=16): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col, zorder=5))
def cylinder(ax, x, y, w=1.0, h=1.2, fc="#d0d4ff", ec="#4c4f9c", label=None):
    ax.add_patch(Rectangle((x, y + 0.15 * h), w, 0.7 * h, fc=fc, ec=ec, lw=1.8, zorder=3)); ax.add_patch(Ellipse((x + w / 2, y + 0.15 * h), w, 0.3 * h, fc=fc, ec=ec, lw=1.8, zorder=3)); ax.add_patch(Ellipse((x + w / 2, y + 0.85 * h), w, 0.3 * h, fc=fc, ec=ec, lw=1.8, zorder=4))
    if label: text(ax, x + w / 2, y + 0.5 * h, label, 12, "bold")
def network(ax, x, y, w=1.6, h=1.3, fc="#c9d6ff", ec="#4c4f9c"):
    heights = [1.0, 0.7, 0.4, 0.7, 1.0]; bw = w / 7.5
    for i, hh in enumerate(heights): ax.add_patch(Rectangle((x + i * 1.5 * bw, y + (1 - hh) * h / 2), bw, hh * h, fc=fc, ec=ec, lw=1.6, zorder=3))
def flame(ax, x, y, s=0.32):
    pts = np.array([[0, 0], [0.5, 0.9], [0.9, 0.2], [0.75, -0.55], [0, -1.0], [-0.75, -0.55], [-0.9, 0.2], [-0.45, 0.8]]) * s
    ax.add_patch(Polygon(pts + [x, y], closed=True, fc="#f08c00", ec="#d9480f", lw=1.2, zorder=9)); ax.add_patch(Polygon(pts * 0.5 + [x, y - 0.1 * s], closed=True, fc="#ffe066", ec="none", zorder=10))
def snow(ax, x, y, s=0.3):
    for a in (0, 60, 120):
        t = np.deg2rad(a); ax.plot([x - s * np.cos(t), x + s * np.cos(t)], [y - s * np.sin(t), y + s * np.sin(t)], color="#339af0", lw=2, zorder=9)
def digit_tile(ax, x, y, d, col, w=0.55):
    ax.add_patch(Rectangle((x, y), w, w, fc="black", ec="#868e96", lw=1, zorder=3)); ax.text(x + w / 2, y + w / 2, d, ha="center", va="center", fontsize=15, color=col, weight="bold", zorder=4)

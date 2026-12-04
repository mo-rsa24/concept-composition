"""Shared drawing for the Paper 1 best-method ladder: the cheat-sheet devices (thin outlines, the part in focus glows, frozen
parts fade) in the ladder's own colour key from ../ladder.json, so one meaning keeps one colour at every level."""
import json
from pathlib import Path
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
HERE = Path(__file__).resolve().parent
K = json.loads((HERE.parent / "ladder.json").read_text())["colour_key"]
N = json.loads((HERE.parent / "numbers.json").read_text())
S = dict(bg="white", ink="#222222", edge="#666666", font="DejaVu Sans", fade="#e6e6e6", fadeline="#b5b5b5", glow="#f3b06b",
         cin=K["input"], chid=K["hidden"], cout=K["output"], accent=K["method_own_part"], frozen=K["frozen"], broken=K["broken"],
         fin="#e4edfb", fhid="#dff1e5", fout="#fbe3e3", facc="#fde9d3")

def text(ax, x, y, t, size=10, color=None, weight="normal", ha="center", va="center", style="normal"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=size, color=color or S["ink"], weight=weight, family=S["font"], linespacing=1.3,
            style=style, zorder=6)

def arrow(ax, a, b, color=None, lw=1.3, ls="-", rad=0.0, ms=12, z=2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color or S["edge"], ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1, zorder=z))

def glow(ax, x, y, w, h):
    for pad, al in ((0.14, 0.13), (0.08, 0.22)):
        ax.add_patch(FancyBboxPatch((x - pad, y - pad), w + 2 * pad, h + 2 * pad, boxstyle="round,pad=0.02", color=S["glow"], alpha=al, lw=0, zorder=1))

def box(ax, x, y, w, h, kind="hid", label=None, size=9.5, focus=False, faded=False, dashed=False, weight="normal"):
    ec, fc = {"in": (S["cin"], S["fin"]), "hid": (S["chid"], S["fhid"]), "out": (S["cout"], S["fout"]), "acc": (S["accent"], S["facc"]),
              "plain": (S["edge"], "white")}[kind]
    if faded: ec, fc = S["fadeline"], S["fade"]
    if focus: glow(ax, x, y, w, h)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.3, ls="--" if dashed else "-", zorder=3))
    if label: text(ax, x + w / 2, y + h / 2, label, size=size, weight=weight)

def formula(ax, x, y, t, size=11.5, w=None):
    """A formula in a thin box, the cheat-sheet way (TeX through mathtext)."""
    tt = ax.text(x, y, t, ha="center", va="center", fontsize=size, color=S["ink"], zorder=6,
                 bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=S["edge"], lw=0.9))
    return tt

def unet_glyph(ax, x, y, w, h, colour, faded=False, focus=False, levels=3, label=None, sub=None, size=9.5):
    """A small U: bars down to a bottleneck and back up, skip arrows across."""
    ec = S["fadeline"] if faded else colour
    fc = S["fade"] if faded else "white"
    if focus: glow(ax, x, y, w, h)
    bw = w / (2 * levels + 1) * 0.55
    xs_l = [x + i * w / (2 * levels + 1) for i in range(levels)]
    xs_r = [x + w - bw - i * w / (2 * levels + 1) for i in range(levels)]
    for i in range(levels):
        hh = h * (1 - i * 0.28); yy = y + (h - hh)
        for xx in (xs_l[i], xs_r[i]):
            ax.add_patch(Rectangle((xx, yy), bw, hh, fc=fc, ec=ec, lw=1.1, zorder=3))
        ax.plot([xs_l[i] + bw, xs_r[i]], [yy + hh * 0.75] * 2, color=S["fadeline"] if faded else S["accent"], lw=0.9, zorder=2)
    xb = x + w / 2 - bw / 2; hb = h * (1 - levels * 0.28)
    ax.add_patch(Rectangle((xb, y + h - hb), bw, max(hb, h * 0.12), fc=fc, ec=ec, lw=1.1, zorder=3))
    if label: text(ax, x + w / 2, y - 0.18, label, size=size, weight="bold", color=S["frozen"] if faded else S["ink"], va="top")
    if sub: text(ax, x + w / 2, y - 0.5, sub, size=size - 1.5, color=S["frozen"], va="top")

def picture(ax, a, x, y, w, ec=None, lw=1.4):
    ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec or S["edge"], lw=lw, zorder=4))

def signed(a):
    """A signed 3-channel map shown on grey: zero is grey, scaled by its own largest magnitude."""
    m = np.abs(a).max() or 1.0
    return np.clip(a / m * 0.5 + 0.5, 0, 1), m

def slab(ax, x, y, w, h, depth, kind="hid", label=None, faded=False, focus=False, size=9):
    """A feature map as a 3-D slab: face = spatial size, depth = channels."""
    ec, fc = {"in": (S["cin"], S["fin"]), "hid": (S["chid"], S["fhid"]), "out": (S["cout"], S["fout"]), "acc": (S["accent"], S["facc"])}[kind]
    if faded: ec, fc = S["fadeline"], S["fade"]
    if focus: glow(ax, x, y, w + depth, h + depth * 0.6)
    d, dy = depth, depth * 0.6
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + dy), (x + w + d, y + h + dy), (x + w, y + h)], closed=True, fc=fc, ec=ec, lw=1.0, zorder=3))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + dy), (x + w + d, y + h + dy), (x + w, y + h)], closed=True, fc=fc, ec=ec, lw=1.0, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2, zorder=3))
    if label: text(ax, x + w / 2 + d / 2, y - 0.2, label, size=size, va="top")

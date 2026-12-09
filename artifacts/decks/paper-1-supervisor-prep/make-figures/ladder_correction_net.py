"""Level 0.5, figure 3 (network version): the correction as a network, drawn with stacked channel slabs, the 3 x 3 window, circles for the conditioning layers, and a score panel.
Real pictures and feature maps from correction_feature_maps.py (final version's correction, 2 red + 2 blue request, seed 20000, noise level 1).
Slab face = spatial size, slab depth = channels (number of sheets drawn grows with channels, not to scale). Usage: python ladder_correction_net.py <cfm.npz> <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
d = np.load(sys.argv[1]); out = sys.argv[2]; rms = d["rms"]
W, H = 21, 11.6
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=9, wt="normal", ha="center", c=None, va="center"): ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=8)
def arrow(p, q, c, lw=1.5, ls="-", rad=0.0, ms=11): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=6))
def vol(a, cx, cy, w, sheets, ec, back=None):
    """a stack of `sheets` offset sheets (channels) with the real picture on the front sheet; returns the front sheet's right edge midpoint."""
    off = 0.07
    for k in range(sheets, 0, -1):
        dx, dy = off * k, off * k
        ax.add_patch(Rectangle((cx - w / 2 + dx, cy - w / 2 + dy), w, w, fc=back or "#eef2fb", ec=ec, lw=0.8, zorder=2 + (sheets - k) * 0.01))
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=4, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.8, zorder=5))
    return cx + w / 2 + off * sheets, cy
def window(cx, cy, w, c):
    ax.add_patch(Rectangle((cx - w * 0.27, cy + w * 0.12), w * 0.14, w * 0.14, fill=False, ec=c, lw=1.6, zorder=7))
t(0.2, 11.2, "Figure 3: the correction, the only network we train", 15, "bold", "left")
t(0.2, 10.75, "Real pictures from the 2 red + 2 blue request (seed 20000) at noise level 1. A stack is the channels at one size, shrunk to 3 colours.", 9, ha="left")
# ---- column 1: CLEVR inputs as sheets
t(1.45, 10.2, "what goes in", 11, "bold", c=S["cin"])
ins = [("noisy picture", d["noisy"]), ("red expert's guess", d["g_red"]), ("blue expert's guess", d["g_blue"]), ("empty-floor guess", d["g_empty"])]
ys = [9.0, 7.65, 6.3, 4.95]
for (lab, im), y in zip(ins, ys):
    vol(im, 1.0, y, 1.0, 2, S["cin"]); t(2.3, y + 0.12, lab, 8.6, ha="left"); t(2.3, y - 0.2, "3 channels, 64 x 64", 8, ha="left", c=S["fixed"])
ax.plot([4.55, 4.7, 4.7, 4.55], [ys[0] + 0.45, ys[0] + 0.45, ys[3] - 0.45, ys[3] - 0.45], color=S["cin"], lw=1.6, zorder=2)
t(5.2, 7.6, "joined:\n12 channels", 7.8, "bold", c=S["cin"])
# layout lane
vol(d["layout"], 1.0, 3.25, 1.0, 1, S["cin"]); t(2.3, 3.4, "layout: red and blue object\ncentres a training scene has", 8.4, ha="left"); t(2.3, 2.9, "2 channels, 64 x 64", 8, ha="left", c=S["fixed"])
# ---- column 2: the U as slabs
t(10.0, 10.2, "the correction: a small U-Net, 9.94 million weights", 11, "bold", c=S["chid"])
st = [("conv_in", 6.6, 7.0, 1.45, 3, "first 3 x 3 layer\n12 to 192 channels"), ("enc1", 8.55, 7.0, 1.45, 3, "2 blocks\n64 x 64, 192 ch"),
      ("mid1", 10.7, 5.0, 1.0, 6, "halve, 2 blocks\n32 x 32, 384 ch"), ("dec1", 12.85, 7.0, 1.45, 3, "double, join skip\n(576 ch), 2 blocks\n64 x 64, 192 ch")]
edges = {}
for name, x, y, w, sh, lab in st:
    edges[name] = vol(d[name], x, y, w, sh, S["chid"]); t(x, y - w / 2 - 0.55, lab, 8.2)
window(6.6, 7.0, 1.45, "#d97706"); t(6.9, 8.65, "3 x 3 window\nfeeds one output cell", 7.8, c="#b45309")
arrow((4.75, 6.95), (5.8, 6.95), S["cin"])
arrow((7.5, 7.05), (7.75, 7.05), S["chid"]); arrow((9.1, 6.7), (10.0, 5.6), S["chid"]); arrow((11.3, 5.6), (12.0, 6.5), S["chid"])
ax.add_patch(FancyArrowPatch((8.55, 8.0), (12.85, 8.0), arrowstyle="-|>", mutation_scale=10, lw=1.2, color=S["fixed"], ls="--", connectionstyle="arc3,rad=-0.12", zorder=3))
t(10.7, 8.75, "skip: the 64 x 64 detail is joined on the way up", 8.4, c=S["fixed"])
# one block opened
bx = 8.0; by = 2.55
for i, (a, w) in enumerate([("norm", 0.9), ("scale+shift", 1.35), ("SiLU", 0.8), ("3 x 3 conv", 1.15)]):
    x0 = bx + sum(v + 0.12 for v in [0.9, 1.35, 0.8, 1.15][:i]); ax.add_patch(Rectangle((x0, by - 0.22), w, 0.44, fc="#e7f5ea", ec=S["chid"], lw=1.2, zorder=3)); t(x0 + w / 2, by, a, 7.8)
t(bx + 2.2, by + 0.55, "inside each block (run twice, then the skip is added back)", 8.2, c=S["chid"])
# ---- conditioning as a small network of circles
cx0 = 4.2; cy0 = 1.0
def col(x, n, yc, gap): return [(x, yc + (i - (n - 1) / 2) * gap) for i in range(n)]
c1, c2, c3 = col(5.0, 5, 1.55, 0.28), col(6.0, 4, 1.55, 0.32), col(7.0, 4, 1.55, 0.32)
for a, b in ((c1, c2), (c2, c3)):
    for p in a:
        for q in b: ax.plot([p[0], q[0]], [p[1], q[1]], color="#9db4e3", lw=0.5, zorder=2)
for cl in (c1, c2, c3):
    for p in cl: ax.add_patch(Circle(p, 0.09, fc="white", ec=S["cin"], lw=1.2, zorder=4))
t(5.0, 0.7, "35 numbers", 8, c=S["cin"]); t(6.0, 0.7, "256", 8, c=S["cin"]); t(7.0, 0.7, "256", 8, c=S["cin"])
t(2.4, 1.55, "conditioning network\nnoise level: 32 sine and\ncosine numbers; the count\nasked: 3 numbers", 8.2, c=S["cin"])
arrow((7.2, 1.55), (7.9, 2.35), S["cin"], 1.0, "--"); t(7.0, 2.35, "a scale and a shift per channel,\nfor every block", 7.8, c=S["cin"], ha="right")
# layout joins: its own conv added
ax.add_patch(FancyArrowPatch((1.7, 3.4), (6.0, 6.2), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=S["cin"], ls="--", connectionstyle="arc3,rad=0.25", zorder=6))
t(5.0, 3.95, "its own 3 x 3 layer\n(2 to 192 channels), added\nto the first layer; starts at zero", 8.2, c=S["cin"], ha="left")
# ---- outputs
t(15.35, 10.2, "what comes out", 11, "bold", c=S["cout"])
arrow((13.75, 7.1), (14.45, 7.1), S["chid"]); t(14.1, 7.45, "3 x 3", 7.6, c=S["fixed"])
vol(d["delta_img"], 15.15, 7.1, 1.2, 1, S["accent"]); t(15.15, 6.15, "correction: 3 channels\n(difference, brightened x2)", 8.2, c=S["accent"])
arrow((13.75, 6.5), (14.45, 5.1), S["chid"], 1.0, "--", -0.1); t(14.15, 5.7, "1 x 1", 7.6, c=S["fixed"])
vol(d["centre"], 15.15, 5.0, 1.2, 1, S["cout"]); t(15.15, 4.1, "centre maps: 2 channels\n(where red and blue objects sit)", 8.2)
# ---- column 3: sum + score panel
t(18.4, 10.2, "added to the plain sum", 11, "bold", c=S["accent"])
vol(d["plain"], 18.4, 9.1, 0.95, 1, S["edge"]); t(18.4, 8.4, "plain sum of the guesses", 8)
t(18.4, 8.0, "+", 16, "bold", c=S["accent"])
vol(d["delta_img"], 18.4, 7.1, 0.95, 1, S["accent"]); t(18.4, 6.4, "the correction", 8, c=S["accent"])
t(18.4, 6.0, "=", 16, "bold", c=S["accent"])
vol(d["corrected"], 18.4, 5.1, 0.95, 1, S["cout"]); t(18.4, 4.4, "corrected guess", 8.2, "bold", c=S["cout"])
arrow((15.9, 7.1), (17.8, 7.1), S["accent"], 1.2)
# score panel
px, py, pw, ph = 13.55, 0.45, 7.2, 3.3
ax.add_patch(Rectangle((px, py), pw, ph, fc="#fffaf2", ec="#d97706", lw=1.3, zorder=1))
t(px + 0.15, py + ph - 0.25, "The same step read as a score (which way the picture should move)", 9.4, "bold", ha="left", c="#b45309")
t(px + 0.15, py + ph - 0.65, "score = (guess - noisy picture) / (noise level)^2.\nSo the correction changes the score by correction / (noise level)^2.", 7.9, ha="left")
# toy vector picture, schematic: three points and arrows tip to tail
X0, Y0 = px + 0.7, py + 0.6
ax.add_patch(Circle((X0, Y0), 0.07, fc=S["cin"], ec="none", zorder=6)); t(X0 - 0.05, Y0 - 0.25, "noisy\npicture", 7.6, c=S["cin"])
arrow((X0, Y0), (X0 + 3.1, Y0 + 0.8), S["edge"], 2.0); t(X0 + 1.3, Y0 + 0.75, "plain sum's move", 7.8, c=S["edge"])
arrow((X0 + 3.1, Y0 + 0.8), (X0 + 3.7, Y0 + 1.1), S["accent"], 2.6); t(X0 + 2.6, Y0 + 1.25, "correction", 7.8, c=S["accent"])
ax.add_patch(Circle((X0 + 3.7, Y0 + 1.1), 0.07, fc=S["cout"], ec="none", zorder=6)); t(X0 + 4.4, Y0 + 1.1, "corrected\nguess", 7.6, c=S["cout"])
t(px + 5.4, py + 0.75, f"Real sizes here (root mean square\nover the 4 x 64 x 64 latent numbers):\nplain move {rms[0]:.2f}, correction {rms[1]:.3f}\n(about {100 * rms[1] / rms[0]:.0f} percent of the move)", 7.8, ha="center")
t(px + pw - 0.05, py + 0.12, "arrows schematic, sizes measured", 7.2, ha="right", c=S["fixed"])
# facts
t(0.2, 0.42, "Each output cell sees a 38 x 38 pixel window.", 8, ha="left", c=S["fixed"])
t(0.2, 0.12, "Source: paper1_interaction.py, correction_feature_maps.py.", 7.8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/ladder-0p5-correction-net.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

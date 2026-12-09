"""Level 0.5, figure 2: one frozen expert as a U, each stage showing the real feature map of the red expert for the 2 red picture, seed 20000.

Feature maps from unet_feature_maps.py (npz): the last block of each stage, all channels reduced to 3 colours by principal components.
Sizes and channels from EDM2's training log for the joint model (paper1-joint-rival/edm2/log.txt). Usage: python ladder_expert_u.py <ufm.npz> <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S, card, line

d = np.load(sys.argv[1]); out = sys.argv[2]
fig, ax = plt.subplots(figsize=(17.5, 9.6)); ax.set_xlim(0, 17.5); ax.set_ylim(0, 9.6); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def txt(x, y, t, size=10, weight="normal", ha="center", color=None, va="center"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=size, weight=weight, color=color or S["ink"], family=S["font"], zorder=6, linespacing=1.3)
def img(a, cx, cy, w, ec):
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.8, zorder=4))

txt(0.2, 9.3, "Figure 2: inside one frozen expert, the picture is squeezed, then expanded", 15, "bold", "left")
txt(0.2, 8.85, "Real feature maps of the red expert. Each square is one stage shrunk to 3 colours: similar colours, similar contents.", 10, ha="left")

# stages: key, size px, channels, plain sentence, tile width, centre y
st = [("64", 64, 128, "edges and colours", 1.75, 6.15), ("32", 32, 256, "single objects", 1.35, 5.2), ("16", 16, 384, "how objects sit", 1.0, 4.4), ("8", 8, 512, "the whole scene", 0.7, 3.75)]
xe = [3.0, 4.75, 6.3, 7.55]; xd = [14.5, 12.9, 11.65, 9.85]
img(d["noisy"], 0.95, 6.15, 1.5, S["cin"]); txt(0.95, 5.05, "noisy picture\n64 x 64 x 3", 9)
img(d["clean_guess"], 16.55, 6.15, 1.5, S["cout"]); txt(16.55, 5.05, "clean guess D\n64 x 64 x 3", 9)
line(ax, [(1.75, 6.15), (xe[0] - 0.95, 6.15)], S["cin"], 1.6)
line(ax, [(xd[0] + 0.95, 6.15), (15.75, 6.15)], S["cout"], 1.6)
for (k, px, ch, sent, w, y), xa, xb in zip(st, xe, xd):
    img(d["enc" + k], xa, y, w, S["chid"]); img(d["dec" + k], xb, y, w, S["chid"])
    for x in (xa, xb):
        txt(x, y - w / 2 - 0.3, f"{px} x {px}, {ch} channels", 8.0)
    txt(xa, y - w / 2 - 0.62, sent if k != "8" else "", 8.6, color=S["fixed"])
# the bottom: encoder 8 -> decoder 8
line(ax, [(xe[3] + 0.45, 3.75), (xd[3] - 0.45 - 4.6, 3.75)], S["chid"], 1.6) if False else None
line(ax, [(xe[3] + 0.4, 3.75), (xd[3] - 0.4, 3.75)], S["chid"], 1.6)
txt((xe[3] + xd[3]) / 2, 3.45, "turn", 8.6, color=S["fixed"])
# down arrows between encoder stages, up arrows between decoder stages
for i in range(3):
    ya, yb = st[i][5], st[i + 1][5]; wa, wb = st[i][4], st[i + 1][4]
    line(ax, [(xe[i] + wa / 2 + 0.05, ya - 0.1), (xe[i + 1] - wb / 2 - 0.05, yb + 0.1)], S["chid"], 1.5)
    line(ax, [(xd[i + 1] - wb / 2 - 0.05, yb + 0.1), (xd[i] + wa / 2 + 0.05, ya - 0.1)], S["chid"], 1.5) if False else None
    line(ax, [(xd[i + 1] + wb / 2 + 0.05, yb + 0.1), (xd[i] - wa / 2 - 0.05, ya - 0.1)], S["chid"], 1.5)
txt(4.6, 8.05, "squeeze: each step halves the size", 9.5, "bold", color=S["chid"])
txt(12.4, 8.05, "expand: each step doubles the size", 9.5, "bold", color=S["chid"])
# skips: arcs over the top between same-size stages
for i, (xa, xb, w, y) in enumerate(zip(xe, xd, [s[4] for s in st], [s[5] for s in st])):
    ax.add_patch(FancyArrowPatch((xa + w * 0.1, y + w / 2 + 0.02), (xb - w * 0.1, y + w / 2 + 0.02), arrowstyle="-|>", mutation_scale=9, lw=1.1, color=S["fixed"],
                                 connectionstyle=f"arc3,rad={-0.08 - 0.02 * i}", zorder=2, ls="--" if i else "-"))
txt(8.5, 5.55, "skip arrows (dashed grey): the fine detail seen\non the way down is handed straight across\nto the same size on the way up", 8.8, color=S["fixed"])

# conditioning lane
card(ax, 0.3, 1.0, 3.4, 0.85, "the noise level and the count asked\n(2 red) enter every stage", S, "in", 9.2)
ax.plot([3.7, 15.1], [1.42, 1.42], color=S["cin"], lw=1.4, ls="--", zorder=2)
for i_, (xa_, xb_) in enumerate(zip(xe, xd)):
    y_, w_ = st[i_][5], st[i_][4]
    for x_, off_ in ((xa_, 0.9), (xb_, 0.6)):
        ax.add_patch(FancyArrowPatch((x_, 1.42), (x_, y_ - w_ / 2 - off_), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=S["cin"], zorder=2))
# the opened block
txt(5.2, 2.2, "", 8)
txt(8.5, 0.28, "Each stage is 3 (down) or 4 (up) identical blocks; the 16 x 16 and 8 x 8 stages add self-attention. 124 million weights, frozen.", 8.6, color=S["fixed"])
bx = [4.2, 7.6, 11.0]; steps = ["1. normalise each pixel's\nchannels to unit size", "2. two 3 x 3 convolutions, the\nnoise level and count scale the\nchannels between them", "3. add the result back to the\nblock's input (0.3 branch,\n0.7 input)"]
txt(4.2, 2.55, "one block, opened:", 9.2, "bold", "left", S["chid"]) if False else None
for x, s in zip(bx, steps):
    card(ax, x, 0.62, 3.0, 0.62, s, S, "hid", 8.0)
for a, b in [(bx[0] + 3.0, bx[1]), (bx[1] + 3.0, bx[2])]:
    line(ax, [(a, 0.93), (b, 0.93)], S["chid"], 1.2)
txt(4.2, 1.62, "", 8)
fig.text(0.01, 0.003, "Source: red expert, unet_feature_maps.py.",
         fontsize=8, color=S["fixed"], family=S["font"])
fig.savefig(f"{out}/ladder-0p5-expert-u.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

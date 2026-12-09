"""Level 0.5, figure 3: the correction network (the only trained network) as a small U, with its real inputs, real feature maps and real outputs for one request
(2 red + 2 blue, seed 20000, noise level 1). Structure from paper1_interaction.InteractionNet and paper1_d11_layout.LayoutNet; maps from correction_feature_maps.py.
Usage: python ladder_correction_u.py <cfm.npz> <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S, card, line
d = np.load(sys.argv[1]); out = sys.argv[2]
fig, ax = plt.subplots(figsize=(18, 10.4)); ax.set_xlim(0, 18); ax.set_ylim(0, 10.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=9.4, wt="normal", ha="center", c=None, va="center"): ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
def img(a, cx, cy, w, ec):
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.8, zorder=4))
def arrow(p, q, c, lw=1.5, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=lw, color=c, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=5))
t(0.2, 10.05, "Level 0.5, figure 3: the correction, the only trained network. It adds what the plain sum is missing", 14.5, "bold", "left")
t(0.2, 9.6, "Real pictures: the final version's correction on the 2 red and 2 blue request (seed 20000) at noise level 1. Each square is one stage, its hundreds of channels shrunk to 3 colours. Blue goes in, green is the network, red comes out, orange is what it adds.", 9.4, "normal", "left")
# --- inputs
t(1.55, 9.0, "what goes in", 10.5, "bold", c=S["cin"])
ins = [("noisy picture", d["noisy"], "3 channels"), ("red expert's guess", d["g_red"], "3 channels"), ("blue expert's guess", d["g_blue"], "3 channels"), ("empty-floor guess", d["g_empty"], "3 channels")]
ys = [8.05, 6.75, 5.45, 4.15]
for (lab, im, ch), y in zip(ins, ys):
    img(im, 1.0, y, 1.05, S["cin"]); t(2.35, y + 0.1, lab, 8.6, ha="left"); t(2.35, y - 0.22, ch, 8.2, ha="left", c=S["fixed"])
ax.plot([3.95, 4.1, 4.1, 3.95], [ys[0] + 0.5, ys[0] + 0.5, ys[3] - 0.5, ys[3] - 0.5], color=S["cin"], lw=1.6, zorder=2)
t(4.75, 6.1, "joined:\n12 channels\nat 64 x 64", 8.8, "bold", c=S["cin"])
img(d["layout"], 1.0, 2.7, 1.05, S["cin"]); t(2.35, 2.8, "layout: where each red\nand blue centre goes", 8.6, ha="left"); t(2.35, 2.35, "2 channels", 8.2, ha="left", c=S["fixed"])
# --- the U
t(8.4, 9.0, "the correction: small convolution U-Net, 9.94 million weights", 10, "bold", c=S["chid"])
tiles = [("conv_in", d["conv_in"], 6.4, 6.4, 1.45, "first 3 x 3 layer:\n12 to 192 channels"),
         ("enc1", d["enc1"], 8.2, 6.4, 1.45, "2 blocks\n64 x 64\n192 channels"),
         ("mid1", d["mid1"], 9.55, 4.6, 1.15, "halve the size, 2 blocks\n32 x 32, 384 channels"),
         ("dec1", d["dec1"], 11.3, 6.4, 1.45, "double the size, join skip\n(576 channels), 2 blocks\n64 x 64, 192 channels")]
for name, im, x, y, w, lab in tiles:
    img(im, x, y, w, S["chid"]); t(x, y - w / 2 - 0.45, lab, 8.2)
arrow((5.2, 6.4), (5.65, 6.4), S["cin"]); arrow((7.15, 6.4), (7.45, 6.4), S["chid"]); arrow((8.6, 6.0), (9.05, 5.15), S["chid"]); arrow((10.0, 5.15), (10.6, 5.85), S["chid"])
ax.add_patch(FancyArrowPatch((8.2, 7.2), (11.3, 7.2), arrowstyle="-|>", mutation_scale=10, lw=1.2, color=S["fixed"], ls="--", connectionstyle="arc3,rad=-0.15", zorder=2))
t(9.75, 7.85, "skip: the 64 x 64 detail is joined on the way up", 8.6, c=S["fixed"])
# layout joins
arrow((1.65, 2.55), (6.4, 5.65), S["cin"], 1.3, "--", 0.25); t(4.45, 3.35, "its own 3 x 3 layer\n(2 to 192 channels),\nadded to the first layer;\nstarts at zero", 8.4, ha="left", c=S["cin"])
# conditioning
card(ax, 5.2, 1.15, 5.4, 0.95, "the noise level (32 sine and cosine numbers) and the count asked (3 numbers)\nbecome 256 numbers, which every block turns into a scale and a shift per channel", S, "in", 8.6)
for x in (8.2, 9.55, 11.3): ax.add_patch(FancyArrowPatch((x, 2.1), (x, 3.55 if x == 9.55 else 5.45), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=S["cin"], ls="--", zorder=2))
ax.plot([5.2, 11.3], [2.1, 2.1], color=S["cin"], lw=1.2, ls="--", zorder=2)
# outputs
t(14.0, 9.0, "what comes out", 10.5, "bold", c=S["cout"])
arrow((12.05, 6.4), (13.3, 6.4), S["chid"]); t(12.7, 6.75, "3 x 3\nlayer", 7.8, c=S["fixed"])
img(d["delta_img"], 14.0, 6.4, 1.2, S["accent"]); t(14.0, 5.5, "the correction, 3 channels\n(difference, brightened)", 8.4, c=S["accent"])
img(d["centre"], 14.0, 4.1, 1.2, S["cout"]); t(14.0, 3.2, "centre maps, 2 channels:\nwhere red and blue objects sit\n(1 x 1 layer from the last block)", 8.2)
arrow((11.9, 5.75), (13.3, 4.3), S["chid"], 1.0, "--", -0.1)
# the sum
t(16.6, 9.0, "added to the plain sum", 10.5, "bold", c=S["accent"])
img(d["plain"], 16.6, 7.6, 1.15, S["edge"]); t(16.6, 6.85, "plain sum of the guesses", 8.4)
t(16.6, 6.35, "+", 18, "bold", c=S["accent"])
img(d["delta_img"], 16.6, 5.3, 1.15, S["accent"]); t(16.6, 4.55, "the correction", 8.4, c=S["accent"])
t(16.6, 4.05, "=", 18, "bold", c=S["accent"])
img(d["corrected"], 16.6, 2.95, 1.15, S["cout"]); t(16.6, 2.2, "corrected guess D_new", 8.6, "bold", c=S["cout"])
arrow((14.65, 6.4), (15.35, 5.3), S["accent"], 1.3)
# facts strip
t(0.2, 0.55, "Sizes (from the code): width 192, group norm with 8 groups, each output pixel sees a 38 x 38 pixel window, its last layer starts at zero so at the start it adds nothing. The centre maps train the correction to know where objects are and, in the final version, the layout is given back as input.", 8.2, ha="left", c=S["fixed"])
t(0.2, 0.2, "Sources: paper1-d11-layout/interaction-final.pt (update 13,000) and centre-head-final.pt; structure from paper1_interaction.py (InteractionNet, Block) and paper1_d11_layout.py (LayoutNet); maps by correction_feature_maps.py; layout is a training scene's centre map (count-2/200121).", 8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/ladder-0p5-correction-u.png", dpi=105, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

"""How a label reaches the network, exactly as in the EDM2 networks our method uses (networks_edm2.py: emb_label = MPConv(label_dim, cemb, kernel=[]) at line 215; forward lines 249 to 253: the class label vector goes through that learned linear layer,
is added to the noise embedding, passes SiLU, and every block takes the result to scale its channels; a missing label is the all-zero vector, which gives no contribution; our correction does the same: paper1_interaction.py, noise features joined with a one-hot, two-layer network to 256 values,
a hidden count is an all-zero one-hot). DCFM's paper does not say how its network takes the label; this shows how the masked version would be built in our networks. Look follows the zoom-ladder 'clean cheat-sheet' lookup-table sample.
Usage: python label_to_network.py <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, "make-figures")
from diagram_kit import network
out = sys.argv[1]; INK = "#222222"; GREY = "#d9d9d9"; BLUE = "#a9c4e8"; BLUEE = "#5b82b5"; GREEN = "#9ad68b"; GREENE = "#5ba84e"; ORANGE = "#d4691e"
fig, ax = plt.subplots(figsize=(17, 11)); ax.set_xlim(0, 17); ax.set_ylim(0, 11); ax.axis("off"); fig.patch.set_facecolor("white")
T = lambda x, y, s, size=10.5, wt="normal", ha="center", col=INK: ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col, linespacing=1.35, zorder=8)
def arr(p, q, c=ORANGE, lw=2.2, ls="-"): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=lw, color=c, ls=ls, zorder=5))
def cell(x, y, w, h, fc, ec, txt=None, size=9): ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2, zorder=3)); txt is not None and T(x + w / 2, y + h / 2, txt, size, "bold")
T(0.2, 10.55, "Exactly how the label reaches the network, and what learns", 19, "bold", "left")
T(0.2, 10.1, "No text '0 red' goes in: integers become one-hot vectors, then numbers by a learned table. As in the EDM2 networks we use; DCFM's paper does not say.", 11, ha="left")
# 1 labels
T(1.7, 9.5, "1. The label: two integers", 11.5, "bold", col=BLUEE)
cell(0.4, 8.55, 1.5, 0.6, GREEN, GREENE, "digit = 0", 10); cell(2.1, 8.55, 1.5, 0.6, GREEN, GREENE, "colour = red", 10)
T(1.7, 8.2, "(the colour is the integer 3, say)", 8.6, col="#777777")
T(1.9, 7.85, "2. One-hot: 0s with a single 1", 11, "bold", col=BLUEE)
for i in range(10): cell(0.4 + i * 0.30, 6.9, 0.3, 0.4, BLUE if i == 0 else "white", BLUEE if i == 0 else "#999999", "1" if i == 0 else "0", 8)
T(1.9, 7.5, "digit: 10 values", 8.6, col="#777777")
for i in range(10): cell(0.4 + i * 0.30, 6.25, 0.3, 0.4, BLUE if i == 3 else "white", BLUEE if i == 3 else "#999999", "1" if i == 3 else "0", 8)
T(1.9, 5.95, "colour: 10 values  (joined: 20 numbers)", 8.6, col="#777777")
# 3 lookup table
T(6.4, 9.5, "3. A learned table picks a row", 11.5, "bold", col=BLUEE); T(6.4, 9.2, "its numbers are weights, learned in training", 8.6, col=ORANGE, wt="bold")
for r in range(20):
    y = 8.95 - r * 0.2
    for c in range(8):
        hi = r in (0, 13); cell(5.2 + c * 0.3, y, 0.3, 0.19, BLUE if hi else GREY, BLUEE if hi else "#bbbbbb")
T(5.1, 8.95 + 0.1, "digit rows", 8, ha="right", col="#777777"); T(5.1, 8.95 - 10 * 0.2 + 0.1, "colour rows", 8, ha="right", col="#777777")
arr((3.7, 7.1), (5.1, 9.05)); arr((3.7, 6.45), (5.1, 8.95 - 13 * 0.2 + 0.1))
# 4 add with noise
T(12.2, 9.5, "4. Added to the noise level's numbers", 11.5, "bold", col=BLUEE)
cell(8.3, 8.55, 0.0001, 0.0001, "white", "white")
for c in range(8): cell(8.4 + c * 0.3, 8.0, 0.3, 0.3, BLUE if c % 3 == 0 else "#dbe6f5", BLUEE)
T(9.6, 8.55, "the two picked rows, added: 8 numbers here", 8.6, col="#555555")
T(11.5, 8.15, "+", 18, "bold")
T(12.7, 8.55, "the noise level, as sine and cosine\nfeatures through a small network", 8.6, col="#555555")
for c in range(8): cell(11.9 + c * 0.3, 8.0, 0.3, 0.3, GREEN, GREENE)
arr((8.5, 7.85), (8.5, 7.2)); arr((13.0, 7.85), (13.0, 7.2))
T(10.8, 6.95, "= one vector (SiLU applied): the conditioning", 10, "bold")
for c in range(16): cell(8.5 + c * 0.3, 6.35, 0.3, 0.35, "#f2d7bf", ORANGE)
# network
T(11.0, 5.55, "5. Every block of the network uses it to scale its channels", 11.5, "bold", col=BLUEE)
network(ax, 8.6, 3.55, 3.4, 1.55, fc=GREY, ec="#777777"); T(10.3, 3.3, "the network", 10, "bold")
for k in range(5): arr((9.0 + k * 0.62, 6.25), (9.0 + k * 0.62, 5.8), "#999999", 1.0, ":")
img = np.zeros((6, 6, 3)); img[1:5, 2:4] = (0.95, 0.9, 0.0)
ax.imshow(np.random.default_rng(1).uniform(0, 1, (8, 8, 3)) * 0.55 + img.repeat(1, 0)[:8, :8].mean() * 0, extent=(5.8, 6.9, 3.5, 4.6), zorder=3, interpolation="nearest"); T(6.35, 3.25, "noisy picture\n28 x 28 x 3", 8.6)
arr((7.0, 4.35), (8.5, 4.35), INK, 2.2); ax.imshow(np.random.default_rng(2).uniform(0.35, 0.65, (8, 8, 3)), extent=(13.0, 14.1, 3.5, 4.6), zorder=3, interpolation="nearest"); T(13.55, 3.25, "output: a velocity\n28 x 28 x 3", 8.6)
arr((12.1, 4.35), (12.95, 4.35), INK, 2.2)
T(15.6, 4.3, "the picture itself goes through\nthe blocks; the label does not\ntouch the pixels", 8.4, col="#555555")
# backprop
T(0.2, 2.65, "6. Training: the loss compares the output with the target, and the error flows back", 12, "bold", "left", ORANGE)
ax.add_patch(FancyBboxPatch((0.3, 0.2), 16.4, 2.2, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fff7ef", ec=ORANGE, lw=1.8, zorder=1))
arr((9.4, 3.2), (7.0, 2.45), ORANGE, 2.6, "--"); 
T(0.5, 2.05, "Updated by the loss:", 10, "bold", "left", ORANGE)
T(0.5, 1.6, "- the table's rows that were picked this step (only the 1s' rows get a gradient, like looking up an embedding)", 9.2, "normal", "left")
T(0.5, 1.2, "- the noise level's small network, and every weight inside the blocks", 9.2, "normal", "left")
T(0.5, 0.8, "Not updated: the one-hot (it is data), the picture x_t (it is data), and the frozen experts' weights when they only supply inputs.", 9.2, "normal", "left")
T(9.6, 1.6, "A hidden label is the all-zero vector.\nThe table then adds nothing for it, so\nthe network just sees the other label.\nThe table rows for a value that was\nhidden get no gradient that step.", 9.0, "normal", "left", "#555555")
fig.savefig(f"{out}/label-to-network.png", dpi=100, bbox_inches="tight", facecolor="white"); plt.close(fig)

"""Rung 0.5, figure 03: the accurate counter (CentreCounter in paper1_best_sampler.py) and its real centre maps on the four tries
of seed 20025. Its reads decide which try is kept."""
import json
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from ladder_draw import S, N, HERE, text, arrow, box, formula, picture, slab
R = np.load(HERE / "real_pass.npz"); J = json.loads((HERE / "real_pass.json").read_text()); C = N["case"]
w = J["counter_width"]; thr = J["counter_threshold"]
fig, ax = plt.subplots(figsize=(22, 11)); ax.set_xlim(0, 22); ax.set_ylim(0, 11); ax.axis("off")
text(ax, 0.2, 10.75, "The accurate counter: a small U-Net that marks every object's centre, then counts the marks", 17, weight="bold", ha="left", va="top")
text(ax, 0.2, 10.25, f"{J['counter_weights']:,} weights at base width {w}; trained on rendered scenes; both counts exact on 0.986 of 432 new renders and 0.94 of 1,536 blind-called pictures",
     11, color=S["frozen"], ha="left", va="top")
y64, y32, y16 = 6.6, 4.6, 2.9
slab(ax, 0.5, y64, 1.6, 1.6, 0.1, "in", "input: 6 channels, 64 x 64\nthe picture, and its\ndifference from the empty floor")
L = [(2.9, y64, 1.6, 0.3, f"{w} ch, 64 x 64"), (5.0, y32, 0.8, 0.5, f"{2 * w} ch, 32 x 32"), (6.9, y16, 0.4, 0.8, f"{4 * w} ch, 16 x 16"),
     (8.6, y16, 0.4, 0.8, f"{4 * w} ch, 16 x 16"), (10.3, y32, 0.8, 0.5, f"{2 * w} ch, 32 x 32"), (12.3, y64, 1.6, 0.3, f"{w} ch, 64 x 64")]
for x, y, f, d, lab in L: slab(ax, x, y, f, f, d, "hid", lab)
for (x1, y1, f1, d1, _), (x2, y2, f2, d2, _) in zip(L, L[1:]):
    arrow(ax, (x1 + f1 + d1 + 0.05, y1 + f1 / 2), (x2 - 0.05, y2 + f2 / 2))
arrow(ax, (2.25, y64 + 0.8), (2.85, y64 + 0.8))
arrow(ax, (4.8, y64 + 2.0), (12.4, y64 + 2.0), color=S["accent"], lw=1.3, rad=-0.12); arrow(ax, (5.9, y32 + 1.4), (10.4, y32 + 1.4), color=S["accent"], lw=1.3, rad=-0.15)
text(ax, 8.6, 9.25, "skips join each level back on the way up", 9.5, color=S["accent"])
slab(ax, 14.6, y64, 1.6, 1.6, 0.06, "out", "1x1 conv to 2 maps:\nred centres, blue centres")
arrow(ax, (14.25, y64 + 0.8), (14.55, y64 + 0.8))
text(ax, 15.4, 5.6, "each block: [conv 3x3, GroupNorm, SiLU] twice;\naverage pool down, upsample and join up", 9, color=S["frozen"], va="top")
formula(ax, 18.9, 8.0, r"count = number of local maxima" "\n" rf"of $\mathrm{{sigmoid}}(\mathrm{{map}})$ above {thr}", 11)
# real reads on the four tries
lp = C["learned_per_try"]
text(ax, 0.3, 2.5, "its real maps on the four tries of seed 20025 (asked 2 red, 2 blue):", 11, weight="bold", ha="left")
for j in range(4):
    x = 0.4 + j * 5.4
    picture(ax, R["tries"][j], x, 0.05, 1.7, ec=S["accent"] if j == C["picked_try"] else (S["chid"] if tuple(lp[j]) == (2, 2) else S["cout"]), lw=3 if j == C["picked_try"] else 1.6)
    for c, cm in ((0, "Reds"), (1, "Blues")):
        h = R["heat"][j, c]; h = maximum_filter(h, size=5)
        ax.imshow(h, extent=(x + 1.8 + c * 1.75, x + 3.5 + c * 1.75, 0.05, 1.75), cmap=cm, vmin=0, vmax=1, zorder=3, interpolation="nearest")
        ax.add_patch(plt.Rectangle((x + 1.8 + c * 1.75, 0.05), 1.7, 1.7, fill=False, ec=S["fadeline"], lw=1, zorder=4))
    tag = "PICKED" if j == C["picked_try"] else ("right" if tuple(lp[j]) == (2, 2) else "wrong")
    text(ax, x + 2.6, 1.95, f"try {j}: {lp[j][0]} red, {lp[j][1]} blue, {tag}", 10, weight="bold" if j == C["picked_try"] else "normal",
         color=S["accent"] if j == C["picked_try"] else (S["chid"] if tuple(lp[j]) == (2, 2) else S["cout"]))
text(ax, 21.6, 2.5, "peaks widened 5 pixels for display", 8.5, color=S["frozen"], ha="right")
fig.savefig(HERE / "03-counter.png", dpi=120, bbox_inches="tight", facecolor="white"); fig.savefig(HERE / "03-counter.svg", bbox_inches="tight", facecolor="white"); print("ok")

"""Results B6 (show-not-tell version): where we fall short, as real pictures and small bar pairs. Numbers from supervisor.md (G-06, D44, 7 December 23:55 UTC) and results_limits.py's failure counts.
Failure pictures: first three of each type in seed order from paper1-g06-blind-626 (row correction_layout_given_four_tries). Usage: python results_fall_short.py <out_dir>
"""
import sys, json, numpy as np, matplotlib
src = open(__file__.replace("results_fall_short.py", "results_limits.py")).read().split("fig, ax = plt.subplots")[0]
exec(src)
OURS, JOINT, RED = "#2b8a3e", "#868e96", "#c92a2a"
fig, ax = plt.subplots(figsize=(17, 6.0)); ax.set_xlim(0, 17); ax.set_ylim(1.2, 7.2); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=10, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
def bars(x0, y0, w, h, vals, cols, labels, vmax, fmt="{}", ref=None, reflab=None):
    n = len(vals); bw = w / (n * 1.5)
    for i, (v, c, l) in enumerate(zip(vals, cols, labels)):
        x = x0 + (i + 0.4) * w / n; hh = h * v / vmax
        ax.add_patch(Rectangle((x, y0), bw, hh, fc=c, ec="none", zorder=3)); t(x + bw / 2, y0 + hh + 0.22, fmt.format(v), 10, "bold"); t(x + bw / 2, y0 - 0.3, l, 8.8)
    ax.plot([x0, x0 + w], [y0, y0], color=S["ink"], lw=1.2, zorder=4)
    if ref is not None: ax.plot([x0, x0 + w], [y0 + h * ref / vmax] * 2, color=S["ink"], lw=1, ls="--", zorder=4)
t(0.2, 6.8, "Where our method still fails", 18, "bold"); ax.texts[-1].set_ha("left")
t(0.2, 6.3, "606 of 626 unseen requests are fully right: exact counts, and red touches blue", 12, col=S["chid"]); ax.texts[-1].set_ha("left")
w = 1.55; kinds = [("too many", "too many objects", cnt["too many"]), ("too few", "too few objects", cnt["too few"]), ("not touching", "right counts, not touching", cnt["not touching"])]
for ci, (kind, lab, n) in enumerate(kinds):
    xs = 0.4 + ci * 5.7
    t(xs + 2.4, 5.5, f"{n} of 626", 17, "bold", col=RED); t(xs + 2.4, 4.95, lab, 12, "bold", col=RED)
    for i, x in enumerate([x for x in cases if x["kind"] == kind][:3]):
        px = xs + i * (w + 0.1); im = np.asarray(Image.open(x["path"]).convert("RGB"))
        ax.imshow(im, extent=(px, px + w, 2.7, 2.7 + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((px, 2.7), w, w, fill=False, ec=RED, lw=1.8, zorder=4))
t(0.4, 1.6, "Misses are separate: 7 + 2 + 11 = 20, and 606 + 20 = 626.", 11, col=S["fixed"]); ax.texts[-1].set_ha("left")
fig.savefig(f"{out}/results-b6-where-we-still-fail.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

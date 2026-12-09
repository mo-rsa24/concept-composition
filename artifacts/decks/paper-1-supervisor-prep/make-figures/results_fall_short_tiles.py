"""Results B6 (show-not-tell version): where we fall short, as real pictures and small bar pairs. Numbers from supervisor.md (G-06, D44, 7 December 23:55 UTC) and results_limits.py's failure counts.
Failure pictures: first three of each type in seed order from paper1-g06-blind-626 (row correction_layout_given_four_tries). Usage: python results_fall_short.py <out_dir>
"""
import sys, json, numpy as np, matplotlib
src = open(__file__.replace("results_fall_short.py", "results_limits.py")).read().split("fig, ax = plt.subplots")[0]
exec(src)
OURS, JOINT, RED = "#2b8a3e", "#868e96", "#c92a2a"
fig, ax = plt.subplots(figsize=(17, 11)); ax.set_xlim(0, 17); ax.set_ylim(0, 11); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=10, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
def bars(x0, y0, w, h, vals, cols, labels, vmax, fmt="{}", ref=None, reflab=None):
    n = len(vals); bw = w / (n * 1.5)
    for i, (v, c, l) in enumerate(zip(vals, cols, labels)):
        x = x0 + (i + 0.4) * w / n; hh = h * v / vmax
        ax.add_patch(Rectangle((x, y0), bw, hh, fc=c, ec="none", zorder=3)); t(x + bw / 2, y0 + hh + 0.22, fmt.format(v), 10, "bold"); t(x + bw / 2, y0 - 0.3, l, 8.8)
    ax.plot([x0, x0 + w], [y0, y0], color=S["ink"], lw=1.2, zorder=4)
    if ref is not None: ax.plot([x0, x0 + w], [y0 + h * ref / vmax] * 2, color=S["ink"], lw=1, ls="--", zorder=4)
t(0.2, 10.55, "Where we fall short", 17, "bold"); ax.texts[-1].set_ha("left")
t(0.2, 10.05, "Our final version's misses on the 626 unseen requests", 11, "bold", col=S["chid"]); ax.texts[-1].set_ha("left")
w = 1.5; kinds = [("too many", "too many objects", cnt["too many"]), ("too few", "too few objects", cnt["too few"]), ("not touching", "right count, not touching", cnt["not touching"])]
for ci, (kind, lab, n) in enumerate(kinds):
    xs = 0.4 + ci * 5.6; t(xs + 2.4, 9.55, f"{lab}", 10.5, "bold", col=RED); t(xs + 2.4, 9.15, f"{n} of 626", 12, "bold", col=RED)
    for i, x in enumerate([x for x in cases if x["kind"] == kind][:3]):
        px = xs + i * (w + 0.2); im = np.asarray(Image.open(x["path"]).convert("RGB"))
        ax.imshow(im, extent=(px, px + w, 7.3, 7.3 + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((px, 7.3), w, w, fill=False, ec=RED, lw=1.6, zorder=4))
t(0.2, 6.45, "Where the joint model does better", 11, "bold", col=S["chid"]); ax.texts[-1].set_ha("left")
ty = 2.2; th = 3.0
tiles = [("With all the data", "dashed line: all 626 right"), ("Calls per picture", "cost"), ("Coloured MNIST", "dashed line: all right"), ("How real it looks", "same request"), ("Not read yet", "")]
xs_t = [0.3, 3.65, 7.0, 10.35, 13.7]
for (ttl, sub), x in zip(tiles, xs_t):
    ax.add_patch(Rectangle((x, 0.45), 3.15, 5.65, fc="white", ec=S["fixed"], lw=1.2, zorder=1)); t(x + 1.575, 5.7, ttl, 10.8, "bold"); t(x + 1.575, 5.3, sub, 8.8, col=S["fixed"])
bars(0.75, 1.5, 2.3, 2.5, [617, 612], [OURS, JOINT], ["ours", "joint"], 626, ref=626, reflab=None); t(1.9, 0.8, "counts right", 8.8, col=S["fixed"])
bars(4.1, 1.5, 2.3, 2.5, [1681, 530], [OURS, JOINT], ["ours", "joint"], 1700); t(5.25, 0.8, "network calls", 8.8, col=S["fixed"])
bars(7.4, 1.5, 2.4, 2.5, [0.380, 0.596, 0.987], [S["fixed"], OURS, JOINT], ["plain\nsum", "ours", "joint"], 1.0, fmt="{:.2f}", ref=1.0, reflab=None)
# looks: two pictures
sd = None
key = json.load(open(P + D + "/key.json"))["key"]
def one(row):
    c_ = sorted([e for e in key if e["row"] == row and e["count"] == 2], key=lambda e: e["seed"])[0]; return c_["seed"], np.asarray(Image.open(c_["path"]).convert("RGB"))
sd, oi = one("correction_layout_given_four_tries"); ji = [e for e in key if e["row"] == "joint_layout_given_four_tries" and e["count"] == 2 and e["seed"] == sd]; ji = np.asarray(Image.open(ji[0]["path"]).convert("RGB"))
for im_, lab_, c_, x_ in ((ji, "joint", JOINT, 10.8), (oi, "ours", OURS, 12.15)):
    ax.imshow(im_, extent=(x_, x_ + 1.3, 2.6, 3.9), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x_, 2.6), 1.3, 1.3, fill=False, ec=c_, lw=2, zorder=4)); t(x_ + 0.65, 2.3, lab_, 9.5, "bold", col=c_)
t(11.93, 1.45, "joint model's pictures\nlook closer to real", 9)
for i, lab_ in enumerate(["3 red + 3 blue held\nout of all joint data", "CelebA faces", "X-ray", "a second\ntraining seed"]):
    ax.add_patch(Rectangle((14.0, 4.45 - i * 1.0), 2.55, 0.8, fc="#eeeeee", ec=S["fixed"], lw=1, zorder=3)); t(15.275, 4.85 - i * 1.0, lab_, 9, col=S["fixed"])
fig.savefig(f"{out}/results-b6-where-we-still-fail.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

"""Story picture: what we test and who we test against. Real pictures; counts of the sets from the README and split.json (626 test requests: 134 of 1 + 1, 236 of 2 + 2, 256 of 3 + 3, never used to train or tune; 384 tuning requests choose settings).
Pictures: paper1-g06-blind-626 rows joint_layout_given_four_tries and correction_layout_given_four_tries (first seed of each count in seed order, not chosen for looks), plain sum from paper1-first-row-plainsum.
Usage: python story_evaluation.py <out_dir>
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; P = "/datasets/mmolefe/poe_repair_min/paper1/"; D = "paper1-g06-blind-626"
key = json.load(open(P + D + "/key.json"))["key"]
def first(row, k):
    c = sorted([e for e in key if e["row"] == row and e["count"] == k], key=lambda e: e["seed"])[0]; return c["seed"], np.asarray(Image.open(c["path"]).convert("RGB"))
ours = {k: first("correction_layout_given_four_tries", k) for k in (1, 2, 3)}
jt = {}
for k in (1, 2, 3):
    sd = ours[k][0]; e = [e for e in key if e["row"] == "joint_layout_given_four_tries" and e["count"] == k and e["seed"] == sd]
    jt[k] = np.asarray(Image.open(e[0]["path"]).convert("RGB")) if e else None
s2 = ours[2][0]; plain = np.asarray(Image.open(P + f"paper1-first-row-plainsum/count-2/{s2:06d}.png").convert("RGB"))
W, H = 17, 10
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=10, wt="normal", ha="center", c=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=8)
def img(a, cx, cy, w, ec):
    ax.imshow(a, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=4, interpolation="nearest"); ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=2, zorder=5))
def arrow(p, q, c, lw=2): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=lw, color=c, zorder=6))
t(0.2, 9.6, "What we test, and how reviewers score it", 17, "bold", c=S["ink"]); ax.texts[-1].set_ha("left")
# ---- row 1: the sets
t(0.2, 8.85, "1. 626 requests unseen in training and tuning", 12, "bold", c=S["chid"]); ax.texts[-1].set_ha("left")
ax.add_patch(Rectangle((0.3, 5.5), 3.0, 2.85, fc="#eeeeee", ec=S["fixed"], lw=1.6, zorder=2)); t(1.8, 7.55, "384", 26, "bold", c=S["fixed"]); t(1.8, 6.75, "tuning requests", 10.5, c=S["fixed"]); pass
arrow((3.4, 6.95), (4.1, 6.95), S["fixed"], 1.6); t(3.75, 7.35, "then", 8.5, c=S["fixed"])
ax.add_patch(Rectangle((4.2, 5.5), 12.5, 2.85, fc="white", ec=S["chid"], lw=2, zorder=2))
t(4.5, 8.1, "test requests", 10.5, "bold", c=S["chid"]); ax.texts[-1].set_ha("left")
for i, (k, n) in enumerate(((1, 134), (2, 236), (3, 256))):
    cx = 6.2 + i * 4.4; img(ours[k][1], cx, 7.0, 1.35, S["cout"]); t(cx, 6.1, f"{k} red + {k} blue", 10.5, "bold"); t(cx, 5.78, f"{n} requests", 9.5, c=S["fixed"])
# ---- row 2: who counts
t(0.2, 4.85, "2. Blind reviewers count objects and touching", 12, "bold", c=S["chid"]); ax.texts[-1].set_ha("left")
tiles = [ours[2][1], jt[2], plain, ours[1][1], jt[3], ours[3][1]]; tiles = [x for x in tiles if x is not None][:6:2]
for i, a in enumerate(tiles[:3]):
    img(a, 1.5 + i * 2.4, 3.7, 1.7, S["fixed"]); t(1.5 + i * 2.4, 2.65, "?", 13, "bold", c=S["fixed"])
t(3.9, 2.3, "shuffled, names hidden", 9.5, c=S["fixed"])
arrow((8.9, 3.7), (9.9, 3.7), S["ink"], 2)
ax.add_patch(Rectangle((10.0, 2.95), 3.3, 1.5, fc="#fff7e6", ec=S["accent"], lw=2, zorder=2)); t(11.65, 4.05, "reviewer", 9.5, c=S["accent"]); t(11.65, 3.5, "2 red, 2 blue", 12.5, "bold"); t(11.65, 3.1, "touching", 10.5)
t(15.0, 3.75, "Right means exact counts\nand red touches blue.", 10, c=S["ink"])
# ---- row 3: who we compare
t(0.2, 1.95, "3. The same request is drawn by 3 methods", 12, "bold", c=S["chid"]); ax.texts[-1].set_ha("left")
cols = [(plain, "plain sum of the experts", "no learning", S["fixed"]), (jt[2], "joint model", "trained on scenes where red touches blue", S["cin"]), (ours[2][1], "ours", "frozen experts plus a small correction", S["cout"])]
for i, (a, nm, why, ec) in enumerate(cols):
    cx = 1.0 + i * 5.6; img(a, cx, 0.95, 1.3, ec); t(cx + 0.85, 1.25, nm, 10.5, "bold", ha="left", c=ec); t(cx + 0.85, 0.7, why, 8.8, ha="left")
fig.savefig(f"{out}/story-evaluation.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

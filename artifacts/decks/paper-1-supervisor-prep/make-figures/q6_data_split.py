"""Question 6: where the data comes from, how big it is, which model trains on what, and what is judged on what.
Numbers from facts-new-work.md (question 6): 15,000 red-only, 15,000 blue-only, 5,000 empty, 7,274 joint (6,546 train, 728 held out), 384 tuning, 626 test, 647 sealed, 256 reserved requests.
Pictures: real renders, one per data kind. Usage: python q6_data_split.py <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; P = "/datasets/mmolefe/poe_repair_min/paper1/"
def load(rel): return np.asarray(Image.open(P + rel).convert("RGB")) / 255.0
red = load("paper1-first-lone-red/count-2/020000.png"); blue = load("paper1-first-lone-blue/count-2/020000.png"); empty = load("paper1-first-lone-red/mean-empty.png")
joint = load("paper1-first-render-joint/renders/joint/images/joint_000000.png")
fig, ax = plt.subplots(figsize=(17, 8.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 8.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=11, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def img(a, x, y, w, ec): ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=2, zorder=4))
def box(x, y, w, h, s, ec, fc="white", size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2.2, zorder=3)); t(x + w / 2, y + h / 2, s, size)
def arrow(p, q, c=None, lw=1.8): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=lw, color=c or S["ink"], zorder=5))
t(0.2, 8.0, "Where the data comes from and what each model uses", 19, "bold", "left")
t(0.2, 7.55, "Every scene is rendered by us with the CLEVR generator (Blender 2.78c, 64 by 64 pixels), so the counts are exact.", 12, ha="left")
for x, h in ((0.2, "Data we rendered"), (6.4, "Who trains on it"), (11.9, "What it is judged on")): t(x, 6.95, h, 13, "bold", "left", S["cin"])
rows = [(red, "15,000 red-only scenes", "5,000 each with 1, 2 and 3 red"), (blue, "15,000 blue-only scenes", "5,000 each with 1, 2 and 3 blue"), (empty, "5,000 empty floors", "no objects"), (joint, "7,274 joint scenes", "red touching blue")]
for i, (a, h, sub) in enumerate(rows):
    y = 5.4 - i * 1.5; img(a, 0.2, y, 1.15, S["fixed"] if i < 3 else S["cout"]); t(1.55, y + 0.78, h, 11, "bold", ha="left"); t(1.55, y + 0.35, sub, 9.8, ha="left", col=S["fixed"])
box(6.4, 3.65, 3.9, 2.55, "3 frozen experts\nred, blue, empty floor\n124 million weights each\neach sees 2 million images\nof its own scenes only", S["fixed"], "#f1f3f5")
for i in range(3): arrow((4.7, 6.0 - i * 1.5 + 0.35), (6.35, 5.0 + 0.5 * (1 - i)), S["fixed"], 1.4)
box(6.4, 2.1, 1.85, 1.25, "6,546 joint\nscenes train\nthe correction", "#b45309", "#fff1da", 9.8); box(8.4, 2.1, 1.9, 1.25, "the joint model\n(the rival) trains\non the same 6,546", S["cin"], "#e3ecfb", 9.5)
box(6.4, 0.35, 3.9, 1.1, "728 joint scenes held out: realism\nand copying are checked on these", S["fixed"], "#f6f6f6", 9.8)
arrow((4.7, 2.15), (6.35, 2.7), "#b45309"); arrow((4.7, 1.75), (8.45, 2.05), S["cin"]); arrow((4.7, 1.6), (6.35, 0.9), S["fixed"])
t(11.9, 6.5, "judged on requests, not images: the asked counts plus a starting noise", 10.5, ha="left", col=S["fixed"])
for i, (n, h) in enumerate(((384, "tuning: where settings were chosen"), (626, "test: never used in training or tuning"), (647, "sealed: kept unseen"), (256, "reserved: for the paper's final read"))):
    y = 5.4 - i * 0.95; box(11.9, y, 1.2, 0.72, f"{n}", S["cout"] if n == 626 else S["fixed"], "#e7f5ea" if n == 626 else "white", 13); t(13.25, y + 0.38, h, 10, ha="left")
arrow((10.4, 3.0), (11.85, 5.5), S["chid"], 1.4)
t(11.9, 1.2, "Data-size runs train the correction and the joint model on 500 or 1,000 of the\n6,546 plus 300 validation scenes, counted as 800 and 1,300 joint scenes.", 10, ha="left", col=S["fixed"])
fig.savefig(f"{out}/q6-data-split.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

"""Story picture: same requests, joint model beside ours (G-06 sheet, paper1-g06-blind-626, both given the same layout, four tries picked). Left: first three requests of 3 red + 3 blue (seed order)
where our picture is right and the joint model's is not, by the blind reviewers' calls. Right: how often that happens each way over all 626 (15 ours only, 19 joint only, computed from the calls files).
Usage: python story_qualitative.py <out_dir> <qual.json>
"""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; q = json.load(open(sys.argv[2])); OURS, JOINT = "#2b8a3e", "#868e96"
fig, ax = plt.subplots(figsize=(15, 7.6)); ax.set_xlim(0, 15); ax.set_ylim(0, 7.6); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=12, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
t(0.2, 7.2, "Each method has requests only it gets right", 19, "bold", "left"); t(0.2, 6.7, "Asked for 3 red and 3 blue objects touching, same layout. Fully right means exact counts and touching.", 12, ha="left")
cases = [c for c in q["ow"] if c[1] == 3][:3]
t(0.9, 5.15, "joint\nmodel", 12, "bold", col=JOINT); t(0.9, 2.55, "ours", 12, "bold", col=OURS)
for i, (seed, k, op, jp) in enumerate(cases):
    x = 1.7 + i * 3.0
    for im, y, c in ((jp, 4.0, JOINT), (op, 1.4, OURS)):
        ax.imshow(np.asarray(Image.open(im).convert("RGB")), extent=(x, x + 2.5, y, y + 2.5), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, y), 2.5, 2.5, fill=False, ec=c, lw=2.4, zorder=4))
n = q["n"]
ax.add_patch(Rectangle((11.0, 1.4), 3.8, 5.1, fc="white", ec=S["fixed"], lw=1.2, zorder=1)); t(12.9, 6.1, "Over all 626 requests", 12, "bold")
for v, y, c, lab in ((len(q["ow"]), 4.9, OURS, "only ours fully right"), (19, 2.9, JOINT, "only joint model fully right")):
    t(12.9, y + 0.2, str(v), 40, "bold", col=c); t(12.9, y - 0.75, lab, 11)
t(0.2, 0.45, "Our three examples are the first requests in seed order where ours is right and the joint model is not. Source: paper1-g06-blind-626, calls files.", 8.8, ha="left", col=S["fixed"])
fig.savefig(f"{out}/story-qualitative.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

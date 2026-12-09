"""Story line and claim map, drawn with matplotlib because no Mermaid renderer exists on this node. Content matches diagrams/story-line.mmd and diagrams/claim-map.mmd.
Usage: python story_diagrams.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); fig.patch.set_facecolor("white"); return fig, ax
def box(ax, x, y, w, h, s, fc="white", ec="#222222", ls="-", size=11.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2, ls=ls, zorder=3))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=size, weight="bold" if bold else "normal", family="monospace", color="#111111", linespacing=1.4, zorder=5)
def arrow(ax, p, q, ls="-"): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=1.8, color="#222222", ls=ls, zorder=4))
# story line
fig, ax = canvas(17, 4.2)
steps = ["1. Where we were\nICLR attempt\nand its reviews", "2. Why this problem\ntouching objects\non CLEVR", "3. Who is close\nDCFM and CoInD", "4. Our method\n3 frozen experts\nplus a small\ncorrection", "5. What it achieves\ncounts, touching,\ndata needed, cost", "6. Where it stops\nlimits and\nwhat is pending"]
for i, s in enumerate(steps):
    x = 0.2 + i * 2.8; box(ax, x, 1.2, 2.3, 1.8, s, fc="#eaf1ff" if i == 3 else "white", ec="#a8c7fa" if i == 3 else "#222222", size=9.2)
    if i < 5: arrow(ax, (x + 2.32, 2.1), (x + 2.78, 2.1))
ax.text(0.2, 3.8, "The story in six steps", fontsize=15, weight="bold", family="monospace")
fig.savefig(f"{out}/story-line.png", dpi=100, bbox_inches="tight", facecolor="white"); plt.close(fig)
# claim map
fig, ax = canvas(17, 8.4)
ax.text(0.2, 8.0, "What we claim, and what backs it", fontsize=15, weight="bold", family="monospace")
rows = [("Claim 1\nClose to the joint model\non counts and touching", "617 against 612 exact counts\n614 against 624 touching\n626 unseen requests", "-", "white", "#222222"),
        ("Claim 2\nNeeds far fewer\njoint scenes", "800 scenes: ours by 6, not significant\n1,300 scenes: ours by 14, p 0.035", "-", "white", "#222222"),
        ("Claim 3\nThe price is more compute", "1,681 against 530\nnetwork calls per picture", "-", "white", "#222222"),
        ("Claim 4\nIt still fails sometimes", "20 of 626 requests\n7 too many, 2 too few,\n11 not touching", "-", "white", "#222222"),
        ("Claim 5\nOther data sets", "Coloured MNIST, CoInD split, CelebA: all lost\n(0.60, 0.28, 0.19 against 0.99, 0.85, 0.81)\nX-ray: not run yet", "--", "#fdecec", "#c92a2a")]
for i, (c, e, ls, fc, ec) in enumerate(rows):
    y = 6.2 - i * 1.4; box(ax, 0.2, y, 5.2, 1.1, c, size=10.5); box(ax, 7.4, y, 6.6, 1.1, e, fc=fc, ec=ec, ls=ls, size=10.5); arrow(ax, (5.45, y + 0.55), (7.35, y + 0.55), ls)
box(ax, 14.4, 4.8, 2.4, 1.1, "Pending Friday:\nsecond training\nseed", fc="#f1f3f5", ec="#868e96", ls="--", size=9.5); arrow(ax, (14.05, 5.0), (14.4, 5.2), "--")
fig.savefig(f"{out}/claim-map.png", dpi=100, bbox_inches="tight", facecolor="white"); plt.close(fig)

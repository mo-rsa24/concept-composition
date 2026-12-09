"""Story picture: the ICLR attempt and what the reviews asked, then what this paper does about each ask.
Review points are the ones recorded on 1-lora-correction/report/paper-review/board.md and prze-1, prze-2, prze-3a (reviewers PrzE, UHz6, k4nd; submission 56173).
Ratings are left out until the owner confirms them (open-questions.md). Usage: python story_iclr_reviews.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; OURS = "#2b8a3e"; RED = "#c92a2a"
fig, ax = plt.subplots(figsize=(15, 7.4)); ax.set_xlim(0, 14.2); ax.set_ylim(0, 7.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=12, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def box(x, y, w, h, fc, ec, lw=1.8): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw, zorder=3))
def arr(p, q, c): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=2, color=c, zorder=5))
t(0.2, 7.0, "From the ICLR reviews to this paper", 19, "bold", "left")
box(0.3, 2.6, 3.0, 2.6, "#fff1da", "#b45309"); t(1.8, 4.55, "ICLR 2027", 15, "bold", col="#b45309"); t(1.8, 3.85, "first attempt:\na learned correction\non one large model", 11.5); t(1.8, 2.95, "3 reviewers", 11, col=S["fixed"])
ax.text(5.5, 6.35, "what the reviewers asked", ha="center", fontsize=12.5, weight="bold", color=RED, family=S["font"])
asks = ["Compare with other methods\non the same requests", "List the requests used\nfor training and testing", "Test unseen combinations\nand a third concept"]
for i, a in enumerate(asks):
    y = 4.75 - i * 1.65; box(3.7, y, 3.6, 1.45, "#fdecec", RED); t(5.5, y + 0.72, a, 12); arr((3.3, 3.9), (3.7, y + 0.72), RED)
ax.text(11.1, 6.35, "what this paper does", ha="center", fontsize=12.5, weight="bold", color=OURS, family=S["font"])
does = ["Two frozen experts plus a small correction,\ncompared with the joint model", "Training and test requests listed,\nblind reviewers count the pictures", "626 unseen test requests,\nup to 3 red and 3 blue objects"]
for i, a in enumerate(does):
    y = 4.75 - i * 1.65; box(8.4, y, 5.4, 1.45, "#e7f5ea", OURS); t(11.1, y + 0.72, a, 12); arr((7.3, y + 0.72), (8.4, y + 0.72), OURS)
pass
fig.savefig(f"{out}/story-iclr-reviews.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

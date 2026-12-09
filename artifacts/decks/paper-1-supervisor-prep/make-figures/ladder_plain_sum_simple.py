"""Level 0.5, figure 4 (main-talk version): why the plain sum misses touching objects. Overlap schematic plus four real pictures (2 red + 2 blue, seed 20000).
The full version is ladder_plain_sum.py (appendix). Usage: python ladder_plain_sum_simple.py <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; P = "/datasets/mmolefe/poe_repair_min/paper1/"
def load(rel): return np.asarray(Image.open(P + rel).convert("RGB")) / 255.0
K, SEED = 2, 20000
pics = [(load(f"paper1-first-lone-red/count-{K}/{SEED:06d}.png"), "red expert", "#c92a2a"), (load(f"paper1-first-lone-blue/count-{K}/{SEED:06d}.png"), "blue expert", "#1c5fd6"),
        (load(f"paper1-first-row-plainsum/count-{K}/{SEED:06d}.png"), "plain sum:\n2 objects", S["fixed"]), (load(f"paper1-d13-pick/both/best-of-4/count-{K}/{SEED:06d}.png"), "with correction:\n4 touching objects", "#2b8a3e")]
fig, ax = plt.subplots(figsize=(15, 8)); ax.set_xlim(0, 15); ax.set_ylim(0, 8); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=12, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
t(0.2, 7.6, "Why the plain sum misses touching objects", 19, "bold", "left")
for cx, ec, lab in ((2.3, "#c92a2a", "where red objects can be"), (3.7, "#1c5fd6", "where blue objects can be")):
    for r in (1.05, 0.7, 0.38): ax.add_patch(Ellipse((cx, 5.7), 2.2 * r, 1.8 * r * 1.1, fill=False, ec=ec, lw=2, zorder=3))
ax.add_patch(Ellipse((3.0, 5.7), 0.7, 1.0, fc="#e8a6e8", ec="none", alpha=0.85, zorder=2))
t(1.7, 7.05, "where red objects\ncan be", 11, col="#c92a2a"); t(4.4, 7.05, "where blue objects\ncan be", 11, col="#1c5fd6"); t(3.0, 4.3, "overlap kept by the plain sum", 12, "bold", col="#8a2f8a")
t(9.6, 6.0, "The plain sum keeps only places where both experts agree.\nIt treats red and blue as independent,\nso it does not know how touching changes the scene.", 13, ha="left")
for i, (a, nm, ec) in enumerate(pics):
    x = 0.8 + i * 3.6; ax.imshow(a, extent=(x, x + 2.8, 0.9, 3.7), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, 0.9), 2.8, 2.8, fill=False, ec=ec, lw=2.4, zorder=4)); t(x + 1.4, 0.45, nm, 12, "bold", col=ec)
fig.savefig(f"{out}/ladder-0p5-plain-sum-simple.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

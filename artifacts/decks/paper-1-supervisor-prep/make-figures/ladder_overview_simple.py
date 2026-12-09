"""Level 0.5, figure 1 (main-talk version): five stages, one real picture at each. The full version is ladder_overview.py (appendix).
Pictures: same files as ladder_overview.py (2 red + 2 blue, seed 20000). Usage: python ladder_overview_simple.py <out_dir> <cfm.npz>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; cf = np.load(sys.argv[2]); P = "/datasets/mmolefe/poe_repair_min/paper1/"
def load(rel): return np.asarray(Image.open(P + rel).convert("RGB")) / 255.0
K, SEED = 2, 20000
red = load(f"paper1-first-lone-red/count-{K}/{SEED:06d}.png"); blue = load(f"paper1-first-lone-blue/count-{K}/{SEED:06d}.png"); empty = load("paper1-first-lone-red/mean-empty.png")
psum = load(f"paper1-first-row-plainsum/count-{K}/{SEED:06d}.png"); best = load(f"paper1-d13-pick/both/best-of-4/count-{K}/{SEED:06d}.png"); noisy = cf["noisy"] / 255.0
fig, ax = plt.subplots(figsize=(17, 6.4)); ax.set_xlim(0, 17); ax.set_ylim(1.2, 7.6); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=12, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
def img(a, x, y, w, ec): ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=2, zorder=4))
def arrow(p, q, c): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=2, color=c, zorder=5))
t(0.2, 7.2, "One request, from noise to the picture we keep", 19, "bold", "left"); t(0.2, 6.75, "Asked for 2 red and 2 blue objects that touch", 12, ha="left")
t(1.55, 6.2, "noisy picture", 12, "bold", col=S["cin"]); img(noisy, 0.4, 3.5, 2.3, S["cin"])
t(5.5, 6.2, "3 frozen experts", 12, "bold", col=S["fixed"])
for i, (a, nm) in enumerate(((red, "red"), (blue, "blue"), (empty, "empty floor"))):
    img(a, 3.7 + i * 1.25, 3.5, 1.1, S["fixed"]); t(4.25 + i * 1.25, 3.2, nm, 9.5)
t(9.3, 6.2, "plain sum", 12, "bold", col=S["chid"]); img(psum, 8.2, 3.5, 2.2, S["chid"]); t(9.3, 3.0, "draws 2 objects\ninstead of 4", 11)
t(12.35, 6.2, "small trained\ncorrection", 12, "bold", col="#b45309"); img(cf["delta_img"], 11.4, 3.5, 1.9, "#b45309")
t(15.3, 6.2, "final picture", 12, "bold", col=S["cout"]); img(best, 14.2, 3.5, 2.2, S["cout"]); t(15.3, 3.0, "2 red and 2 blue,\ntouching", 11)
arrow((2.8, 4.6), (3.6, 4.6), S["cin"]); arrow((7.5, 4.05), (8.1, 4.45), S["fixed"]); arrow((10.5, 4.6), (11.3, 4.6), S["chid"]); arrow((13.4, 4.6), (14.1, 4.6), "#b45309")
t(12.35, 3.0, "adds what the sum misses", 10.5, col="#b45309")
t(8.5, 2.0, "3 frozen experts make separate guesses. Only the correction is trained.", 13, "bold"); 
fig.savefig(f"{out}/ladder-0p5-overview-simple.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

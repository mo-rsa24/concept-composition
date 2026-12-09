"""Level 0.5, figure 5 (main-talk version): one denoising step, repeated 32 times, with four phases. The full version is ladder_sampler.py (appendix).
Facts: summary.json of paper1-d13-tries-626/d13-try0-c2 (correction twice on steps 0-15, repair step 14, removal step 18, autoguidance 23-31); step 18 moves 28 percent of the way (noise level 1.174 to 0.845).
Usage: python ladder_sampler_simple.py <out_dir> <cfm.npz>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; d = np.load(sys.argv[2]); P = "/datasets/mmolefe/poe_repair_min/paper1/"
final = np.asarray(Image.open(P + "paper1-d13-pick/both/best-of-4/count-2/020000.png").convert("RGB"))
fig, ax = plt.subplots(figsize=(16, 7.6)); ax.set_xlim(0, 16); ax.set_ylim(0, 7.6); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=12, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.3, zorder=6)
def img(a, x, y, w, ec): ax.imshow(a, extent=(x, x + w, y, y + w), zorder=3, interpolation="nearest"); ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=ec, lw=2, zorder=4))
def arrow(p, q, c, lw=2): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=lw, color=c, zorder=5))
t(0.2, 7.2, "One denoising step, repeated 32 times", 19, "bold", "left")
img(d["noisy"], 0.4, 4.4, 1.9, S["cin"]); t(1.35, 4.05, "noisy picture", 11)
arrow((2.45, 5.35), (3.4, 5.35), S["cin"]); ax.add_patch(Rectangle((3.5, 4.75), 3.6, 1.2, fc="#e7f5ea", ec=S["chid"], lw=2, zorder=3)); t(5.3, 5.35, "frozen experts plus\ntrained correction", 12)
arrow((7.2, 5.35), (8.1, 5.35), S["chid"]); img(d["corrected"], 8.2, 4.4, 1.9, S["cout"]); t(9.15, 4.05, "denoiser guess", 11)
arrow((10.25, 5.35), (11.2, 5.35), "#b45309"); ax.add_patch(Rectangle((11.3, 5.2), 4.0, 0.3, fc="#f0f0f0", ec=S["fixed"], lw=1.2, zorder=3)); ax.add_patch(Rectangle((11.3, 5.2), 4.0 * 0.28, 0.3, fc="#fde8c8", ec="#b45309", lw=1.6, zorder=4)); t(13.3, 5.85, "move 28% of the way", 12, "bold", col="#b45309"); t(13.3, 4.75, "toward the guess", 11)
t(0.2, 3.1, "The 32 steps", 13, "bold", "left", col=S["chid"])
xs = np.linspace(0.6, 15.3, 5); 
phases = [(0.4, 4.9, "steps 0 to 15", "correction applied twice", S["chid"], "#e7f5ea"), (5.0, 7.8, "step 14", "repair missing\nobjects", "#b45309", "#fff1da"), (7.9, 10.7, "step 18", "remove extra\nobjects", "#b45309", "#fff1da"), (10.8, 12.9, "steps 19 to 22", "", S["fixed"], "#f2f2f2"), (13.0, 15.6, "steps 23 to 31", "autoguidance", S["cin"], "#e3ecfb")]
for x0, x1, a, b, ec, fc in phases:
    ax.add_patch(Rectangle((x0, 1.6), x1 - x0, 1.2, fc=fc, ec=ec, lw=2, zorder=3)); t((x0 + x1) / 2, 2.5, a, 11, "bold", col=ec); t((x0 + x1) / 2, 2.0, b, 10.5)
arrow((0.4, 1.25), (15.6, 1.25), S["fixed"], 1.6); t(8.0, 0.8, "4 starting noises, then the best result is chosen", 12)
fig.savefig(f"{out}/ladder-0p5-sampler-simple.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

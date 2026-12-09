"""Level 0.5, figure 5: one denoising step, then the 32-step sampler around it.
Step schedule: EDM2 Heun, 32 noise levels from 80 to 0.002, rho 7 (paper1_sample.sigmas). Recipe facts from paper1-d13-tries-626/d13-try0-c2/summary.json:
correction applied twice on steps 0-15 and once (second pass weight 0.0) on steps 16-31; repair at step 14 (noise level 3.8287) adds missing objects, removal at step 18 (1.1743) takes extra ones away;
autoguidance on steps 23-31 at weight 1.5, guide = the 250-kimg copy of each expert. Pictures from correction_feature_maps.py (seed 20000, noise level 1) and paper1-d13-pick.
Usage: python ladder_sampler.py <cfm.npz> <out_dir>
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
d = np.load(sys.argv[1]); out = sys.argv[2]; rms = d["rms"]
P = "/datasets/mmolefe/poe_repair_min/paper1/"
final = np.asarray(Image.open(P + "paper1-d13-pick/both/best-of-4/count-2/020000.png").convert("RGB"))
N = 32; a = 80 ** (1 / 7); b = 0.002 ** (1 / 7); sig = [(a + i / (N - 1) * (b - a)) ** 7 for i in range(N)] + [0.0]
W, H = 21, 12.2
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def t(x, y, s, size=9, wt="normal", ha="center", c=None, va="center"): ax.text(x, y, s, ha=ha, va=va, fontsize=size, weight=wt, color=c or S["ink"], family=S["font"], linespacing=1.3, zorder=8)
def arrow(p, q, c, lw=1.6, ls="-", ms=12): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls, zorder=6))
def img(a_, cx, cy, w, ec):
    ax.imshow(a_, extent=(cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2), zorder=4, interpolation="nearest")
    ax.add_patch(Rectangle((cx - w / 2, cy - w / 2), w, w, fill=False, ec=ec, lw=1.8, zorder=5))
t(0.2, 11.85, "Figure 5: one denoising step, then the 32 steps that make a picture", 15, "bold", "left")
t(0.2, 11.4, "A is one step on real pictures. B is the 32 steps in a row.", 9.2, ha="left")
# ---------------- A
t(0.2, 10.75, "A. One step: ask the three experts for a guess, add the correction, move part of the way to the guess", 11, "bold", "left", c=S["chid"])
img(d["noisy"], 1.3, 8.8, 1.7, S["cin"]); t(1.3, 7.7, "the picture now:\nnoisy, noise level 1", 8.6)
arrow((2.3, 8.8), (3.6, 8.8), S["cin"], 2.0)
ax.add_patch(Rectangle((3.65, 7.95), 5.4, 1.7, fc="#e7f5ea", ec=S["chid"], lw=2.0, zorder=3))
t(6.35, 9.25, "the denoiser", 10, "bold", c=S["chid"])
t(6.35, 8.5, "red, blue and empty-floor experts (frozen)\nplain sum, then the correction (trained)", 8.6)
t(6.35, 7.7, "this is the network of figures 3 and 4", 8, c=S["fixed"])
img(d["plain"], 10.4, 8.8, 1.2, S["edge"]); arrow((9.05, 8.8), (9.75, 8.8), S["accent"], 1.5, ms=10); t(10.4, 7.95, "plain sum", 8.2)
t(11.35, 8.8, "+", 18, "bold", c=S["accent"]); img(d["delta_img"], 12.3, 8.8, 1.2, S["accent"]); t(12.3, 7.95, "correction", 8.2, c=S["accent"])
t(13.25, 8.8, "=", 18, "bold", c=S["accent"]); img(d["corrected"], 14.3, 8.8, 1.7, S["cout"]); t(14.3, 7.7, "the denoiser's guess, D", 8.6, "bold", c=S["cout"])
# the step bar
t(16.0, 10.2, "the move (noise level 1.174 to 0.845, step 18)", 8.8, "bold", "left")
bx0, bx1, by = 16.0, 20.4, 9.2
ax.add_patch(Rectangle((bx0, by - 0.18), bx1 - bx0, 0.36, fc="#f0f0f0", ec=S["fixed"], lw=1.2, zorder=3))
fr = (sig[18] - sig[19]) / sig[18]
ax.add_patch(Rectangle((bx0, by - 0.18), (bx1 - bx0) * fr, 0.36, fc="#fde8c8", ec=S["accent"], lw=1.6, zorder=4))
t(bx0, by + 0.5, "picture now", 8, ha="center"); t(bx1, by + 0.5, "guess D", 8, ha="center", c=S["cout"]); t(bx0 + (bx1 - bx0) * fr / 2, by - 0.5, f"{fr * 100:.0f}% of the way", 8.4, "bold", c=S["accent"])
t(16.0, 8.2, f"fraction = (1.174 − 0.845) / 1.174 = {fr:.2f}\nthe next picture is the picture now plus\n{fr:.2f} times (guess − picture now)", 8.4, ha="left")
t(0.2, 7.05, f"The bar uses step 18's noise levels; the pictures are at noise level 1.", 8.2, ha="left", c=S["fixed"])
# ---------------- B
t(0.2, 6.35, "B. The 32 steps, from noise level 80 to 0.002, with what our recipe does at each stage", 11, "bold", "left", c=S["chid"])
sx0, sx1, sy = 1.0, 20.2, 5.4; cw = (sx1 - sx0) / N
img(d["layout"], 0.5, sy, 0.7, S["cin"]); t(0.5, sy - 0.62, "layout", 7.8, c=S["cin"])
for i in range(N):
    col = "#fff1da" if i in (14, 18) else ("#e7f5ea" if i < 16 else "#f2f2f2")
    ax.add_patch(Rectangle((sx0 + i * cw, sy - 0.2), cw * 0.92, 0.4, fc=col, ec=S["fixed"], lw=0.8, zorder=3))
    t(sx0 + i * cw + cw * 0.46, sy, str(i), 6.8, c=S["fixed"])
for i in (0, 14, 18, 23, 31):
    t(sx0 + i * cw + cw * 0.46, sy + 0.55, f"{sig[i]:.3g}", 7.8, c=S["ink"])
t(sx0 + 1.3, sy + 0.55, "box: step number; above: noise level", 7.8, ha="left", c=S["fixed"])
img(final, 20.8, sy, 0.7, S["cout"]); t(20.8, sy - 0.62, "result", 7.8, c=S["cout"])
def span(i0, i1, y, lab, col, fill):
    x0 = sx0 + i0 * cw; w = (i1 - i0 + 0.92) * cw
    ax.add_patch(Rectangle((x0, y - 0.17), w, 0.34, fc=fill, ec=col, lw=1.4, zorder=4)); t(x0 + w / 2, y, lab, 8, c=col)
span(0, 15, 4.45, "correction applied twice", S["chid"], "#e7f5ea"); span(16, 31, 4.45, "applied once", S["fixed"], "#f2f2f2")
t(sx0, 4.0, "steps 0 to 15: two applications of the correction. Steps 16 to 31: the second pass has weight 0.0, so one application.", 8, ha="left", c=S["fixed"])
for i, (lab, col) in ((14, ("repair, step 14 (noise level 3.83):\nadd missing objects", "#b45309")), (18, ("removal, step 18 (1.17):\ntake extra objects away", "#b45309"))):
    x = sx0 + i * cw + cw * 0.46; arrow((x, 3.55), (x, sy - 0.25), S["accent"], 1.6, ms=10); t(x + (-1.55 if i == 14 else 1.75), 3.3, lab, 8.2, c=col)
span(23, 31, 2.55, "autoguidance", S["cin"], "#e3ecfb")
t(sx1, 2.05, "steps 23 to 31: each expert's guess is pushed away from a weaker early copy of itself (weight 1.5)", 8, ha="right", c=S["cin"])
ax.add_patch(Rectangle((0.3, 0.55), 20.5, 0.95, fc="white", ec=S["edge"], lw=1.4, zorder=3))
t(0.5, 1.02, "Around all of it: four tries from four starting noises, and a learned counter picks the best try.", 8.4, ha="left")
t(0.2, 0.2, "Source: paper1_sample.sigmas, d13-try0-c2/summary.json.", 7.8, ha="left", c=S["fixed"])
fig.savefig(f"{out}/ladder-0p5-sampler.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

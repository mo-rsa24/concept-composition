"""CFGComposer sampling rule with lambda, and our CLEVR rebuild of it. Paper side (reading note of arXiv 2611.15101, Eqs. 11, 12, Figure 4; second-hand): eps = eps_PoE + lambda (eps_joint - eps_PoE), lambda 0.7;
SRGR 0.9916 at lambda 0.7 (Table II), about 0.915 at lambda 0 and about 0.987 at lambda 1 (read from a plot). Our rebuild (facts-new-work.md, supervisor.md 3 December via the questions file): on 384 tuning requests lambda 0.5, 0.7, 0.9, 1.0 gave
counts right 79, 188, 244, 245, so the rule picked lambda 1.0, the joint model alone; on the 626 test requests our early version lost on counts (351 against 382, p 0.028) and won on contact (572 against 522, p 4.9e-7). Usage: python cfgcomposer_sampling.py <out_dir>
"""
import sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, "make-figures")
from diagram_kit import *
out = sys.argv[1]; W = lambda s, n: "\n".join(textwrap.fill(l, n) for l in s.split("\n"))
fig, ax = plt.subplots(figsize=(17, 9.8)); ax.set_xlim(0, 17); ax.set_ylim(0, 9.8); ax.axis("off"); fig.patch.set_facecolor("#fbfaf6")
text(ax, 0.2, 9.4, "CFGComposer's sampling rule, and what happened when we rebuilt it", 19, "bold", "left")
text(ax, 0.2, 8.95, "At every step it takes the product of the two experts and adds back a fraction lambda of what the joint model says differently.", 12, ha="left")
# left: interpolation line
text(ax, 3.2, 8.35, "One step: slide from the product toward the joint model", 11.5, "bold", col="#1c5fd6")
x0, x1, yy = 0.9, 5.7, 6.4
ax.plot([x0, x1], [yy, yy], color="#1d2433", lw=3, zorder=3)
ax.add_patch(plt.Circle((x0, yy), 0.2, fc="#6b7686", ec="none", zorder=4)); text(ax, x0, yy + 0.65, "the product of\nthe two experts\nlambda = 0", 9, col="#6b7686")
ax.add_patch(plt.Circle((x1, yy), 0.2, fc="#4c4f9c", ec="none", zorder=4)); text(ax, x1, yy + 0.65, "the joint\nmodel alone\nlambda = 1", 9, col="#4c4f9c")
xm = x0 + 0.7 * (x1 - x0); ax.add_patch(plt.Circle((xm, yy), 0.26, fc="#2b8a3e", ec="none", zorder=5)); arrow(ax, (xm, yy - 1.1), (xm, yy - 0.35), "#2b8a3e", 2.6, 14)
text(ax, xm, yy - 1.45, "the paper's choice: lambda = 0.7", 9.6, "bold", col="#2b8a3e")
text(ax, 0.3, 4.2, W("Each step takes the product and adds lambda times the difference between the joint model and the product. Written another way, it is a point on the line between the two (the reading note's own rearrangement).", 62), 9.2, ha="left")
# paper numbers
box(ax, 0.3, 1.45, 6.0, 1.75, "#6b7686", "#f1f3f5"); text(ax, 0.5, 2.95, "The paper's reported SRGR (higher is better)", 10.2, "bold", "left")
for i, (lab, v, note) in enumerate((("lambda 0", "about 0.915", "plot"), ("lambda 0.7", "0.9916", "Table II"), ("lambda 1", "about 0.987", "plot"))):
    text(ax, 0.6 + i * 2.0, 2.4, lab, 9.2, "bold", "left"); text(ax, 0.6 + i * 2.0, 2.0, v, 11.5, "bold", "left", "#2b8a3e" if i == 1 else "#1d2433"); text(ax, 0.6 + i * 2.0, 1.68, "(" + note + ")", 8, "normal", "left", "#6b7686")
# right: our rebuild
box(ax, 6.7, 1.45, 10.0, 7.2, "#d9480f", "#fff7ef"); text(ax, 11.7, 8.35, "Our rebuild on touching objects", 11.5, "bold", col="#d9480f")
text(ax, 6.9, 7.8, "Same rule, with the joint model we trained. Which lambda? We chose on the 384 tuning requests:", 9.6, ha="left")
vals = [("0.5", 79), ("0.7", 188), ("0.9", 244), ("1.0", 245)]
for i, (lab, v) in enumerate(vals):
    x = 7.4 + i * 1.5; h = 2.6 * v / 245; ax.add_patch(Rectangle((x, 4.4), 1.0, h, fc="#e8590c" if lab != "1.0" else "#2b8a3e", ec="none", zorder=3)); text(ax, x + 0.5, 4.4 + h + 0.22, str(v), 10, "bold"); text(ax, x + 0.5, 4.15, "lambda " + lab, 9)
ax.plot([7.2, 13.2], [4.4, 4.4], color="#1d2433", lw=1.2, zorder=4); text(ax, 7.2, 7.15, "requests with the right counts, of 384", 8.8, ha="left", col="#6b7686")
text(ax, 13.5, 6.2, W("The rule picked lambda 1.0: the joint model alone. Adding the product of experts back did not help.", 26), 9.6, ha="left", col="#2b8a3e")
text(ax, 6.9, 3.35, "Against that joint model on the 626 test requests, our early version:", 9.8, "bold", "left")
text(ax, 6.9, 2.8, "- lost on counts: 351 against 382 (p 0.028)", 10, ha="left", col="#c92a2a"); text(ax, 6.9, 2.35, "- won on contact: 572 against 522 (p 4.9e-7)", 10, ha="left", col="#2b8a3e")
text(ax, 6.9, 1.8, "These were an earlier version of our method; the final version is compared with the joint model elsewhere.", 8.6, ha="left", col="#6b7686")
box(ax, 0.3, 0.1, 16.4, 1.05, "#1d2433", "white"); text(ax, 0.5, 0.82, "Two cautions", 10, "bold", "left", "#1c5fd6")
text(ax, 0.5, 0.4, "Their lambda was chosen on the same metrics they report, and most of the gain is already at lambda 1. Their product baseline uses guidance weights of about 1.92 and 3.08\nwhere the plain product has 1 and 1, so the gap is not a clean interaction estimate (reading note; second-hand).", 8.7, ha="left")
fig.savefig(f"{out}/cfgcomposer-sampling.png", dpi=100, bbox_inches="tight", facecolor="#fbfaf6"); plt.close(fig)

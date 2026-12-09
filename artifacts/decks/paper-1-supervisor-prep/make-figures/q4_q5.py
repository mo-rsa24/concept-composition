"""Question 4 (prior work and what we compare against) and question 5 (significance).
Facts from facts-new-work.md Q4 and Q5, as of 9 December 2026 (statuses may have moved). Differences are ours minus the joint model in requests with exact counts, of 626.
Usage: python q4_q5.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); fig.patch.set_facecolor(S["bg"]); return fig, ax
def T(ax, x, y, s, size=11, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def B(ax, x, y, w, h, ec, fc="white", ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2, ls=ls, zorder=2))
# Q4
fig, ax = canvas(17, 9.2)
T(ax, 0.2, 8.8, "Other papers, and who we compare against", 19, "bold", "left")
T(ax, 0.2, 8.35, "On our own task we run the rivals ourselves. On their tasks we run our method in their setup and compare with their printed numbers.", 12, ha="left")
B(ax, 0.2, 4.0, 8.0, 3.8, S["chid"], "#e7f5ea"); T(ax, 4.2, 7.45, "On our task (CLEVR touching objects): we run them", 12, "bold", col=S["chid"])
for i, s in enumerate(("the joint model: the main rival", "the plain sum (Composable Diffusion)", "SuperDiff and pasting", "Langevin correctors (Du et al.)", "a CFGComposer-style mixture")):
    T(ax, 0.5, 6.85 - i * 0.55, "-  " + s, 11, ha="left")
B(ax, 8.6, 0.3, 8.2, 7.5, S["cin"], "#e3ecfb"); T(ax, 12.7, 7.45, "On their tasks: our method in their setup", 12, "bold", col=S["cin"])
st = [("Coloured MNIST (DCFM, CoInD)", "D44 done, a loss: digit and colour both right\n0.596 against 0.987 for the joint model", "#c92a2a"), ("Coloured MNIST, best recipe and CoInD's harder split", "D44b: 0.853 against 0.994 for the joint model\nD44c: 0.280 against 0.848; both lost", "#c92a2a"),
      ("CelebA (CoInD)", "D46 done, a loss: 0.189 against 0.814", "#c92a2a"), ("Shapes3D (CoInD)", "D47 waiting on the owner's yes to a download", S["fixed"]), ("Chest X-ray (DCFM)", "D45 written, not approved", S["fixed"])]
for i, (a, b, c) in enumerate(st):
    y = 6.5 - i * 1.3; T(ax, 8.9, y + 0.3, a, 11, "bold", ha="left"); T(ax, 8.9, y - 0.2, b, 10.2, ha="left", col=c)
B(ax, 0.2, 0.3, 8.0, 3.4, S["fixed"], "#f1f3f5"); T(ax, 4.2, 3.35, "Neighbours in the literature", 12, "bold", col=S["fixed"])
for i, s in enumerate(("Composable Diffusion, Reduce Reuse Recycle", "SuperDiff, Bradley's projective composition", "DCFM, CoInD, CFGComposer", "Correction Training")):
    T(ax, 0.5, 2.75 - i * 0.55, "-  " + s, 10.8, ha="left")
T(ax, 8.9, 0.75, "DCFM has no public code, so those comparisons use its printed numbers\nand the settings differ. Statuses as of 9 December.", 9.3, ha="left", col=S["fixed"])
fig.savefig(f"{out}/q4-prior-work.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
# Q5
fig, ax = canvas(17, 8.2)
T(ax, 0.2, 7.8, "What the result is worth", 19, "bold", "left")
T(ax, 0.2, 7.35, "When joint examples are scarce, frozen experts plus a small correction count objects better than a joint model trained on the same few examples.", 12, ha="left")
T(ax, 0.3, 6.75, "Ours minus the joint model, requests with exact counts (of 626). Right of the line: ours is better.", 11, "bold", "left", S["cin"])
rows = [("800 scenes: ours (no augmentation)\nagainst the joint model's plain recipe", 19, "603 v 584, p 0.006"), ("1,300 scenes: ours (augmented)\nagainst the joint model's augmented", 18, "605 v 587, p 0.011"), ("800 scenes: each side's better recipe", 6, "603 v 597, p 0.21"), ("1,300 scenes: each side's better recipe", 14, "605 v 591, p 0.035"), ("All 6,546 scenes (G-06)", 5, "617 v 612, a near tie")]
x0, sc = 6.3, 0.2
ax.plot([x0, x0], [2.9, 6.4], color=S["ink"], lw=1.5, zorder=3); T(ax, x0, 2.65, "0", 10)
for i, (a, d, p) in enumerate(rows):
    y = 5.9 - i * 0.65; T(ax, 0.3, y, a, 10.5, ha="left"); ax.add_patch(Rectangle((x0, y - 0.2), d * sc, 0.4, fc=S["chid"] if d >= 14 else "#a8d5b4", ec="none", zorder=3)); T(ax, x0 + d * sc + 0.15, y, f"+{d}   {p}", 10.3, "bold", "left")
B(ax, 0.2, 0.3, 16.6, 1.9, "#b45309", "#fff1da"); T(ax, 0.5, 1.85, "Where it does not hold", 12, "bold", "left", "#b45309")
T(ax, 0.5, 1.2, "With all the data the joint model ties on counts and is better at touching (contact 624 against 614). On Coloured MNIST and the other outside data sets the joint model wins.\nA second training seed (D30c) lands Friday 11 December. Every p is an exact one-sided McNemar test on paired requests.\nThe first two wins are the pairings where the joint model had its weaker recipe.", 10.2, ha="left")
fig.savefig(f"{out}/q5-significance.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

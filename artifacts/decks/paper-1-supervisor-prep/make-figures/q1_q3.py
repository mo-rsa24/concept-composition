"""Question 1 (what happened to the LoRA idea) and question 3 (what is different).
Facts from facts-new-work.md (Q1, Q3) and the closest-methods comparison (row by row table). No numbers beyond those named there.
Usage: python q1_q3.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); fig.patch.set_facecolor(S["bg"]); return fig, ax
def T(ax, x, y, s, size=11, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def B(ax, x, y, w, h, ec, fc="white", ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2, ls=ls, zorder=2))
# Q1
fig, ax = canvas(17, 7.6)
T(ax, 0.2, 7.2, "What happened to the LoRA idea", 19, "bold", "left")
T(ax, 0.2, 6.75, "The same idea, learn what the separately trained models miss, moved to where composition can be measured.", 12, ha="left")
B(ax, 0.3, 1.9, 7.2, 4.3, S["fixed"], "#f1f3f5"); T(ax, 3.9, 5.85, "Before: pictures of cats and dogs (SDXL)", 12.5, "bold", col=S["fixed"])
T(ax, 0.6, 4.7, "A small low-rank add-on (a rank-32 LoRA) trained on cat and dog pairs.\nStopped on 26 November, because composition could not be measured:", 10.5, ha="left")
for i, s in enumerate(("the detector counts animals but cannot tell a cat from a dog", "training targets were joint-prompt pictures admitted by eye", "the same seed and settings gave different pictures in three runs")):
    T(ax, 0.7, 3.65 - i * 0.62, "x  " + s, 10.3, ha="left", col="#c92a2a")
ax.add_patch(FancyArrowPatch((7.6, 4.0), (9.0, 4.0), arrowstyle="-|>", mutation_scale=22, lw=3, color=S["ink"], zorder=5)); T(ax, 8.3, 4.5, "moved", 11, "bold")
B(ax, 9.1, 1.9, 7.6, 4.3, S["chid"], "#e7f5ea"); T(ax, 12.9, 5.85, "Now: red and blue objects on CLEVR", 12.5, "bold", col=S["chid"])
T(ax, 9.4, 4.7, "The same idea with a small trained correction on frozen experts.\nThe renderer gives exact ground truth:", 10.5, ha="left")
for i, s in enumerate(("every count and every contact is known", "the scorer is a blind count of shuffled pictures", "the same requests for every method")):
    T(ax, 9.5, 3.65 - i * 0.62, "+  " + s, 10.3, ha="left", col=S["chid"])
B(ax, 0.3, 0.2, 16.4, 1.35, "#b45309", "#fff1da"); T(ax, 0.5, 1.3, "Where the LoRA lives on:", 11.5, "bold", "left", "#b45309")
T(ax, 0.5, 0.72, "Paper 2: dials on SDXL, including the appearance dial for the shine Paper 1 loses.\nD49: a LoRA on each CLEVR expert, trained on the few joint scenes (to be written Friday).", 10.5, ha="left")
fig.savefig(f"{out}/q1-lora-before-after.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)
# Q3
fig, ax = canvas(17, 9.0)
T(ax, 0.2, 8.6, "What is different about our approach", 19, "bold", "left")
T(ax, 0.2, 8.15, "Five ways to combine models trained on parts. The last column is what each does with the interaction between parts.", 12, ha="left")
cols = [(0.3, "Method"), (3.9, "What is combined"), (7.2, "What is trained"), (10.6, "The interaction"), (14.2, "On touching objects")]
for x, h in cols: T(ax, x, 7.6, h, 12, "bold", "left", S["cin"])
rows = [
 ("Plain sum\n(Composable Diffusion,\nSuperDiff)", "separate models, at sampling", "nothing", "ignored", "0 of 626 requests touch;\nthey blend into one blob", S["fixed"], "#f1f3f5"),
 ("DCFM", "attributes of one image,\nfrom separate data holders", "each holder's model, again,\nor one student", "pushed toward zero by a penalty", "not run on CLEVR;\nno public code", S["fixed"], "white"),
 ("CoInD", "attributes that each write\ntheir own part of one image", "one model, with an\nindependence penalty", "pushed toward zero by a penalty\n(at seen combinations)", "not run on CLEVR", S["fixed"], "white"),
 ("CFGComposer", "two frozen experts plus\na whole joint model", "the joint model", "added back, scaled by a fixed\nmixing weight", "our rebuild: tuning chose\nthe joint model alone", "#b45309", "#fff1da"),
 ("Ours", "separate objects, frozen experts", "only a small correction\n(9.9 million weights)", "learned, kept, reads each\nexpert's output", "contact 614 of 626 and\ncounts 617 of 626 (blind)", S["chid"], "#e7f5ea")]
for i, (a, b, c, d, e, ec, fc) in enumerate(rows):
    y = 6.2 - i * 1.4; B(ax, 0.2, y, 16.6, 1.2, ec, fc)
    for (x, _), s in zip(cols, (a, b, c, d, e)): T(ax, x + 0.05, y + 0.6, s, 10.2, "bold" if x == 0.3 else "normal", "left")
T(ax, 0.2, 0.4, "Sources: the closest-methods comparison, the two PDF reads and the blind sheet G-06. 'Interaction' is our word for the gap between the both-labels prediction and the sum of the one-label ones; DCFM and CoInD do not use it.", 9.5, ha="left", col=S["fixed"])
fig.savefig(f"{out}/q3-what-is-different.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

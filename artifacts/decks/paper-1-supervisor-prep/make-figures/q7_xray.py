"""Question 7: where Paper 1 stands with chest X-rays. Facts from facts-new-work.md (Q7 and DCFM rows): NIH ChestX-ray14 on the cluster; nodule detector AUC 0.693 against a bar of 0.75;
the both-findings scorer passes 159 of 1,061 real films labelled with both (15 percent); D45 (cardiomegaly with effusion, against DCFM) written, not approved. Usage: python q7_xray.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]
fig, ax = plt.subplots(figsize=(17, 8.4)); ax.set_xlim(0, 17); ax.set_ylim(0, 8.4); ax.axis("off"); fig.patch.set_facecolor(S["bg"])
def T(x, y, s, size=11, wt="normal", ha="center", col=None): ax.text(x, y, s, ha=ha, va="center", fontsize=size, weight=wt, color=col or S["ink"], family=S["font"], linespacing=1.35, zorder=6)
def B(x, y, w, h, ec, fc="white", ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2.2, ls=ls, zorder=2))
T(0.2, 8.0, "Where this leaves chest X-rays", 19, "bold", "left")
T(0.2, 7.55, "X-rays are not in Paper 1's claim. This is the path to an X-ray result, and the step that blocks it.", 12, ha="left")
steps = [("1. Data", "NIH ChestX-ray14 with its\nofficial lists is on the cluster", "ready", S["chid"], "#e7f5ea", "-"),
         ("2. One expert\nper finding", "frozen experts, as on CLEVR", "not started", S["fixed"], "white", "--"),
         ("3. Correction on a few\nfilms with both findings", "the CLEVR data result is the argument:\nsuch films are scarce", "not started", S["fixed"], "white", "--"),
         ("4. Score both findings", "needs a scorer that reads both\non a generated film", "blocked", "#c92a2a", "#fdecec", "-"),
         ("5. Compare with DCFM", "D45: cardiomegaly with effusion,\nwritten, not approved", "waits on step 4", S["fixed"], "white", "--")]
for i, (h, b, st, ec, fc, ls) in enumerate(steps):
    x = 0.3 + i * 3.35; B(x, 3.9, 3.05, 2.9, ec, fc, ls); import textwrap; T(x + 1.52, 6.25, h, 11, "bold"); T(x + 1.52, 5.15, "\n".join(textwrap.fill(l, 27) for l in b.split("\n")), 9.6, col=S["fixed"]); T(x + 1.52, 4.2, st, 11, "bold", col=ec)
    if i < 4: ax.add_patch(FancyArrowPatch((x + 3.07, 5.35), (x + 3.33, 5.35), arrowstyle="-|>", mutation_scale=14, lw=1.8, color=S["ink"], zorder=5))
B(0.3, 0.3, 16.4, 3.1, "#c92a2a", "white"); T(0.5, 3.05, "Why step 4 blocks: the measurement is not trustworthy yet", 12.5, "bold", "left", "#c92a2a")
T(0.5, 2.4, "- The existing both-findings scorer passes only 159 of 1,061 real films labelled with both findings, 15 percent,\n  so its verdict on a generated film cannot be trusted yet.", 10.6, ha="left")
T(0.5, 1.7, "- The nodule detector reached an AUC of 0.693 against a bar of 0.75, so the effusion gap was not read.", 10.6, ha="left")
T(0.5, 1.15, "- DCFM prints its X-ray FID and utility only as plot points. Its X-ray test also holds out no combination: all 54 are in its training data.", 10.6, ha="left")
T(0.5, 0.55, "D45 starts with building a scorer it can trust.", 11, "bold", "left")
fig.savefig(f"{out}/q7-xray-status.png", dpi=100, bbox_inches="tight", facecolor=S["bg"]); plt.close(fig)

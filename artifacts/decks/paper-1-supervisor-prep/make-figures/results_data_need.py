"""Results B5 (one bar per method): counts right on the 626 unseen requests as the joint scenes given to training grow: 800 (12 percent), 1,300 (20 percent) and all 6,546.
800 and 1,300: D30's paired blind sheet, our best recipe against the joint model's best recipe trained on the same scenes (supervisor.md, 7 December 15:32 and 15:37 UTC; best against best +6, p 0.21, and +14, p 0.035).
All scenes: G-06 blind sheet, ours 617, joint 612. Scene counts include the 300 validation scenes that chose the correction's checkpoint. Usage: python results_data_need.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; OURS, JOINT = "#2b8a3e", "#868e96"
groups = [("800 joint scenes\n12% of the data", 603, 597, "ours by 6, not significant"), ("1,300 joint scenes\n20% of the data", 605, 591, "ours by 14, p 0.035"), ("6,546 joint scenes\nall the data", 617, 612, "")]
fig, ax = plt.subplots(figsize=(13, 7.6)); fig.patch.set_facecolor(S["bg"]); ax.set_facecolor(S["bg"]); [ax.spines[k].set_visible(False) for k in ("top", "right")]
for i, (lab, o, j, note) in enumerate(groups):
    for dx, v, c in ((-0.2, o, OURS), (0.2, j, JOINT)):
        ax.bar(i + dx, v, 0.38, color=c, zorder=3); ax.text(i + dx, v - 14, str(v), ha="center", va="top", fontsize=16, weight="bold", color="white", family=S["font"])
    if note: ax.text(i, 640, note, ha="center", fontsize=11, family=S["font"], color=S["ink"])
ax.axhline(626, color=S["ink"], lw=1.4, ls="--", zorder=2); ax.text(2.6, 650, "all 626 right", ha="right", fontsize=10.5, family=S["font"])
ax.set_ylim(0, 690); ax.set_xlim(-0.6, 2.6); ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=12, family=S["font"]); ax.set_yticks([0, 200, 400, 626]); ax.tick_params(labelsize=10)
fig.text(0.04, 0.945, "Ours reaches similar counts with fewer joint scenes", fontsize=19, weight="bold", family=S["font"], color=S["ink"])
fig.text(0.04, 0.895, "Exact counts, out of 626 unseen requests. Both methods trained on the same scenes.", fontsize=12, family=S["font"], color=S["ink"])
fig.text(0.70, 0.945, "ours", color=OURS, fontsize=15, weight="bold", family=S["font"]); fig.text(0.76, 0.945, "joint model", color=JOINT, fontsize=15, weight="bold", family=S["font"])
fig.text(0.04, 0.02, "Each method's best recipe. Sources: blind sheets D30 and G-06.", fontsize=9, family=S["font"], color=S["fixed"])
fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.17)
fig.savefig(f"{out}/results-b5-data-needed.png", dpi=105, facecolor=S["bg"]); plt.close(fig)

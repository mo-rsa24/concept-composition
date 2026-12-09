"""Results B1 (one bar per method): ours (product of experts plus the learned correction, final recipe) against the joint model given the same layout, four tries, picked by the same rule,
on the same blind sheet (paper1-g06-blind-626, rows correction_layout_given_four_tries and joint_layout_given_four_tries), 626 unseen requests. Full axis 0 to 626.
Usage: python results_scorecard.py <out_dir>
"""
import sys, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
P = "/datasets/mmolefe/poe_repair_min/paper1/"; out = sys.argv[1]
g = json.load(open(P + "paper1-g06-blind-626/blind-read.json"))["sets"]
o, j = g["correction_layout_given_four_tries"], g["joint_layout_given_four_tries"]
OURS, JOINT = "#2b8a3e", "#868e96"
groups = [("Exact counts\nof red and blue", "counts_right", "ours by 5"), ("Red touches\nblue", "contact", "joint model by 10"), ("Both right\nin one picture", "counts_right_and_contact", "joint model by 4")]
fig, ax = plt.subplots(figsize=(13, 7.6)); fig.patch.set_facecolor(S["bg"]); ax.set_facecolor(S["bg"]); [ax.spines[k].set_visible(False) for k in ("top", "right")]
for i, (lab, k, gap) in enumerate(groups):
    ax.text(i, 664, gap, ha='center', fontsize=12.5, family=S['font'], color=S['ink'])
    for dx, d, c in ((-0.2, o, OURS), (0.2, j, JOINT)):
        v = d[k]; ax.bar(i + dx, v, 0.38, color=c, zorder=3); ax.text(i + dx, v - 14, str(v), ha="center", va="top", fontsize=16, weight="bold", color="white", family=S["font"])
ax.axhline(626, color=S["ink"], lw=1.4, ls="--", zorder=2); ax.text(2.55, 636, "all 626 right", ha="right", fontsize=11, family=S["font"])
ax.set_ylim(0, 700); ax.set_xlim(-0.6, 2.6); ax.set_xticks(range(3)); ax.set_xticklabels([g_[0] for g_ in groups], fontsize=12, family=S["font"]); ax.set_yticks([0, 200, 400, 626]); ax.tick_params(labelsize=10)
fig.text(0.04, 0.945, "Ours and the joint model are close", fontsize=19, weight="bold", family=S["font"], color=S["ink"])
fig.text(0.04, 0.895, "626 requests neither method saw, counted by blind reviewers. Right means exact counts and, for the last two, touching.", fontsize=12, family=S["font"], color=S["ink"])
fig.text(0.70, 0.945, "ours", color=OURS, fontsize=15, weight="bold", family=S["font"]); fig.text(0.76, 0.945, "joint model", color=JOINT, fontsize=15, weight="bold", family=S["font"])
fig.text(0.04, 0.02, "Same blind sheet, same layout and picking rule for both. Source: paper1-g06-blind-626.", fontsize=9, family=S["font"], color=S["fixed"])
fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.17)
fig.savefig(f"{out}/results-b1-table.png", dpi=105, facecolor=S["bg"]); plt.close(fig)

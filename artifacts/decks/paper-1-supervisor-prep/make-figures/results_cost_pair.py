"""Results B3 (one point per method): what each method pays and what it gets, on the 626 unseen requests (paper1-g06-blind-626).
x: network calls per picture (1,681 ours, 530 joint model, from the G-06 round's network_calls); y: counts right of 626 (617 and 612). Usage: python results_cost_pair.py <out_dir>
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home-mscluster/mmolefe/.claude/skills/zoom-ladder/scripts")
from annotated_explainer import ANNOTATED as S
out = sys.argv[1]; OURS, JOINT = "#2b8a3e", "#868e96"
fig, ax = plt.subplots(figsize=(13, 7.4)); fig.patch.set_facecolor(S["bg"]); ax.set_facecolor(S["bg"]); [ax.spines[k].set_visible(False) for k in ("top", "right")]
ax.scatter([1681], [617], s=900, color=OURS, zorder=4); ax.scatter([530], [612], s=900, color=JOINT, zorder=4)
ax.text(1681, 540, "ours\n617 exact, 1,681 calls", ha="center", fontsize=13, weight="bold", color=OURS, family=S["font"]); ax.text(530, 540, "joint model\n612 exact, 530 calls", ha="center", fontsize=13, weight="bold", color=JOINT, family=S["font"])
ax.annotate("", xy=(1560, 640), xytext=(650, 640), arrowprops=dict(arrowstyle="<->", color=S["ink"], lw=1.6)); ax.text(1105, 655, "about 3 times the network calls", ha="center", fontsize=12, family=S["font"])
ax.axhline(626, color=S["ink"], lw=1.4, ls="--", zorder=2); ax.text(1950, 600, "all 626 right", ha="right", fontsize=10.5, family=S["font"])
ax.set_xlim(0, 2000); ax.set_ylim(0, 690); ax.set_xlabel("network calls to make one picture", fontsize=12, family=S["font"]); ax.set_ylabel("requests with exact counts, of 626", fontsize=12, family=S["font"]); ax.set_yticks([0, 200, 400, 626]); ax.tick_params(labelsize=10)
fig.text(0.04, 0.945, "A near tie, but ours uses about 3 times the network calls", fontsize=19, weight="bold", family=S["font"], color=S["ink"])
fig.text(0.04, 0.895, "Same 626 unseen requests, same layout, same blind reviewers. Exact counts of red and blue.", fontsize=12, family=S["font"], color=S["ink"])
fig.text(0.04, 0.02, "Source: paper1-g06-blind-626 (counts right, network calls per picture).", fontsize=9, family=S["font"], color=S["fixed"])
fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.15)
fig.savefig(f"{out}/results-b3-counts-against-calls.png", dpi=105, facecolor=S["bg"]); plt.close(fig)

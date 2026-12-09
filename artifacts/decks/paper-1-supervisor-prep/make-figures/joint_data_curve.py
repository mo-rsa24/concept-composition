"""Counts right and red meets blue against the number of joint training scenes, Method A twice per step, automatic counter,
626 test cases. Numbers from supervisor.md, 3 December 2026 06:58 (P1-ba). Usage: python -I joint_data_curve.py <out.png>"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
n = [1500, 3000, 7274]
fig, ax = plt.subplots(figsize=(9, 5.4))
for y, label, colour in [([510, 534, 572], "red meets blue", "#1f6fb2"), ([213, 301, 299], "both counts right", "#c2410c")]:
    ax.plot(n, y, "o-", color=colour, lw=2.5, ms=8)
    for x, v in zip(n, y):
        ax.annotate(str(v), (x, v), textcoords="offset points", xytext=(0, 10), ha="center", color=colour, fontsize=12)
    ax.text(7450, y[-1], label, color=colour, va="center", fontsize=12)
ax.axvspan(0, 1400, color="#eeeeee")
ax.text(700, 330, "no run with\nthe current\nnetwork", ha="center", fontsize=11)
ax.set_xlim(0, 9300); ax.set_ylim(0, 640)
ax.set_xticks([0, 1500, 3000, 7274], ["0", "1,500", "3,000", "7,274"])
ax.set_xlabel("joint training scenes"); ax.set_ylabel("test cases out of 626 (automatic counter)")
ax.set_title("More joint scenes: counts stop rising at 3,000, contact keeps rising")
ax.spines[["top", "right"]].set_visible(False)
plt.savefig(sys.argv[1], dpi=150, bbox_inches="tight")
